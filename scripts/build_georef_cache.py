#!/usr/bin/env python3
"""Build GeoRef visual-reference cache via paced Wikimedia Commons retrieval + local CLIP ViT-B/16.

Respects Wikimedia API etiquette:
  - Sequential requests with >= 0.7s pacing and identifiable User-Agent
  - Immediate stop on 429 / 403 / 503
  - Persistent JSON + thumbnail cache on disk (never re-fetches)
  - Never modifies existing manifests or feature caches
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import re
import time
from typing import Any
import urllib.error
import urllib.parse
import urllib.request

from PIL import Image
import torch
from torch.nn.functional import normalize

COMMONS_API = "https://commons.wikimedia.org/w/api.php"
import os
USER_AGENT = os.environ.get("GEOSPANNET_USER_AGENT", "").strip()
BAD_FILE_RE = re.compile(
    r"(?i)(map|locator|coat[_ ]of[_ ]arms|flag[_ ]of|logo|icon|symbol|diagram|chart|plan|"
    r"blueprint|seal[_ ]of|emblem|stamp|signature|portrait|gravestone|plaque|certificate|"
    r"newspaper|book|page|scan|document|sketch|drawing|cartoon|svg|pdf|ogg|ogv|webm|djvu|tif|tiff)"
)


class CommonsFetcher:
    def __init__(self, cache_dir: Path, max_per_place: int = 3, delay_s: float = 0.75):
        self.cache_dir = cache_dir
        self.img_dir = cache_dir / "thumbs"
        self.meta_path = cache_dir / "commons_search_cache.json"
        self.img_dir.mkdir(parents=True, exist_ok=True)
        self.max_per_place = max_per_place
        self.delay_s = delay_s
        self.last_req = 0.0
        self.blocked = False
        self.api_calls = 0
        self.img_downloads = 0
        self.meta: dict[str, Any] = {}
        if self.meta_path.is_file():
            try:
                self.meta = json.loads(self.meta_path.read_text())
            except Exception:
                self.meta = {}

    def save_meta(self) -> None:
        tmp = self.meta_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.meta, indent=2, ensure_ascii=False) + "\n")
        tmp.replace(self.meta_path)

    def _pace(self) -> None:
        wait = self.delay_s - (time.monotonic() - self.last_req)
        if wait > 0:
            time.sleep(wait)
        self.last_req = time.monotonic()

    def _get_json(self, params: dict[str, Any]) -> dict[str, Any] | None:
        if self.blocked:
            return None
        self._pace()
        self.api_calls += 1
        url = f"{COMMONS_API}?{urllib.parse.urlencode(params)}"
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            if e.code in (403, 429, 503):
                print(f"[CommonsFetcher] HTTP {e.code} — stopping network calls cleanly.", flush=True)
                self.blocked = True
            return None
        except Exception:
            return None

    def _extract_candidates(self, payload: dict[str, Any] | None) -> list[dict[str, Any]]:
        if not payload:
            return []
        pages = (payload.get("query") or {}).get("pages") or {}
        out = []
        # Preserve index order if present
        ordered = sorted(pages.values(), key=lambda p: p.get("index", 9999))
        for page in ordered:
            title = str(page.get("title", ""))
            if not title.startswith("File:") or BAD_FILE_RE.search(title):
                continue
            infos = page.get("imageinfo") or []
            if not infos:
                continue
            ii = infos[0]
            mime = str(ii.get("mime", ""))
            if mime not in ("image/jpeg", "image/png", "image/webp"):
                continue
            w = int(ii.get("width") or 0)
            h = int(ii.get("height") or 0)
            if w < 300 or h < 200 or (w > 0 and h > 0 and max(w / h, h / w) > 3.5):
                continue
            thumb = str(ii.get("thumburl") or ii.get("url") or "")
            if not thumb:
                continue
            out.append({"title": title, "thumburl": thumb, "width": w, "height": h})
        return out

    def fetch_place(self, search_query: str, phrase: str, lat: float, lon: float) -> list[dict[str, Any]]:
        key = f"{search_query.strip().lower()}|{round(lat, 3)},{round(lon, 3)}"
        if key in self.meta:
            return self.meta[key]
        if self.blocked:
            return []

        found: list[dict[str, Any]] = []
        seen_titles: set[str] = set()

        def add_hits(hits: list[dict[str, Any]], source: str) -> None:
            for h in hits:
                if h["title"] in seen_titles:
                    continue
                seen_titles.add(h["title"])
                found.append({**h, "source": source})
                if len(found) >= self.max_per_place:
                    break

        # 1. Text search with full disambiguated query
        q_clean = re.sub(r"[,/]+", " ", search_query).strip()
        p1 = self._get_json(
            {
                "action": "query",
                "format": "json",
                "generator": "search",
                "gsrnamespace": 6,
                "gsrsearch": f"{q_clean} filetype:bitmap",
                "gsrlimit": 8,
                "prop": "imageinfo",
                "iiprop": "url|mime|size",
                "iiurlwidth": 384,
            }
        )
        add_hits(self._extract_candidates(p1), "commons_search")

        # 2. Geo-radius search around verified coordinates if < max_per_place
        if len(found) < self.max_per_place and not self.blocked:
            p2 = self._get_json(
                {
                    "action": "query",
                    "format": "json",
                    "generator": "geosearch",
                    "ggscoord": f"{lat:.5f}|{lon:.5f}",
                    "ggsradius": 1000,
                    "ggsnamespace": 6,
                    "ggslimit": 8,
                    "prop": "imageinfo",
                    "iiprop": "url|mime|size",
                    "iiurlwidth": 384,
                }
            )
            add_hits(self._extract_candidates(p2), "commons_geosearch")

        # 3. Shorter phrase search fallback if still empty
        if not found and phrase and phrase.strip().lower() != q_clean.lower() and not self.blocked:
            p3 = self._get_json(
                {
                    "action": "query",
                    "format": "json",
                    "generator": "search",
                    "gsrnamespace": 6,
                    "gsrsearch": f"{phrase.strip()} filetype:bitmap",
                    "gsrlimit": 6,
                    "prop": "imageinfo",
                    "iiprop": "url|mime|size",
                    "iiurlwidth": 384,
                }
            )
            add_hits(self._extract_candidates(p3), "commons_phrase")

        # Download thumbnails locally
        saved: list[dict[str, Any]] = []
        for item in found[: self.max_per_place]:
            h_id = hashlib.sha256(item["thumburl"].encode()).hexdigest()[:16]
            dest = self.img_dir / f"{h_id}.jpg"
            if not dest.is_file():
                if self.blocked:
                    break
                self._pace()
                req = urllib.request.Request(item["thumburl"], headers={"User-Agent": USER_AGENT})
                try:
                    with urllib.request.urlopen(req, timeout=20) as resp:
                        raw = resp.read()
                    im = Image.open(io.BytesIO(raw)).convert("RGB")
                    im.save(dest, format="JPEG", quality=88)
                    self.img_downloads += 1
                except urllib.error.HTTPError as e:
                    if e.code in (403, 429, 503):
                        print(f"[CommonsFetcher] Image HTTP {e.code} — stopping.", flush=True)
                        self.blocked = True
                        break
                    continue
                except Exception:
                    continue
            if dest.is_file():
                saved.append({**item, "local_path": str(dest)})

        if not self.blocked or saved:
            self.meta[key] = saved
        return saved


@torch.inference_mode()
def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--features", type=Path, required=True)
    p.add_argument("--clip-weights", type=Path, required=True)
    p.add_argument("--cache-dir", type=Path, default=Path("data/georef_cache"))
    p.add_argument("--out-pt", type=Path, required=True)
    p.add_argument("--out-report", type=Path, required=True)
    p.add_argument("--splits", nargs="+", default=["val"])
    p.add_argument("--max-per-place", type=int, default=3)
    p.add_argument("--delay", type=float, default=0.6)
    args = p.parse_args()
    if not USER_AGENT:
        p.error("Set GEOSPANNET_USER_AGENT to your application name and contact details.")

    manifest = json.loads(args.manifest.read_text())
    pt_ids = {f.stem for f in args.features.glob("*.pt")}
    fetcher = CommonsFetcher(args.cache_dir, max_per_place=args.max_per_place, delay_s=args.delay)

    # Collect unique places in requested splits
    tasks = []
    for row in manifest:
        if row["split"] not in args.splits or row["video_id"] not in pt_ids:
            continue
        for s in row["spans"]:
            if not s.get("has_geo") or not isinstance(s.get("geo"), dict):
                continue
            g = s["geo"]
            tasks.append((row["split"], row["video_id"], s["query"], round(float(s["t_start"]), 3), round(float(s["t_end"]), 3), g))

    print(f"Processing {len(tasks)} geo-labeled spans across splits={args.splits}...", flush=True)
    span_refs: dict[tuple[str, str, float, float], list[dict[str, Any]]] = {}
    stats = Counter()
    for idx, (split, vid, query, ts, te, g) in enumerate(tasks, 1):
        sq = str(g.get("search_query") or g.get("matched_phrase") or query)
        phrase = str(g.get("matched_phrase") or query)
        refs = fetcher.fetch_place(sq, phrase, float(g["lat"]), float(g["lon"]))
        span_refs[(vid, query, ts, te)] = refs
        stats[f"spans_{split}"] += 1
        if refs:
            stats[f"spans_with_refs_{split}"] += 1
            stats[f"total_refs_{split}"] += len(refs)
            for r in refs:
                stats[f"src_{r.get('source', 'unknown')}"] += 1
        if idx % 20 == 0 or idx == len(tasks):
            fetcher.save_meta()
            print(
                f"  Progress: {idx}/{len(tasks)} | with_refs={sum(bool(v) for v in span_refs.values())} "
                f"| api={fetcher.api_calls} imgs={fetcher.img_downloads} blocked={fetcher.blocked}",
                flush=True,
            )
        if fetcher.blocked:
            break
    fetcher.save_meta()

    # Encode all unique downloaded images with local CLIP ViT-B/16
    import open_clip

    clip_model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-B-16", pretrained=str(args.clip_weights.absolute())
    )
    clip_model.eval()
    img_paths = sorted({r["local_path"] for refs in span_refs.values() for r in refs if Path(r["local_path"]).is_file()})
    print(f"Encoding {len(img_paths)} unique reference photos with local CLIP ViT-B/16...", flush=True)
    emb_by_path: dict[str, torch.Tensor] = {}
    batch_size = 32
    for i in range(0, len(img_paths), batch_size):
        chunk = img_paths[i : i + batch_size]
        imgs = torch.stack([preprocess(Image.open(path).convert("RGB")) for path in chunk])
        embs = normalize(clip_model.encode_image(imgs).float(), dim=-1)
        for path, emb in zip(chunk, embs, strict=True):
            emb_by_path[path] = emb.cpu()

    out_payload = {}
    for k, refs in span_refs.items():
        vecs = [emb_by_path[r["local_path"]] for r in refs if r["local_path"] in emb_by_path]
        if vecs:
            out_payload[k] = {
                "embs": torch.stack(vecs),  # [K, 512]
                "sources": [r.get("source", "") for r in refs if r["local_path"] in emb_by_path],
                "titles": [r.get("title", "") for r in refs if r["local_path"] in emb_by_path],
                "local_paths": [r["local_path"] for r in refs if r["local_path"] in emb_by_path],
            }

    args.out_pt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out_payload, args.out_pt)
    report = {
        "splits": args.splits,
        "manifest": str(args.manifest),
        "out_pt": str(args.out_pt),
        "unique_images_encoded": len(emb_by_path),
        "spans_encoded": len(out_payload),
        "api_calls": fetcher.api_calls,
        "img_downloads": fetcher.img_downloads,
        "blocked": fetcher.blocked,
        "stats": dict(sorted(stats.items())),
    }
    args.out_report.parent.mkdir(parents=True, exist_ok=True)
    args.out_report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()