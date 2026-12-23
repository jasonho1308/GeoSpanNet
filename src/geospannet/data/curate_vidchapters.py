"""Curate travel/location video candidates (+ pre-extracted ASR) from Chapter-Llama (VidChapters-7M).

Real Hugging Face schema verified on lucas-ventura/chapter-llama:
  docs/subset_data/chapters/chapters_*.json ->
    {"<vid>": {"duration", "title", "description", "channel_id", "view_count", "chapters": {...}}}
  docs/subset_data/asrs/asrs_*.json ->
    {"<vid>": {"text": [...], "start": [...], "end": [...]}}
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import re
import urllib.request
from pathlib import Path
from typing import Any

HF_CHAPTERS_BASE = (
    "https://huggingface.co/datasets/lucas-ventura/chapter-llama/resolve/main/"
    "docs/subset_data/chapters"
)
HF_ASRS_BASE = (
    "https://huggingface.co/datasets/lucas-ventura/chapter-llama/resolve/main/"
    "docs/subset_data/asrs"
)

TRAVEL_TITLE_RE = re.compile(
    r"\b(travel|vlog|walking tour|city walk|virtual walk|walk|walking|hiking|hike|"
    r"day trip|road trip|sightseeing|things to do|days in|hours in|weekend in|"
    r"exploring|explore|places to visit|best places|backpacking|itinerary|"
    r"adventure|trip to|visit|visiting|vacation|holiday|tour|guide|attractions|"
    r"landmarks|sights|national park|island|beach|city|countryside|trail)\b",
    re.IGNORECASE,
)

EXCLUDE_TITLE_RE = re.compile(
    r"\b(tutorial|how to|unboxing|review|buyer'?s guide|setup|install|gameplay|"
    r"walkthrough|minecraft|gta|unreal|unity|blender|photoshop|workout|cologne|"
    r"perfume|bag|hermes|birkin|tire|car|engine|laptop|camera|podcast|interview|"
    r"sermon|bible|politics|stock|crypto|makeup|skincare|recipe|cooking|haul|"
    r"photography|sony a7|canon|nikon|lens|tea i drink|minimalist mom|"
    r"lego|pokemon|fortnite|elden ring|zelda|roblox|simcity|cities skylines|"
    r"guitar|piano|chord|song|album|music video|lyric|podcast|book|movie|anime|"
    r"iphone|ipad|macbook|android|windows|linux|python|javascript|coding|react|"
    r"real estate|house tour|apartment tour|room tour|home tour|studio tour|desk tour)\b",
    re.IGNORECASE,
)

LOCATION_HINT_RE = re.compile(
    r"\b(park|beach|falls|waterfall|mountain|mt\.?|mount|lake|river|island|bay|"
    r"temple|shrine|church|cathedral|castle|palace|museum|square|plaza|market|"
    r"street|avenue|bridge|tower|station|airport|harbor|harbour|village|town|"
    r"valley|canyon|glacier|forest|trail|peak|summit|hill|garden|gardens|zoo|"
    r"district|quarter|old town|downtown|pier|promenade|fort|ruins|abbey|"
    r"tokyo|kyoto|osaka|sapporo|seoul|taipei|hong kong|london|edinburgh|paris|"
    r"rome|venice|florence|milan|barcelona|madrid|lisbon|prague|vienna|amsterdam|"
    r"berlin|munich|istanbul|athens|warsaw|moscow|belfast|dublin|sydney|melbourne|"
    r"hobart|auckland|singapore|bangkok|new york|san francisco|chicago|seattle|"
    r"vancouver|toronto|switzerland|iceland|norway|japan|korea|italy|spain|france|"
    r"thailand|vietnam|philippines|bali|greece|portugal|scotland|canada|mexico)\b",
    re.IGNORECASE,
)

NON_LOCATION_CHAPTER_RE = re.compile(
    r"^(intro|introduction|outro|conclusion|summary|ending|sponsor|ad|credits|"
    r"subscribe|recap|overview|start|beginning|final thoughts|wrap up|q&a|gear|"
    r"equipment|packing|budget|cost|tips|map|route overview|disclaimer)\b",
    re.IGNORECASE,
)


def chapters_dict_to_spans(
    chapters: dict[str, str],
    duration: float,
    min_span_sec: float = 10.0,
) -> list[dict[str, Any]]:
    """Convert Chapter-Llama {start_sec_str: title} dict into sorted [t_start, t_end] spans."""
    points: list[tuple[float, str]] = []
    for raw_t, label in chapters.items():
        start = float(raw_t)
        cleaned = " ".join(str(label).strip().split())
        if cleaned:
            points.append((start, cleaned))
    points.sort(key=lambda x: x[0])

    spans: list[dict[str, Any]] = []
    for idx, (start, label) in enumerate(points):
        end = points[idx + 1][0] if idx + 1 < len(points) else float(duration)
        if end - start < min_span_sec:
            continue
        spans.append(
            {
                "query": label,
                "t_start": round(start, 2),
                "t_end": round(end, 2),
                "is_generic_chapter": bool(NON_LOCATION_CHAPTER_RE.search(label)),
            }
        )
    return spans


def assign_channel_disjoint_splits(
    records: list[dict[str, Any]],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
) -> list[dict[str, Any]]:
    """Deterministically assign train/val/test by channel_id to prevent creator leakage."""
    out: list[dict[str, Any]] = []
    for rec in records:
        key = str(rec.get("channel_id") or rec["video_id"])
        bucket = int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:8], 16) / float(0xFFFFFFFF)
        if bucket < train_ratio:
            split = "train"
        elif bucket < train_ratio + val_ratio:
            split = "val"
        else:
            split = "test"
        item = dict(rec)
        item["split"] = split
        out.append(item)
    return out


def curate_manifest(
    raw_chapters: dict[str, dict[str, Any]],
    min_duration: float = 120.0,
    max_duration: float = 1800.0,
    min_candidate_chapters: int = 3,
    max_videos: int = 200,
    max_per_channel: int = 8,
    asr_map: dict[str, dict[str, Any]] | None = None,
    source_subset: str = "",
    broad: bool = False,
) -> list[dict[str, Any]]:
    """Filter raw Chapter-Llama entries down to travel/location video candidates."""
    selected: list[dict[str, Any]] = []
    per_channel: dict[str, int] = {}
    eff_max_dur = max(max_duration, 2400.0) if broad else max_duration
    for video_id, meta in raw_chapters.items():
        duration = float(meta.get("duration", 0.0))
        if not (min_duration <= duration <= eff_max_dur):
            continue
        title = str(meta.get("title", ""))
        if EXCLUDE_TITLE_RE.search(title):
            continue
        has_travel_title = bool(TRAVEL_TITLE_RE.search(title))
        if not broad and not has_travel_title:
            continue

        ch_id = str(meta.get("channel_id", "") or video_id)
        if per_channel.get(ch_id, 0) >= max_per_channel:
            continue

        chapters_raw = meta.get("chapters") or {}
        spans = chapters_dict_to_spans(chapters_raw, duration=duration)
        loc_candidates = [
            s for s in spans if not s["is_generic_chapter"] and len(s["query"]) <= 70
        ]
        if len(loc_candidates) < min_candidate_chapters:
            continue
        place_like = sum(1 for s in loc_candidates if LOCATION_HINT_RE.search(s["query"]))
        if broad:
            if place_like < 2 and not has_travel_title:
                continue
        else:
            if place_like < 2 and not LOCATION_HINT_RE.search(title):
                continue

        row: dict[str, Any] = {
            "video_id": video_id,
            "url": f"https://www.youtube.com/watch?v={video_id}",
            "title": title,
            "channel_id": ch_id,
            "duration": round(duration, 2),
            "view_count": int(meta.get("view_count", 0)),
            "source_subset": source_subset,
            "spans": loc_candidates,
        }
        if asr_map is not None and video_id in asr_map:
            row["asr"] = asr_map[video_id]
        selected.append(row)
        per_channel[ch_id] = per_channel.get(ch_id, 0) + 1
        if len(selected) >= max_videos:
            break

    return assign_channel_disjoint_splits(selected)


def _download_hf_json(base_url: str, filename: str, cache_dir: Path) -> dict[str, Any]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    local_path = cache_dir / filename
    if not local_path.exists():
        url = f"{base_url}/{filename}"
        req = urllib.request.Request(url, headers={"User-Agent": "GeoSpanNet-ELEC4542/0.1"})
        with urllib.request.urlopen(req, timeout=180) as resp, local_path.open("wb") as fout:
            while True:
                chunk = resp.read(2 * 1024 * 1024)
                if not chunk:
                    break
                fout.write(chunk)
    return json.loads(local_path.read_text(encoding="utf-8"))


def load_subset_json(subset: str, cache_dir: Path) -> dict[str, dict[str, Any]]:
    return _download_hf_json(HF_CHAPTERS_BASE, subset, cache_dir)


def load_asr_subset_json(chapters_subset: str, cache_dir: Path) -> dict[str, dict[str, Any]]:
    asr_name = chapters_subset.replace("chapters_", "asrs_", 1)
    return _download_hf_json(HF_ASRS_BASE, asr_name, cache_dir)


def verify_hf_mp4_exists(records: list[dict[str, Any]], hf_repo: str) -> list[dict[str, Any]]:
    """Keep only records whose .mp4 is directly downloadable from Hugging Face."""
    def _check(rec: dict[str, Any]) -> tuple[dict[str, Any], bool]:
        vid = rec["video_id"]
        url = f"https://huggingface.co/datasets/{hf_repo}/resolve/main/videos/{vid[:2]}/{vid}.mp4"
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "GeoSpanNet-ELEC4542/0.1"})
        try:
            with urllib.request.urlopen(req, timeout=10):
                return rec, True
        except Exception:
            return rec, False

    kept: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
        for rec, ok in pool.map(_check, records):
            if ok:
                kept.append(rec)
    return kept


def main() -> None:
    parser = argparse.ArgumentParser(description="Curate travel candidates (+ ASR) from VidChapters.")
    parser.add_argument(
        "--subset",
        default="chapters_s100_val.json",
        help="One or comma-separated Chapter-Llama subset JSON names (e.g. chapters_test.json,chapters_sml300_val.json).",
    )
    parser.add_argument("--cache-dir", type=Path, default=Path("data/raw_meta"))
    parser.add_argument("--out", type=Path, default=Path("data/candidates.json"))
    parser.add_argument("--max-videos", type=int, default=200)
    parser.add_argument("--max-per-channel", type=int, default=8)
    parser.add_argument("--broad", action="store_true", help="Use relaxed broad_geo filter (2-40 min, >=2 place chapters OR travel title).")
    parser.add_argument("--with-asr", action="store_true", help="Attach matching pre-extracted Whisper ASR transcripts from HF.")
    parser.add_argument("--verify-hf-repo", type=str, default=None, help="Verify .mp4 exists on HF repo before saving.")
    args = parser.parse_args()

    subsets = [s.strip() for s in args.subset.split(",") if s.strip()]
    combined: list[dict[str, Any]] = []
    seen_vids: set[str] = set()

    for subset in subsets:
        remaining = args.max_videos - len(combined)
        if remaining <= 0:
            break
        raw = load_subset_json(subset, args.cache_dir)
        # Filter first without loading the large ASR JSON, then attach ASR only for selected vids
        curated = curate_manifest(
            raw,
            max_videos=remaining,
            max_per_channel=args.max_per_channel,
            source_subset=subset,
            broad=args.broad,
        )
        curated = [r for r in curated if r["video_id"] not in seen_vids]
        if args.verify_hf_repo and curated:
            before = len(curated)
            curated = verify_hf_mp4_exists(curated, args.verify_hf_repo)
            print(f"  HF mp4 verified: {len(curated)}/{before} available from {subset}", flush=True)
        if args.with_asr and curated:
            print(f"Loading ASR transcripts for {subset} ({len(curated)} videos)...", flush=True)
            asr_all = load_asr_subset_json(subset, args.cache_dir)
            matched_asr = 0
            for r in curated:
                if r["video_id"] in asr_all:
                    r["asr"] = asr_all[r["video_id"]]
                    matched_asr += 1
            print(f"  Attached ASR to {matched_asr}/{len(curated)} videos from {subset}", flush=True)
        for r in curated:
            seen_vids.add(r["video_id"])
            combined.append(r)

    combined = assign_channel_disjoint_splits(combined)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(combined, indent=2, ensure_ascii=False), encoding="utf-8")

    splits: dict[str, int] = {}
    total_spans = 0
    with_asr = 0
    for row in combined:
        splits[row["split"]] = splits.get(row["split"], 0) + 1
        total_spans += len(row["spans"])
        if row.get("asr"):
            with_asr += 1
    print(
        f"Curated {len(combined)} videos ({total_spans} candidate spans, {with_asr} with ASR) -> {args.out}"
    )
    print(f"Channel-disjoint splits: {splits}")


if __name__ == "__main__":
    main()
