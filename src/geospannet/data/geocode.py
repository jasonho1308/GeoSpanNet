"""Free-text place mention extraction and conservatively paced Nominatim geocoding.

Follows OpenStreetMap Nominatim usage policy (>= 1.1s between network requests,
identifiable User-Agent, persistent local JSON cache).
"""

from __future__ import annotations

import argparse
import json
import math
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"

# Matches explicit spatial prepositions in free-text queries,
# e.g., "sunset at Shek O Beach", "eating ramen in Shinjuku"
PREP_PLACE_RE = re.compile(
    r"\b(?:at|in|near|around|visiting|from|to|on|inside|outside)\s+"
    r"([A-Z0-9][A-Za-z0-9'\-\s,&]{2,60})"
)

STOP_PREFIX_RE = re.compile(r"^(?:\d+[\.)\-:]?\s+|#\d+\s+|(?:the|a|an)\s+)", re.IGNORECASE)

# Full-title generic phrases that Nominatim often mismatches to random global POIs
GENERIC_NON_GEO_RE = re.compile(
    r"^(?:intro|introduction|outro|opening|ending|conclusion|recap|summary|wrap[-\s]?up|"
    r"location|announcement|announcements|story\s*time|resting|rest|break|lunch|dinner|"
    r"breakfast|coffee|food|street\s*food(?:\s+\w+)?|mountain\s+views?|ocean\s+views?|"
    r"composition\s*\d*|creek\s+shot|moody\s+tree|argentine\s+peso|currency|money|budget|"
    r"tips?|travel\s+tips?|getting\s+around|transport|hotel|packing|gear|camera|thanks?)$",
    re.IGNORECASE,
)


def is_generic_non_geo(query_text: str) -> bool:
    cleaned = " ".join(query_text.strip().split())
    cleaned = re.sub(
        r"^(?:(?:No\.?\s*)?\d+[\.)\-:]?\s+|#\d+\s+|PART\s+[A-Z0-9]+\s*:\s*)",
        "",
        cleaned,
        flags=re.IGNORECASE,
    ).strip(" .,!?;:-()")
    if not cleaned or len(cleaned) < 3:
        return True
    return bool(GENERIC_NON_GEO_RE.match(cleaned))


def extract_place_candidates(query_text: str, video_title: str = "") -> list[str]:
    """Extract ordered candidate place strings from a free-text query."""
    if is_generic_non_geo(query_text):
        return []
    cleaned = " ".join(query_text.strip().split())
    # Strip emojis/symbols and trailing subtitles after | or — or /
    cleaned = re.sub(r"[\U00010000-\U0010ffff\u2600-\u27bf]+", " ", cleaned)
    cleaned = re.split(r"\s+[|—–]\s+", cleaned, maxsplit=1)[0]
    cleaned = re.sub(r"^(?:(?:No\.?\s*)?\d+[\.)\-:]?\s+|#\d+\s+|Day\s+\d+\s*[:\-]?\s*|Stop\s+#?\d+\s*[:\-]?\s*|PART\s+[A-Z0-9]+\s*:\s*)", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s+starts?\s+at\s*$", "", cleaned, flags=re.IGNORECASE)
    cleaned = cleaned.rstrip("(").strip()
    candidates: list[str] = []

    for match in PREP_PLACE_RE.finditer(cleaned):
        phrase = STOP_PREFIX_RE.sub("", match.group(1).strip(" .,!?;:-()"))
        if len(phrase) >= 3:
            candidates.append(phrase)

    # Also consider the whole chapter/query string itself (common for chapter titles)
    stripped = STOP_PREFIX_RE.sub("", cleaned.strip(" .,!?;:-()"))
    if len(stripped) >= 3 and stripped not in candidates:
        candidates.append(stripped)

    # Optional city/country hint from the video title for disambiguating local stops
    title_hints = re.findall(
        r"\b(Hong Kong|Tokyo|Kyoto|Osaka|Sapporo|Hokkaido|Okinawa|Seoul|Busan|Taipei|Taiwan|"
        r"London|Edinburgh|Glasgow|Dublin|Belfast|Paris|Nice|Lyon|Rome|Verona|Venice|Florence|"
        r"Milan|Naples|Amalfi|Sicily|Barcelona|Madrid|Seville|Granada|Lisbon|Porto|Prague|Vienna|"
        r"Amsterdam|Brussels|Bruges|Berlin|Munich|Zurich|Geneva|Interlaken|Athens|Santorini|"
        r"Istanbul|Warsaw|Krakow|Budapest|Moscow|Stockholm|Oslo|Bergen|Copenhagen|Reykjavik|"
        r"Sydney|Melbourne|Hobart|Brisbane|Perth|Auckland|Queenstown|Singapore|Bangkok|Chiang Mai|"
        r"Phuket|Hanoi|Ho Chi Minh|Da Nang|Bali|Kuala Lumpur|Manila|Cebu|Palawan|Siquijor|"
        r"New York|San Francisco|Los Angeles|Chicago|Seattle|Boston|Miami|Las Vegas|Atlanta|"
        r"Washington|Vancouver|Toronto|Montreal|Banff|Buenos Aires|Lima|Cusco|Rio|Mexico City|"
        r"Cape Town|Cairo|Marrakech|Dubai|"
        r"Iceland|Norway|Sweden|Finland|Denmark|Scotland|Ireland|England|Wales|UK|France|Italy|"
        r"Spain|Portugal|Switzerland|Austria|Germany|Greece|Croatia|Slovenia|Poland|Hungary|"
        r"Czechia|Netherlands|Belgium|Turkey|Japan|Korea|China|Thailand|Vietnam|Philippines|"
        r"Indonesia|Malaysia|India|Nepal|Sri Lanka|Australia|New Zealand|Canada|USA|California|"
        r"Hawaii|Utah|Colorado|Alaska|Arizona|Florida|Oregon|Mexico|Peru|Chile|Argentina|Brazil|Morocco|Egypt)\b",
        video_title,
        re.IGNORECASE,
    )
    if title_hints:
        hint = title_hints[0]
        augmented = [f"{c}, {hint}" if hint.lower() not in c.lower() else c for c in candidates]
        # Keep only region-hinted candidates to cut Nominatim calls in half and prevent global POI mismatches
        candidates = augmented

    # Deduplicate while preserving order
    seen: set[str] = set()
    ordered: list[str] = []
    for c in candidates:
        key = c.lower()
        if key not in seen:
            seen.add(key)
            ordered.append(c)
    return ordered


def bbox_diagonal_km(boundingbox: list[str] | list[float]) -> float:
    """Approximate diagonal span of a Nominatim bounding box in kilometers."""
    south, north, west, east = [float(x) for x in boundingbox]
    mid_lat = math.radians((south + north) * 0.5)
    dlat_km = abs(north - south) * 111.32
    dlon_km = abs(east - west) * 111.32 * max(math.cos(mid_lat), 0.05)
    return math.hypot(dlat_km, dlon_km)


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance between two (lat, lon) points in kilometers."""
    r_earth = 6371.0088
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)
    a = math.sin(dphi * 0.5) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlam * 0.5) ** 2
    return 2.0 * r_earth * math.asin(min(1.0, math.sqrt(a)))


def _country_of(geo: dict[str, Any]) -> str:
    name = str(geo.get("display_name", "")).strip()
    if not name:
        return ""
    return name.split(",")[-1].strip().lower()


def filter_video_geo_outliers(
    spans: list[dict[str, Any]],
    max_cluster_km: float = 250.0,
    same_country_km: float = 1200.0,
    min_cluster_size: int = 2,
) -> list[dict[str, Any]]:
    """Drop spatially inconsistent geocodes within a single video.

    Finds the densest spatial cluster of geocoded spans (medoid) and zeroes out
    false-positive global POI hits that land far from the video's true region.
    """
    cleaned: list[dict[str, Any]] = []
    for span in spans:
        s = dict(span)
        if is_generic_non_geo(str(s.get("query", ""))):
            s["has_geo"] = False
            s["geo"] = None
        cleaned.append(s)

    geo_indices = [i for i, s in enumerate(cleaned) if s.get("has_geo") and s.get("geo")]
    if len(geo_indices) < min_cluster_size:
        for i in geo_indices:
            cleaned[i]["has_geo"] = False
            cleaned[i]["geo"] = None
        return cleaned

    coords = {
        i: (float(cleaned[i]["geo"]["lat"]), float(cleaned[i]["geo"]["lon"]))
        for i in geo_indices
    }
    countries = {i: _country_of(cleaned[i]["geo"]) for i in geo_indices}

    # Score each candidate medoid by how many spans fall within max_cluster_km
    best_cluster: set[int] = set()
    best_mean_dist = float("inf")
    for radius, require_same_country in [(max_cluster_km, False), (same_country_km, True)]:
        for i in geo_indices:
            lat_i, lon_i = coords[i]
            neighbors: set[int] = set()
            dists: list[float] = []
            for j in geo_indices:
                if require_same_country and countries[i] and countries[j] and countries[i] != countries[j]:
                    continue
                d = haversine_km(lat_i, lon_i, coords[j][0], coords[j][1])
                if d <= radius:
                    neighbors.add(j)
                    dists.append(d)
            mean_d = sum(dists) / max(len(dists), 1)
            if len(neighbors) > len(best_cluster) or (
                len(neighbors) == len(best_cluster) and mean_d < best_mean_dist
            ):
                best_cluster = neighbors
                best_mean_dist = mean_d
        if len(best_cluster) >= min_cluster_size:
            break

    if len(best_cluster) < min_cluster_size:
        best_cluster = set()

    for i in geo_indices:
        if i not in best_cluster:
            cleaned[i]["has_geo"] = False
            cleaned[i]["geo"] = None
    return cleaned


class PacedNominatimGeocoder:
    """Cached, rate-limited (>=1.1s/req) OpenStreetMap Nominatim geocoder."""

    def __init__(
        self,
        cache_path: Path = Path("data/geocode_cache.json"),
        min_interval_sec: float = 1.15,
        max_bbox_km: float = 150.0,
        user_agent: str = "GeoSpanNet-HKU-ELEC4542/0.1 (academic research)",
    ) -> None:
        self.cache_path = cache_path
        self.min_interval_sec = min_interval_sec
        self.max_bbox_km = max_bbox_km
        self.user_agent = user_agent
        self._last_request_ts = 0.0
        if cache_path.exists():
            self.cache: dict[str, Any] = json.loads(cache_path.read_text(encoding="utf-8"))
        else:
            self.cache = {}

    def save_cache(self) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(
            json.dumps(self.cache, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    def geocode_phrase(self, phrase: str, cache_only: bool = False) -> dict[str, Any] | None:
        key = phrase.strip().lower()
        if key in self.cache:
            return self.cache[key]
        if cache_only:
            return None

        elapsed = time.monotonic() - self._last_request_ts
        if elapsed < self.min_interval_sec:
            time.sleep(self.min_interval_sec - elapsed)

        params = urllib.parse.urlencode({"q": phrase, "format": "jsonv2", "limit": 1})
        req = urllib.request.Request(
            f"{NOMINATIM_URL}?{params}",
            headers={"User-Agent": self.user_agent},
        )
        self._last_request_ts = time.monotonic()
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                rows = json.loads(resp.read().decode("utf-8"))
        except Exception:
            # On transient timeout/rate-limit, pause briefly and skip without caching failure permanently
            time.sleep(2.5)
            return None
        result: dict[str, Any] | None = None
        if rows:
            top = rows[0]
            diag_km = bbox_diagonal_km(top["boundingbox"])
            if diag_km <= self.max_bbox_km:
                cat = str(top.get("category", "")).replace("_", " ").strip()
                typ = str(top.get("type", "")).replace("_", " ").strip()
                osm_desc = " ".join(x for x in (cat, typ) if x and x != "yes").strip()
                result = {
                    "lat": float(top["lat"]),
                    "lon": float(top["lon"]),
                    "display_name": top.get("display_name", ""),
                    "category": cat,
                    "type": typ,
                    "osm_desc": osm_desc,
                    "bbox_km": round(diag_km, 2),
                }

        self.cache[key] = result
        return result

    def resolve_query(
        self, query_text: str, video_title: str = "", cache_only: bool = False
    ) -> dict[str, Any] | None:
        for candidate in extract_place_candidates(query_text, video_title=video_title):
            hit = self.geocode_phrase(candidate, cache_only=cache_only)
            if hit is not None:
                return {"matched_phrase": candidate, **hit}
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Geocode curated chapter spans with Nominatim.")
    parser.add_argument("--in", dest="in_path", type=Path, required=True)
    parser.add_argument("--out", dest="out_path", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=Path("data/geocode_cache.json"))
    parser.add_argument("--max-videos", type=int, default=20)
    parser.add_argument("--min-geo-spans", type=int, default=2)
    parser.add_argument("--max-cluster-km", type=float, default=200.0)
    parser.add_argument("--cache-only", action="store_true", help="Reuse cache/existing geos with zero network calls.")
    args = parser.parse_args()

    manifest = json.loads(args.in_path.read_text(encoding="utf-8"))[: args.max_videos]
    geocoder = PacedNominatimGeocoder(cache_path=args.cache)

    enriched: list[dict[str, Any]] = []
    geo_hits = 0
    total_spans = 0
    for v_idx, video in enumerate(manifest, start=1):
        raw_spans = []
        for span in video["spans"]:
            span_copy = dict(span)
            if args.cache_only and "geo" in span_copy:
                geo = span_copy.get("geo")
            else:
                geo = geocoder.resolve_query(
                    span["query"],
                    video_title=video.get("title", ""),
                    cache_only=args.cache_only,
                )
            span_copy["has_geo"] = geo is not None
            span_copy["geo"] = geo
            raw_spans.append(span_copy)

        new_spans = filter_video_geo_outliers(
            raw_spans,
            max_cluster_km=args.max_cluster_km,
            min_cluster_size=args.min_geo_spans,
        )
        clean_hits = sum(1 for s in new_spans if s["has_geo"])
        total_spans += len(new_spans)
        if clean_hits >= args.min_geo_spans:
            geo_hits += clean_hits
            vid_copy = dict(video)
            vid_copy["spans"] = new_spans
            enriched.append(vid_copy)
        if not args.cache_only:
            geocoder.save_cache()
        if v_idx % 20 == 0 or v_idx == len(manifest):
            print(
                f"[geocode {v_idx}/{len(manifest)}] kept={len(enriched)} videos, clean_geo={geo_hits} spans",
                flush=True,
            )

    args.out_path.parent.mkdir(parents=True, exist_ok=True)
    args.out_path.write_text(json.dumps(enriched, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"Geocoded {geo_hits}/{total_spans} clean spans across {len(enriched)} videos -> {args.out_path}"
    )


if __name__ == "__main__":
    main()
