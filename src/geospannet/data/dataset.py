"""PyTorch Dataset and batching utilities for Full GeoSpanNet (multimodal + absent queries)."""

from __future__ import annotations

import math
import random
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import BatchSampler, Dataset

from .extract_features import lexical_overlap_score, tokenize_place_words


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * r * math.asin(min(1.0, math.sqrt(max(0.0, a))))


def compute_video_geo_spread_km(queries: list[dict[str, Any]]) -> float:
    """Max pairwise distance (km) among geocoded spans in a video."""
    pts: list[tuple[float, float]] = []
    for q in queries:
        if not q.get("has_geo", False):
            continue
        coords = q.get("q_coords")
        if coords is None:
            continue
        lat, lon = float(coords[0]), float(coords[1])
        if abs(lat) > 1e-6 or abs(lon) > 1e-6:
            pts.append((lat, lon))
    max_d = 0.0
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            d = _haversine_km(pts[i][0], pts[i][1], pts[j][0], pts[j][1])
            if d > max_d:
                max_d = d
    return max_d


def spans_to_binary_mask(
    num_frames: int,
    fps: float,
    spans: list[tuple[float, float]],
) -> torch.Tensor:
    """Convert one or more [t_start, t_end] intervals (seconds) into a [T] float mask."""
    mask = torch.zeros(num_frames, dtype=torch.float32)
    if num_frames == 0:
        return mask
    timestamps = torch.arange(num_frames, dtype=torch.float32) / float(fps)
    for t_start, t_end in spans:
        inside = (timestamps >= t_start) & (timestamps <= t_end)
        mask[inside] = 1.0
    return mask


class GeoSpanDataset(Dataset):
    """Loads precomputed multimodal .pt video bundles and constructs (video, query) examples.

    Supports:
      - Positive queries (ground-truth location spans inside the video)
      - Absent-location queries (sampled from OTHER videos -> all-zero mask, genuine
        non-leaking ASR/OCR/Audio similarities computed against the target video)
      - Shuffled-coordinate control (replaces q_geo/q_coords/q_osm with mismatched location)
    """

    def __init__(
        self,
        feature_paths: list[Path],
        max_frames: int = 900,
        absent_ratio: float = 0.2,
        shuffle_coords: bool = False,
        seed: int = 42,
        temporal_crop_prob: float = 0.0,
        min_crop_ratio: float = 0.55,
        hard_absent_ratio: float = 0.0,
        hard_absent_topk: int = 10,
    ) -> None:
        self.max_frames = max_frames
        self.shuffle_coords = shuffle_coords
        self.temporal_crop_prob = float(temporal_crop_prob)
        self.min_crop_ratio = float(min_crop_ratio)
        self.rng = random.Random(seed)

        self.videos: dict[str, dict[str, Any]] = {}
        self.video_geo_spread_km: dict[str, float] = {}
        self.samples: list[dict[str, Any]] = []
        all_geo_pool: list[tuple[str, torch.Tensor, torch.Tensor, torch.Tensor]] = []

        for path in sorted(feature_paths):
            bundle = torch.load(path, map_location="cpu", weights_only=True)
            vid = str(bundle["video_id"])
            if vid != path.stem:
                raise ValueError(f"Feature filename does not match bundle video_id: {path.name}")
            self.videos[vid] = bundle
            self.video_geo_spread_km[vid] = compute_video_geo_spread_km(bundle.get("queries", []))
            clip_dim = int(bundle["v_clip"].shape[-1])
            for q_idx, q in enumerate(bundle["queries"]):
                self.samples.append(
                    {
                        "video_id": vid,
                        "query_video_id": vid,
                        "query_idx": q_idx,
                        "is_absent": False,
                    }
                )
                if q.get("has_geo", False):
                    q_osm = q.get("q_osm", torch.zeros(clip_dim)).float()
                    all_geo_pool.append((vid, q["q_geo"].float(), q["q_coords"].float(), q_osm))

        video_ids = list(self.videos.keys())
        if absent_ratio > 0.0 and len(video_ids) >= 2:
            # Precompute visual top-K neighbors for hard-negative absent query mining when requested
            hard_neighbors: dict[str, list[str]] = {}
            if hard_absent_ratio > 0.0 and len(video_ids) >= 3:
                vids_with_q = [v for v in video_ids if self.videos[v]["queries"]]
                if len(vids_with_q) >= 3:
                    means = torch.stack(
                        [
                            torch.nn.functional.normalize(
                                self.videos[v]["v_clip"].float()[: self.max_frames].mean(dim=0), dim=-1
                            )
                            for v in vids_with_q
                        ]
                    )
                    sim = means @ means.T
                    sim.fill_diagonal_(-1e9)
                    k = min(max(1, int(hard_absent_topk)), len(vids_with_q) - 1)
                    top_idx = torch.topk(sim, k=k, dim=-1).indices
                    for i, v in enumerate(vids_with_q):
                        hard_neighbors[v] = [vids_with_q[int(j)] for j in top_idx[i]]

            n_absent = max(1, int(round(len(self.samples) * absent_ratio)))
            for _ in range(n_absent):
                target_vid = self.rng.choice(video_ids)
                other_vids = [v for v in video_ids if v != target_vid and self.videos[v]["queries"]]
                if not other_vids:
                    continue
                if hard_neighbors.get(target_vid) and self.rng.random() < hard_absent_ratio:
                    src_vid = self.rng.choice(hard_neighbors[target_vid])
                else:
                    src_vid = self.rng.choice(other_vids)
                q_idx = self.rng.randrange(len(self.videos[src_vid]["queries"]))
                self.samples.append(
                    {
                        "video_id": target_vid,
                        "query_video_id": src_vid,
                        "query_idx": q_idx,
                        "is_absent": True,
                    }
                )

        self.geo_pool = all_geo_pool
        # Precompute per-sample lexical overlap curves and lengths once (avoids O(epochs*T) Python tokenization)
        self.lengths: list[int] = []
        self._lex_cache: list[tuple[torch.Tensor, torch.Tensor]] = []
        for spec in self.samples:
            bundle = self.videos[spec["video_id"]]
            q_bundle = self.videos[spec["query_video_id"]]["queries"][spec["query_idx"]]
            num_frames = min(int(bundle["v_clip"].shape[0]), self.max_frames)
            self.lengths.append(num_frames)
            asr_texts = (bundle.get("asr_texts") or [""] * num_frames)[:num_frames]
            ocr_texts = (bundle.get("ocr_texts") or [""] * num_frames)[:num_frames]
            q_toks = tokenize_place_words(str(q_bundle["query"]))
            asr_lex = torch.tensor(
                [lexical_overlap_score(q_toks, txt) for txt in asr_texts], dtype=torch.float32
            )
            ocr_lex = torch.tensor(
                [lexical_overlap_score(q_toks, txt) for txt in ocr_texts], dtype=torch.float32
            )
            self._lex_cache.append((asr_lex, ocr_lex))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        spec = self.samples[idx]
        vid = spec["video_id"]
        bundle = self.videos[vid]
        q_bundle = self.videos[spec["query_video_id"]]["queries"][spec["query_idx"]]

        v_clip = bundle["v_clip"].float()[: self.max_frames]
        v_geo = bundle["v_geo"].float()[: self.max_frames]
        num_frames, clip_dim = v_clip.shape
        fps = float(bundle["fps"])

        v_asr = bundle["v_asr"].float()[: self.max_frames] if "v_asr" in bundle else torch.zeros(num_frames, clip_dim)
        v_ocr = bundle["v_ocr"].float()[: self.max_frames] if "v_ocr" in bundle else torch.zeros(num_frames, clip_dim)
        v_audio = bundle["v_audio"].float()[: self.max_frames] if "v_audio" in bundle else torch.zeros(num_frames, clip_dim)

        q_text = str(q_bundle["query"])
        asr_lex, ocr_lex = self._lex_cache[idx]

        if spec["is_absent"]:
            gt_spans: list[tuple[float, float]] = []
            target = torch.zeros(num_frames, dtype=torch.float32)
            is_spoken = False
            has_ocr_match = False
        else:
            raw_spans = q_bundle.get("gt_spans")
            if raw_spans:
                gt_spans = [(float(a), float(b)) for a, b in raw_spans]
            else:
                gt_spans = [(float(q_bundle["t_start"]), float(q_bundle["t_end"]))]
            target = spans_to_binary_mask(num_frames, fps=fps, spans=gt_spans)
            is_spoken = bool(q_bundle.get("is_spoken", False))
            has_ocr_match = bool(q_bundle.get("has_ocr_match", False))

        # Optional random temporal cropping (training-only) while preserving the full positive span
        if self.temporal_crop_prob > 0.0 and num_frames >= 32 and self.rng.random() < self.temporal_crop_prob:
            min_len = max(16, int(round(num_frames * self.min_crop_ratio)))
            pos_idx = torch.nonzero(target > 0.5, as_tuple=False).view(-1)
            if pos_idx.numel() > 0:
                margin = 4
                must_lo = max(0, int(pos_idx[0].item()) - margin)
                must_hi = min(num_frames, int(pos_idx[-1].item()) + 1 + margin)
                span_len = must_hi - must_lo
                crop_len = self.rng.randint(max(min_len, span_len), num_frames)
                lo_min = max(0, must_hi - crop_len)
                lo_max = min(must_lo, num_frames - crop_len)
            else:
                crop_len = self.rng.randint(min_len, num_frames)
                lo_min, lo_max = 0, num_frames - crop_len
            if lo_min <= lo_max and crop_len < num_frames:
                c_lo = self.rng.randint(lo_min, lo_max)
                c_hi = c_lo + crop_len
                v_clip = v_clip[c_lo:c_hi]
                v_geo = v_geo[c_lo:c_hi]
                v_asr = v_asr[c_lo:c_hi]
                v_ocr = v_ocr[c_lo:c_hi]
                v_audio = v_audio[c_lo:c_hi]
                asr_lex = asr_lex[c_lo:c_hi]
                ocr_lex = ocr_lex[c_lo:c_hi]
                target = target[c_lo:c_hi]
                shift_s = float(c_lo) / fps
                dur_s = float(crop_len) / fps
                gt_spans = [(max(0.0, s - shift_s), min(dur_s, e - shift_s)) for s, e in gt_spans]

        q_clip = q_bundle["q_clip"].float()
        q_geo = q_bundle["q_geo"].float()
        q_coords = q_bundle["q_coords"].float()
        q_osm = q_bundle["q_osm"].float() if "q_osm" in q_bundle else torch.zeros(clip_dim)
        q_audio = q_bundle["q_audio"].float() if "q_audio" in q_bundle else torch.zeros(v_audio.shape[-1])
        has_geo = bool(q_bundle.get("has_geo", True))

        if self.shuffle_coords and has_geo and len(self.geo_pool) >= 2:
            alt_candidates = [g for g in self.geo_pool if g[0] != spec["query_video_id"]]
            if alt_candidates:
                _, q_geo, q_coords, q_osm = alt_candidates[idx % len(alt_candidates)]

        return {
            "video_id": vid,
            "query_text": q_text,
            "fps": fps,
            "v_clip": v_clip,
            "v_geo": v_geo,
            "v_asr": v_asr,
            "v_ocr": v_ocr,
            "v_audio": v_audio,
            "asr_lex": asr_lex,
            "ocr_lex": ocr_lex,
            "q_clip": q_clip,
            "q_geo": q_geo,
            "q_osm": q_osm,
            "q_audio": q_audio,
            "q_coords": q_coords,
            "has_geo": torch.tensor(1.0 if has_geo else 0.0, dtype=torch.float32),
            "is_present": torch.tensor(0.0 if spec["is_absent"] else 1.0, dtype=torch.float32),
            "target": target,
            "gt_spans": gt_spans,
            "is_absent": bool(spec["is_absent"]),
            "is_spoken": is_spoken,
            "has_ocr_match": has_ocr_match,
            "geo_spread_km": float(self.video_geo_spread_km.get(vid, 0.0)),
            "is_multicity": bool(self.video_geo_spread_km.get(vid, 0.0) > 10.0),
        }


def collate_geospan_batch(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """Right-pad variable-length videos in a batch and build valid/padding masks."""
    bsz = len(batch)
    raw_max_t = max(item["v_clip"].shape[0] for item in batch)
    # Snap large T to fixed buckets so Apple MPS/CUDA graph caches stay warm (no per-shape recompile)
    if raw_max_t > 64:
        max_t = next((b for b in (256, 512, 768, 900, 1200) if raw_max_t <= b), raw_max_t)
    else:
        max_t = raw_max_t
    clip_dim = batch[0]["v_clip"].shape[-1]
    geo_dim = batch[0]["v_geo"].shape[-1]
    aud_dim = batch[0]["v_audio"].shape[-1]

    v_clip = torch.zeros(bsz, max_t, clip_dim, dtype=torch.float32)
    v_geo = torch.zeros(bsz, max_t, geo_dim, dtype=torch.float32)
    v_asr = torch.zeros(bsz, max_t, clip_dim, dtype=torch.float32)
    v_ocr = torch.zeros(bsz, max_t, clip_dim, dtype=torch.float32)
    v_audio = torch.zeros(bsz, max_t, aud_dim, dtype=torch.float32)
    asr_lex = torch.zeros(bsz, max_t, dtype=torch.float32)
    ocr_lex = torch.zeros(bsz, max_t, dtype=torch.float32)
    target = torch.zeros(bsz, max_t, dtype=torch.float32)
    valid_mask = torch.zeros(bsz, max_t, dtype=torch.bool)
    padding_mask = torch.ones(bsz, max_t, dtype=torch.bool)

    for i, item in enumerate(batch):
        t = item["v_clip"].shape[0]
        v_clip[i, :t] = item["v_clip"]
        v_geo[i, :t] = item["v_geo"]
        v_asr[i, :t] = item["v_asr"]
        v_ocr[i, :t] = item["v_ocr"]
        v_audio[i, :t] = item["v_audio"]
        asr_lex[i, :t] = item["asr_lex"]
        ocr_lex[i, :t] = item["ocr_lex"]
        target[i, :t] = item["target"]
        valid_mask[i, :t] = True
        padding_mask[i, :t] = False

    return {
        "video_ids": [item["video_id"] for item in batch],
        "query_texts": [item["query_text"] for item in batch],
        "fps": [item["fps"] for item in batch],
        "gt_spans": [item["gt_spans"] for item in batch],
        "is_absent": [item["is_absent"] for item in batch],
        "is_spoken": [item["is_spoken"] for item in batch],
        "has_ocr_match": [item["has_ocr_match"] for item in batch],
        "geo_spread_km": [item["geo_spread_km"] for item in batch],
        "is_multicity": [item["is_multicity"] for item in batch],
        "v_clip": v_clip,
        "v_geo": v_geo,
        "v_asr": v_asr,
        "v_ocr": v_ocr,
        "v_audio": v_audio,
        "asr_lex": asr_lex,
        "ocr_lex": ocr_lex,
        "q_clip": torch.stack([item["q_clip"] for item in batch]),
        "q_geo": torch.stack([item["q_geo"] for item in batch]),
        "q_osm": torch.stack([item["q_osm"] for item in batch]),
        "q_audio": torch.stack([item["q_audio"] for item in batch]),
        "q_coords": torch.stack([item["q_coords"] for item in batch]),
        "has_geo": torch.stack([item["has_geo"] for item in batch]),
        "is_present": torch.stack([item["is_present"] for item in batch]),
        "target": target,
        "valid_mask": valid_mask,
        "padding_mask": padding_mask,
    }


class LengthBucketBatchSampler(BatchSampler):
    """Groups similar-length sequences to minimize quadratic attention padding waste."""

    def __init__(
        self,
        lengths: list[int],
        batch_size: int,
        shuffle: bool = True,
        seed: int = 42,
    ) -> None:
        self.lengths = lengths
        self.batch_size = max(1, int(batch_size))
        self.shuffle = shuffle
        self.seed = seed
        self._epoch = 0

    def __iter__(self):
        rng = random.Random(self.seed + self._epoch)
        self._epoch += 1
        n = len(self.lengths)
        if self.shuffle:
            # Jitter lengths slightly so batches vary across epochs while staying tightly bucketed
            order = sorted(
                range(n),
                key=lambda i: self.lengths[i] + rng.uniform(-32.0, 32.0),
            )
        else:
            order = sorted(range(n), key=lambda i: self.lengths[i])
        batches = [order[i : i + self.batch_size] for i in range(0, n, self.batch_size)]
        if self.shuffle:
            rng.shuffle(batches)
        yield from batches

    def __len__(self) -> int:
        return (len(self.lengths) + self.batch_size - 1) // self.batch_size