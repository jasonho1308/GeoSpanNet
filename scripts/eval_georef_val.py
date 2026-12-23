#!/usr/bin/env python3
"""Evaluate GeoRef (Wikimedia Commons visual reference matching) on Clean97 val.

Strictly validation-only (zero test bundles opened).
Tests:
  1. Pairwise spatial-scale resolution (<2km, 2-25km, 25-250km, >250km, same-category)
     comparing CLIP text, GeoCLIP coords, Text2Geo, GeoRef-Max, GeoRef-Mean,
     GeoRef-Contrastive (category-background-subtracted, zero cross-query leakage),
     and CLIP + GeoRef fusion.
  2. Full-video proposal reranking on all 121 val queries (11 creators) with paired
     creator-bootstrap 95% CIs and time-shifted GeoRef negative control.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from math import asin, cos, radians, sin, sqrt
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn.functional import normalize

from geospannet.ranker import compute_georef_curves
from geospannet.data.dataset import GeoSpanDataset
from geospannet.eval.metrics import smooth_probabilities, temporal_iou
from geospannet.models.geo_encoder import NeuralTextToGeoEncoder
from probe_geo_rerank import paired, proposals, standardize
from train_proposal_ranker import coverage, curve_features, fit_ranker, key, predict


def haversine_km(a: tuple[float, float], b: tuple[float, float]) -> float:
    lat1, lon1 = map(radians, a)
    lat2, lon2 = map(radians, b)
    t = sin((lat2 - lat1) / 2) ** 2 + cos(lat1) * cos(lat2) * sin((lon2 - lon1) / 2) ** 2
    return 12742.0 * asin(sqrt(max(0.0, min(1.0, t))))


def dist_bucket(km: float) -> str:
    if km < 2.0:
        return "<2km"
    if km < 25.0:
        return "2-25km"
    if km < 250.0:
        return "25-250km"
    return ">250km"


def eval_pairwise(
    val_paths: list[Path],
    val_manifest: dict,
    georef_map: dict,
    encoder: NeuralTextToGeoEncoder,
) -> dict:
    pair_rows = []
    for path in val_paths:
        vid = path.stem
        row = val_manifest[vid]
        b = torch.load(path, map_location="cpu", weights_only=True)
        fps = float(b["fps"])
        v_clip = normalize(b["v_clip"].float(), dim=-1)
        v_geo = normalize(b["v_geo"].float(), dim=-1)
        n = len(v_clip)
        times = np.arange(n) / fps

        by_key = {key(vid, s["query"], [(s["t_start"], s["t_end"])]): s for s in row["spans"]}
        items = []
        for q in b["queries"]:
            k = key(vid, q["query"], [(q["t_start"], q["t_end"])])
            s = by_key.get(k)
            if not s or not s.get("has_geo") or not q.get("has_geo"):
                continue
            ii = np.flatnonzero((times >= s["t_start"]) & (times < s["t_end"]))
            if len(ii) < 3:
                continue
            q_clip = normalize(q["q_clip"].float(), dim=0)
            q_geo = normalize(q["q_geo"].float(), dim=0)
            q_osm = q["q_osm"].float() if q["q_osm"].float().norm() > 1e-6 else torch.zeros_like(q_clip)
            t2g_emb, _ = encoder(q_clip.unsqueeze(0))
            t2g_emb = normalize(t2g_emb[0], dim=0)

            ref_key = (vid, q["query"], round(float(s["t_start"]), 3), round(float(s["t_end"]), 3))
            ref_entry = georef_map.get(ref_key)
            ref_embs = ref_entry["embs"] if ref_entry else None
            ref_max, ref_mean, ref_contr, has_ref = compute_georef_curves(v_clip, ref_embs, q_osm)

            clip_c = (v_clip @ q_clip).numpy().astype(np.float64)
            geo_c = (v_geo @ q_geo).numpy().astype(np.float64)
            t2g_c = (v_geo @ t2g_emb).numpy().astype(np.float64)
            clip_plus_ref = standardize(clip_c) + (0.6 * standardize(ref_max) if has_ref else 0.0)
            clip_plus_contr = standardize(clip_c) + (0.6 * standardize(ref_contr) if has_ref else 0.0)
            g = s["geo"]
            items.append(
                {
                    "query": q["query"],
                    "t_start": s["t_start"],
                    "t_end": s["t_end"],
                    "ii": ii,
                    "lat": float(g["lat"]),
                    "lon": float(g["lon"]),
                    "cat": (g.get("category"), g.get("type")),
                    "has_ref": has_ref,
                    "n_refs": int(len(ref_embs)) if ref_embs is not None else 0,
                    "curves": {
                        "clip": clip_c,
                        "geoclip": geo_c,
                        "text2geo": t2g_c,
                        "georef_max": ref_max,
                        "georef_mean": ref_mean,
                        "georef_contrastive": ref_contr,
                        "clip_plus_georef": clip_plus_ref,
                        "clip_plus_georef_contr": clip_plus_contr,
                    },
                }
            )

        for i, a in enumerate(items):
            for j, z in enumerate(items):
                if i == j or max(a["t_start"], z["t_start"]) < min(a["t_end"], z["t_end"]):
                    continue
                d_km = haversine_km((a["lat"], a["lon"]), (z["lat"], z["lon"]))
                if d_km < 0.05:
                    continue
                same_cat = a["cat"] == z["cat"] and a["cat"][0] not in ("boundary", "place", None)
                row_out = {
                    "vid": vid,
                    "creator": row["channel_id"],
                    "query_a": a["query"],
                    "query_b": z["query"],
                    "distance_km": round(d_km, 3),
                    "bucket": dist_bucket(d_km),
                    "same_category": same_cat,
                    "has_ref": a["has_ref"],
                    "n_refs": a["n_refs"],
                }
                for name, curve in a["curves"].items():
                    sa = float(curve[a["ii"]].mean())
                    sz = float(curve[z["ii"]].mean())
                    row_out[name] = 0.5 if abs(sa - sz) < 1e-9 else (1.0 if sa > sz else 0.0)
                pair_rows.append(row_out)

    methods = [
        "clip",
        "geoclip",
        "text2geo",
        "georef_max",
        "georef_mean",
        "georef_contrastive",
        "clip_plus_georef",
        "clip_plus_georef_contr",
    ]

    def agg(sub: list[dict]) -> dict:
        if not sub:
            return {"pairs": 0}
        return {
            "pairs": len(sub),
            "videos": len({r["vid"] for r in sub}),
            "creators": len({r["creator"] for r in sub}),
            "ref_coverage": round(float(np.mean([r["has_ref"] for r in sub])), 4),
            "acc": {m: round(float(np.mean([r[m] for r in sub])), 4) for m in methods},
        }

    buckets = ["<2km", "2-25km", "25-250km", ">250km"]
    return {
        "all_pairs": agg(pair_rows),
        "all_pairs_with_ref": agg([r for r in pair_rows if r["has_ref"]]),
        "by_distance": {b: agg([r for r in pair_rows if r["bucket"] == b]) for b in buckets},
        "by_distance_with_ref": {b: agg([r for r in pair_rows if r["bucket"] == b and r["has_ref"]]) for b in buckets},
        "same_category": agg([r for r in pair_rows if r["same_category"]]),
        "same_category_under_25km": agg([r for r in pair_rows if r["same_category"] and r["distance_km"] < 25.0]),
        "same_category_under_25km_with_ref": agg(
            [r for r in pair_rows if r["same_category"] and r["distance_km"] < 25.0 and r["has_ref"]]
        ),
    }


def eval_proposal_rerank(
    groups: dict,
    paths: dict,
    georef_map: dict,
) -> dict:
    """Fit no_geo ranker on train (34 videos), then test zero-shot GeoRef residual
    (and time-shifted GeoRef control) on val (12 videos, 121 queries, 11 creators).
    """
    train_x, train_y = [], []
    ds_train = GeoSpanDataset(paths["train"], absent_ratio=0.0, seed=42)
    allowed_tr = {
        key(v, sp["query"], [(sp["t_start"], sp["t_end"])])
        for v, r in groups["train"].items()
        for sp in r["spans"]
        if v in ds_train.videos
    }
    for item in ds_train:
        vid = item["video_id"]
        k = key(vid, item["query_text"], item["gt_spans"])
        if k not in allowed_tr or not len(item["v_clip"]):
            continue
        fps = item["fps"]
        q = normalize(item["q_clip"], dim=0)
        clip = standardize((normalize(item["v_clip"], dim=-1) @ q).numpy())

        def text(feats, lexical):
            mask = feats.norm(dim=-1).numpy() > 1e-6
            semantic = (normalize(feats, dim=-1) @ q).numpy()
            return np.where(mask, 0.35 * np.maximum(0, standardize(semantic)) + 1.5 * lexical.numpy(), 0), mask.astype(float)

        asr, asr_mask = text(item["v_asr"], item["asr_lex"])
        ocr, ocr_mask = text(item["v_ocr"], item["ocr_lex"])
        base = smooth_probabilities(clip + asr + ocr, 3)
        pool = proposals(base, fps)
        n = len(base)
        x = np.asarray(
            [
                [
                    score,
                    np.log1p((e - s) / fps),
                    (e - s) / n,
                    s / n,
                    e / n,
                    float(asr_mask[s:e].mean()),
                    float(ocr_mask[s:e].mean()),
                    *curve_features(clip, s, e),
                    *curve_features(asr, s, e),
                    *curve_features(ocr, s, e),
                    *curve_features(np.minimum(asr, ocr), s, e),
                ]
                for s, e, score in pool
            ]
        )
        y = np.asarray([max(temporal_iou((s / fps, e / fps), target) for target in item["gt_spans"]) for s, e, _ in pool])
        train_x.append(x)
        train_y.append(y)

    no_geo_model = fit_ranker(train_x, train_y)

    # Evaluate on val with zero-shot GeoRef residual fusion (weights tested + shifted control)
    ds_val = GeoSpanDataset(paths["val"], absent_ratio=0.0, seed=42)
    allowed_val = {
        key(v, sp["query"], [(sp["t_start"], sp["t_end"])])
        for v, r in groups["val"].items()
        for sp in r["spans"]
        if v in ds_val.videos
    }
    weights = (0.04, 0.08, 0.12, 0.20)
    val_rows = []
    for item in ds_val:
        vid = item["video_id"]
        k = key(vid, item["query_text"], item["gt_spans"])
        if k not in allowed_val or not len(item["v_clip"]):
            continue
        fps = item["fps"]
        v_clip = normalize(item["v_clip"], dim=-1)
        q = normalize(item["q_clip"], dim=0)
        clip = standardize((v_clip @ q).numpy())

        def text(feats, lexical):
            mask = feats.norm(dim=-1).numpy() > 1e-6
            semantic = (normalize(feats, dim=-1) @ q).numpy()
            return np.where(mask, 0.35 * np.maximum(0, standardize(semantic)) + 1.5 * lexical.numpy(), 0), mask.astype(float)

        asr, asr_mask = text(item["v_asr"], item["asr_lex"])
        ocr, ocr_mask = text(item["v_ocr"], item["ocr_lex"])
        base = smooth_probabilities(clip + asr + ocr, 3)

        # Also check proposal pool WITH GeoRef added to proposal generation curve!
        ref_key = (vid, item["query_text"], round(float(item["gt_spans"][0][0]), 3), round(float(item["gt_spans"][0][1]), 3))
        ref_entry = georef_map.get(ref_key)
        ref_embs = ref_entry["embs"] if ref_entry else None
        q_osm = item["q_osm"].float() if item["q_osm"].float().norm() > 1e-6 else torch.zeros_like(q)
        ref_max, ref_mean, ref_contr, has_ref = compute_georef_curves(v_clip, ref_embs, q_osm)

        ref_curve = smooth_probabilities(standardize(ref_max), 3) if has_ref else np.zeros(len(base))
        ref_contr_curve = smooth_probabilities(standardize(ref_contr), 3) if has_ref else np.zeros(len(base))
        ref_shifted = np.roll(ref_curve, max(1, len(base) // 2))
        ref_contr_shifted = np.roll(ref_contr_curve, max(1, len(base) // 2))

        pool = proposals(base, fps)
        n = len(base)
        x = np.asarray(
            [
                [
                    score,
                    np.log1p((e - s) / fps),
                    (e - s) / n,
                    s / n,
                    e / n,
                    float(asr_mask[s:e].mean()),
                    float(ocr_mask[s:e].mean()),
                    *curve_features(clip, s, e),
                    *curve_features(asr, s, e),
                    *curve_features(ocr, s, e),
                    *curve_features(np.minimum(asr, ocr), s, e),
                ]
                for s, e, score in pool
            ]
        )
        y = np.asarray([max(temporal_iou((s / fps, e / fps), target) for target in item["gt_spans"]) for s, e, _ in pool])
        base_pred = predict(no_geo_model, x)

        # Compute per-proposal GeoRef contrast score (mean + 0.5*(mean - flank))
        def prop_signal(curve: np.ndarray) -> np.ndarray:
            if not has_ref:
                return np.zeros(len(pool), dtype=np.float64)
            vals = []
            for s, e, _ in pool:
                cf = curve_features(curve, s, e)
                vals.append(0.5 * cf[0] + 0.5 * cf[3])  # mean + inside-vs-flank contrast
            arr = np.asarray(vals, dtype=np.float64)
            return standardize(arr)

        sig_ref = prop_signal(ref_curve)
        sig_ref_sh = prop_signal(ref_shifted)
        sig_contr = prop_signal(ref_contr_curve)
        sig_contr_sh = prop_signal(ref_contr_shifted)

        row_res = {
            "vid": vid,
            "creator": groups["val"][vid]["channel_id"],
            "query": item["query_text"],
            "geo_labeled": bool(item["has_geo"]),
            "has_ref": has_ref,
            "no_text": not item["is_spoken"] and not item["has_ocr_match"],
            "no_geo": float(y[base_pred.argmax()]),
        }
        # Scale residual relative to base_pred std per query so weights are interpretable
        b_std = max(float(base_pred.std()), 1e-4)
        for w in weights:
            tag = f"{int(round(w * 100)):02d}"
            row_res[f"georef_w{tag}"] = float(y[(base_pred + w * b_std * sig_ref).argmax()])
            row_res[f"georef_sh_w{tag}"] = float(y[(base_pred + w * b_std * sig_ref_sh).argmax()])
            row_res[f"georef_contr_w{tag}"] = float(y[(base_pred + w * b_std * sig_contr).argmax()])
            row_res[f"georef_contr_sh_w{tag}"] = float(y[(base_pred + w * b_std * sig_contr_sh).argmax()])
        val_rows.append(row_res)

    slice_defs = {
        "all": lambda r: True,
        "geo_labeled": lambda r: r["geo_labeled"],
        "has_georef": lambda r: r["has_ref"],
        "has_georef_no_text": lambda r: r["has_ref"] and r["no_text"],
    }
    summary = {}
    for sname, fn in slice_defs.items():
        sub = [r for r in val_rows if fn(r)]
        if not sub:
            summary[sname] = {"queries": 0}
            continue
        block = {
            "queries": len(sub),
            "videos": len({r["vid"] for r in sub}),
            "creators": len({r["creator"] for r in sub}),
            "no_geo": {
                "mIoU": round(float(np.mean([r["no_geo"] for r in sub])), 4),
                "R1@0.5": round(float(np.mean([r["no_geo"] >= 0.5 for r in sub])), 4),
            },
            "weights": {},
        }
        for w in weights:
            tag = f"{int(round(w * 100)):02d}"
            k_g = f"georef_w{tag}"
            k_s = f"georef_sh_w{tag}"
            k_c = f"georef_contr_w{tag}"
            k_cs = f"georef_contr_sh_w{tag}"
            block["weights"][f"w={w:.2f}"] = {
                "georef_mIoU": round(float(np.mean([r[k_g] for r in sub])), 4),
                "georef_R1@0.5": round(float(np.mean([r[k_g] >= 0.5 for r in sub])), 4),
                "georef_vs_no_geo": paired(sub, k_g, lambda r: True),
                "georef_vs_shifted": paired([dict(r, no_geo=r[k_s]) for r in sub], k_g, lambda r: True),
                "georef_shifted_mIoU": round(float(np.mean([r[k_s] for r in sub])), 4),
                "contr_mIoU": round(float(np.mean([r[k_c] for r in sub])), 4),
                "contr_R1@0.5": round(float(np.mean([r[k_c] >= 0.5 for r in sub])), 4),
                "contr_vs_no_geo": paired(sub, k_c, lambda r: True),
                "contr_vs_shifted": paired([dict(r, no_geo=r[k_cs]) for r in sub], k_c, lambda r: True),
                "contr_shifted_mIoU": round(float(np.mean([r[k_cs] for r in sub])), 4),
            }
        summary[sname] = block
    return summary


@torch.inference_mode()
def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--features", type=Path, required=True)
    p.add_argument("--georef-pt", type=Path, required=True)
    p.add_argument("--geo-checkpoint", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    t0 = time.monotonic()
    torch.set_num_threads(4)

    raw = a.manifest.read_bytes()
    groups, paths = coverage(json.loads(raw), a.features)
    georef_map = torch.load(a.georef_pt, map_location="cpu", weights_only=True)
    ckpt = torch.load(a.geo_checkpoint, map_location="cpu", weights_only=True)
    encoder = NeuralTextToGeoEncoder(
        **{k: ckpt[k] for k in ("text_dim", "geo_dim", "hidden_dim", "num_blocks")}
    ).eval()
    encoder.load_state_dict(ckpt["state_dict"], strict=True)

    pw = eval_pairwise(paths["val"], groups["val"], georef_map, encoder)
    rr = eval_proposal_rerank(groups, paths, georef_map)

    out = {
        "scope": "val_only_georef_evaluation_no_test",
        "manifest_sha256": hashlib.sha256(raw).hexdigest(),
        "georef_spans_loaded": len(georef_map),
        "elapsed_s": round(time.monotonic() - t0, 2),
        "pairwise_spatial_scale": pw,
        "proposal_rerank": rr,
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()