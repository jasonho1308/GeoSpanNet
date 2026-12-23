"""Shared GeoRef proposal features, train-only ridge fitting and inference."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.functional import normalize

from .eval.metrics import smooth_probabilities, temporal_iou

DURATIONS_S = (8, 16, 32, 64, 128, 256)


def standardize(x):
    arr = np.asarray(x, dtype=np.float64)
    return np.clip((arr-arr.mean()) / max(arr.std(), 1e-4), -3, 3)


def proposals(curve, fps):
    """Use a duration bank around visual/text maxima, then rank by segment contrast."""
    n = len(curve)
    peaks = sorted(range(n), key=lambda i: (-curve[i], i))
    anchors = []
    for i in peaks:
        if all(abs(i-j) >= max(1, round(6*fps)) for j in anchors):
            anchors.append(i)
            if len(anchors) >= 16:
                break
    prefix = np.r_[0., np.cumsum(curve)]
    pool = []
    for s, e in sorted({(max(0, min(n-w, p-round(f*w))), max(0, min(n-w, p-round(f*w)))+w)
                        for p in anchors for w in {min(n,max(2,round(t*fps))) for t in DURATIONS_S}
                        for f in (.25, .5, .75)}):
        inside = (prefix[e]-prefix[s])/(e-s)
        l, r = max(0, s-(e-s)//2), min(n, e+(e-s)//2)
        outside = ((prefix[s]-prefix[l])+(prefix[r]-prefix[e])) / max(1, (s-l)+(r-e))
        pool.append((s,e,float(inside-.35*outside+.10*curve[s:e].max())))
    return sorted(pool, key=lambda x: (-x[2], x[0], x[1]))

RIDGE_ALPHA = .1


def curve_features(curve, s, e):
    seg=curve[s:e]; w=max(1,(e-s)//2)
    flank=np.r_[curve[max(0,s-w):s],curve[e:e+w]]
    mean=float(seg.mean())
    return [mean, float(seg.max()), float(seg.std()), mean-float(flank.mean()) if flank.size else 0.]


def fit_ranker(xs, ys):
    """Query-balanced weighted ridge; the normalizer sees training proposals only."""
    X, y = np.concatenate(xs), np.concatenate(ys)
    w = np.concatenate([np.full(len(t), 1./len(t)) for t in ys]); w /= w.sum()
    mean = w @ X
    std = np.sqrt(w @ (X-mean)**2).clip(min=1e-6)
    Z=(X-mean)/std
    yw=float(w @ y)
    coef=np.linalg.solve(Z.T @ (w[:,None]*Z)+RIDGE_ALPHA*np.eye(X.shape[1]),Z.T @ (w*(y-yw)))
    if not np.all(np.isfinite(coef)):
        raise ValueError('Non-finite ranker coefficients')
    return {'mean':mean,'std':std,'coef':coef,'intercept':yw}


def predict(model, x):
    return (x-model['mean'])/model['std'] @ model['coef'] + model['intercept']


def compute_georef_curves(
    v_clip: torch.Tensor,
    ref_embs: torch.Tensor | None,
    q_osm: torch.Tensor,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """Return (ref_max, ref_mean, ref_contrastive, has_ref) curves of length T.

    ref_contrastive subtracts generic category similarity (v_clip @ q_osm) and
    video-mean visual hubness without using any information about other queries.
    """
    n = len(v_clip)
    if ref_embs is None or len(ref_embs) == 0:
        z = np.zeros(n, dtype=np.float64)
        return z, z, z, False

    refs = normalize(ref_embs.float(), dim=-1)  # [K, 512]
    sims = (v_clip @ refs.T).numpy()  # [T, K]
    ref_max = sims.max(axis=-1).astype(np.float64)
    mean_vec = normalize(refs.mean(dim=0), dim=0)
    ref_mean = (v_clip @ mean_vec).numpy().astype(np.float64)

    # Frame-level hubness correction using ONLY query's own category prompt + video mean frame
    # (100% deployable single-query inference, zero cross-query leakage)
    v_mean = normalize(v_clip.mean(dim=0), dim=0)
    v_centered = normalize(v_clip - 0.5 * v_mean.unsqueeze(0), dim=-1)
    r_centered = normalize(refs - 0.5 * v_mean.unsqueeze(0), dim=-1)
    ref_centered = (v_centered @ r_centered.T).max(axis=-1).values.numpy().astype(np.float64)

    if q_osm.norm() > 1e-6:
        osm_sim = (v_clip @ normalize(q_osm.float(), dim=0)).numpy().astype(np.float64)
        ref_contrastive = standardize(ref_centered) - 0.35 * standardize(osm_sim)
    else:
        ref_contrastive = standardize(ref_centered)
    return ref_max, ref_mean, ref_contrastive, True

def base_features(item: dict[str, Any]) -> tuple[list[tuple[int, int, float]], np.ndarray]:
    fps = float(item["fps"])
    q = F.normalize(item["q_clip"].float(), dim=0)
    clip = standardize((F.normalize(item["v_clip"].float(), dim=-1) @ q).numpy())

    def _text(feats: torch.Tensor, lexical: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
        mask = feats.float().norm(dim=-1).numpy() > 1e-6
        semantic = (F.normalize(feats.float(), dim=-1) @ q).numpy()
        return (
            np.where(mask, 0.35 * np.maximum(0.0, standardize(semantic)) + 1.5 * lexical.float().numpy(), 0.0),
            mask.astype(float),
        )

    asr, asr_mask = _text(item["v_asr"], item["asr_lex"])
    ocr, ocr_mask = _text(item["v_ocr"], item["ocr_lex"])
    base = smooth_probabilities(clip + asr + ocr, 3)
    pool = proposals(base, fps)
    n = len(base)
    x = []
    for s, e, score in pool:
        x.append(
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
        )
    return pool, np.asarray(x)

def load_ranker(path: Path):
    obj = json.loads(path.read_text(encoding="utf-8"))
    if obj.get("format") != "georef-ridge-v1":
        raise ValueError("Unsupported GeoRef weight format")
    model = {k: np.asarray(obj[k], dtype=np.float64) for k in ("mean", "std", "coef")}
    if any(v.shape != (23,) or not np.isfinite(v).all() for v in model.values()):
        raise ValueError("Expected 23 finite coefficients per vector")
    model["intercept"] = float(obj["intercept"])
    if not np.isfinite(model["intercept"]) or np.any(model["std"] <= 0):
        raise ValueError("Invalid normalization or intercept")
    return model, {f.__name__: f for f in (base_features, predict, standardize, proposals,
                                          compute_georef_curves, curve_features)}


def export(manifest: Path, features: Path, out: Path, allow_partial: bool = False):
    from .data.dataset import GeoSpanDataset
    from .train import discover_split_files

    groups = discover_split_files(features, manifest)
    rows = json.loads(manifest.read_text(encoding="utf-8"))
    expected = sum(row["split"] == "train" for row in rows)
    if not groups["train"] or (len(groups["train"]) != expected and not allow_partial):
        raise ValueError(f"Found {len(groups['train'])}/{expected} training bundles. Check feature coverage.")
    ds = GeoSpanDataset(groups["train"], absent_ratio=0.0, seed=42)
    xs, ys = [], []
    for item in ds:
        if not len(item["v_clip"]):
            continue
        fps = item["fps"]
        pool, x = base_features(item)
        xs.append(x)
        ys.append(np.asarray([max(temporal_iou((s/fps, e/fps), t) for t in item["gt_spans"])
                              for s, e, _ in pool]))
    if not xs:
        raise ValueError("No positive training queries")
    model = fit_ranker(xs, ys)
    obj = {k: np.asarray(v).tolist() for k, v in model.items()}
    obj.update(format="georef-ridge-v1", train_videos=len(ds.videos), train_queries=len(xs),
               expected_train_videos=expected, ridge_alpha=RIDGE_ALPHA)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    restored, _ = load_ranker(out)
    np.testing.assert_allclose(predict(model, xs[0]), predict(restored, xs[0]))
    print(f"Saved {out}: {len(ds.videos)}/{expected} train videos, {len(xs)} positive queries")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--features", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--allow-partial", action="store_true", help="Use only available training features")
    export(**vars(p.parse_args()))
