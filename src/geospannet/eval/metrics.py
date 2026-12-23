"""Interval decoding and evaluation metrics with video-level bootstrap CIs."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np


def smooth_probabilities(probs: np.ndarray, kernel: int = 3) -> np.ndarray:
    if kernel <= 1 or len(probs) < kernel:
        return probs
    pad = kernel // 2
    padded = np.pad(probs, (pad, pad), mode="edge")
    weights = np.ones(kernel, dtype=np.float32) / float(kernel)
    return np.convolve(padded, weights, mode="valid")[: len(probs)]


def decode_intervals(
    probs: np.ndarray,
    fps: float,
    threshold: float = 0.5,
    smooth_kernel: int = 3,
    min_span_frames: int = 2,
) -> list[tuple[float, float, float]]:
    """Convert per-frame probabilities into ranked (t_start, t_end, score) intervals."""
    smoothed = smooth_probabilities(probs, kernel=smooth_kernel)
    active = smoothed >= threshold
    intervals: list[tuple[float, float, float]] = []

    idx = 0
    n = len(active)
    while idx < n:
        if not active[idx]:
            idx += 1
            continue
        start_i = idx
        while idx < n and active[idx]:
            idx += 1
        end_i = idx
        if end_i - start_i >= min_span_frames:
            t_start = float(start_i) / float(fps)
            t_end = float(end_i) / float(fps)
            score = float(smoothed[start_i:end_i].mean())
            intervals.append((t_start, t_end, score))

    intervals.sort(key=lambda x: x[2], reverse=True)
    return intervals


def temporal_iou(pred: tuple[float, float], gt: tuple[float, float]) -> float:
    inter = max(0.0, min(pred[1], gt[1]) - max(pred[0], gt[0]))
    union = max(pred[1], gt[1]) - min(pred[0], gt[0])
    return float(inter / union) if union > 0.0 else 0.0


def nms_1d(
    intervals: list[tuple[float, float, float]],
    iou_threshold: float = 0.5,
    top_k: int = 10,
) -> list[tuple[float, float, float]]:
    """Greedy 1D Non-Maximum Suppression over ranked (t_start, t_end, score) intervals."""
    ordered = sorted(intervals, key=lambda x: x[2], reverse=True)
    kept: list[tuple[float, float, float]] = []
    for cand in ordered:
        if all(temporal_iou((cand[0], cand[1]), (k[0], k[1])) < iou_threshold for k in kept):
            kept.append(cand)
            if len(kept) >= top_k:
                break
    return kept


def decode_boundary_intervals(
    probs: np.ndarray,
    boundary_preds: np.ndarray,
    fps: float,
    threshold: float = 0.5,
    smooth_kernel: int = 3,
    min_span_frames: int = 2,
    nms_iou: float = 0.5,
) -> list[tuple[float, float, float]]:
    """Decode anchor-free (d_left, d_right) boundary predictions via 1D-NMS."""
    n = len(probs)
    if n == 0 or len(boundary_preds) != n:
        return decode_intervals(probs, fps=fps, threshold=threshold, smooth_kernel=smooth_kernel, min_span_frames=min_span_frames)
    smoothed = smooth_probabilities(probs, kernel=smooth_kernel)
    active_idx = np.nonzero(smoothed >= threshold)[0]
    if len(active_idx) == 0:
        return []
    if len(active_idx) > 64:
        top_local = np.argpartition(-smoothed[active_idx], 64)[:64]
        active_idx = active_idx[top_local]

    dur = float(n) / float(fps)
    min_dur = float(min_span_frames) / float(fps)
    proposals: list[tuple[float, float, float]] = []
    for t in active_idx:
        p_t = (float(t) + 0.5) / float(n)
        dl = float(boundary_preds[t, 0])
        dr = float(boundary_preds[t, 1])
        s_norm = max(0.0, min(1.0, p_t - dl))
        e_norm = max(0.0, min(1.0, p_t + dr))
        t_start = s_norm * dur
        t_end = e_norm * dur
        if t_end - t_start < min_dur:
            continue
        s_i = max(0, min(n - 1, int(np.floor(s_norm * n))))
        e_i = max(s_i + 1, min(n, int(np.ceil(e_norm * n))))
        span_mean = float(smoothed[s_i:e_i].mean())
        score = 0.5 * float(smoothed[t]) + 0.5 * span_mean
        proposals.append((t_start, t_end, score))

    if not proposals:
        return decode_intervals(probs, fps=fps, threshold=threshold, smooth_kernel=smooth_kernel, min_span_frames=min_span_frames)
    return nms_1d(proposals, iou_threshold=nms_iou, top_k=10)


def decode_moment_spans(
    moment_spans: np.ndarray,
    moment_probs: np.ndarray,
    fps: float,
    num_frames: int,
    threshold: float = 0.5,
    min_span_frames: int = 2,
    nms_iou: float = 0.65,
) -> list[tuple[float, float, float]]:
    """Decode Moment-DETR predicted normalized [start, end] spans and probabilities."""
    dur = float(num_frames) / float(fps)
    min_dur = float(min_span_frames) / float(fps)
    proposals: list[tuple[float, float, float]] = []
    for (s_n, e_n), sc in zip(moment_spans, moment_probs):
        if float(sc) < threshold:
            continue
        t_start = max(0.0, min(dur, float(s_n) * dur))
        t_end = max(0.0, min(dur, float(e_n) * dur))
        if t_end - t_start >= min_dur:
            proposals.append((t_start, t_end, float(sc)))
    return nms_1d(proposals, iou_threshold=nms_iou, top_k=10)


def _query_temporal_ap(probs: np.ndarray, target: np.ndarray) -> float:
    """Frame-level average precision (handles multiple visits naturally)."""
    positives = int((target > 0.5).sum())
    if positives == 0:
        return 0.0
    order = np.argsort(-probs)
    y_sorted = (target[order] > 0.5).astype(np.float32)
    cum_tp = np.cumsum(y_sorted)
    ranks = np.arange(1, len(y_sorted) + 1, dtype=np.float32)
    precisions = cum_tp / ranks
    return float((precisions * y_sorted).sum() / positives)


def _binary_auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Threshold-free ROC-AUC for video-level query presence vs absence."""
    pos = scores[labels > 0.5]
    neg = scores[labels <= 0.5]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    diff = pos[:, None] - neg[None, :]
    return float((np.sum(diff > 0) + 0.5 * np.sum(diff == 0)) / (len(pos) * len(neg)))


def evaluate_predictions(
    records: list[dict[str, Any]],
    threshold: float = 0.5,
    smooth_kernel: int = 3,
    min_span_frames: int = 2,
    presence_threshold: float | None = None,
) -> dict[str, float]:
    """Compute R1@0.3/0.5/0.7, mIoU, Boundary MAE, Temporal AP, Presence AUROC, and Absent FPR."""
    pos_ious: list[float] = []
    boundary_maes: list[float] = []
    aps: list[float] = []
    pres_scores: list[float] = []
    pres_labels: list[float] = []
    absent_fp = 0
    absent_total = 0

    for rec in records:
        probs = np.asarray(rec["probs"], dtype=np.float32)
        fps = float(rec["fps"])
        gt_spans: list[tuple[float, float]] = rec["gt_spans"]
        is_absent = bool(rec.get("is_absent", False) or not gt_spans)
        pres_prob = float(rec.get("presence_prob", float(probs.max()) if len(probs) else 0.0))
        pres_scores.append(pres_prob)
        pres_labels.append(0.0 if is_absent else 1.0)

        rejected = presence_threshold is not None and pres_prob < presence_threshold
        if rejected:
            preds: list[tuple[float, float, float]] = []
        elif rec.get("moment_spans") is not None and rec.get("moment_probs") is not None:
            preds = decode_moment_spans(
                np.asarray(rec["moment_spans"], dtype=np.float32),
                np.asarray(rec["moment_probs"], dtype=np.float32),
                fps=fps,
                num_frames=len(probs),
                threshold=threshold,
                min_span_frames=min_span_frames,
            )
        elif rec.get("boundary_preds") is not None:
            preds = decode_boundary_intervals(
                probs,
                np.asarray(rec["boundary_preds"], dtype=np.float32),
                fps=fps,
                threshold=threshold,
                smooth_kernel=smooth_kernel,
                min_span_frames=min_span_frames,
            )
        else:
            preds = decode_intervals(
                probs,
                fps=fps,
                threshold=threshold,
                smooth_kernel=smooth_kernel,
                min_span_frames=min_span_frames,
            )

        if is_absent:
            absent_total += 1
            if len(preds) > 0:
                absent_fp += 1
            continue

        target = np.asarray(rec["target"], dtype=np.float32)
        aps.append(_query_temporal_ap(probs, target))

        if not preds:
            pos_ious.append(0.0)
            continue

        top1 = (preds[0][0], preds[0][1])
        best_iou = 0.0
        best_gt = gt_spans[0]
        for gt in gt_spans:
            iou = temporal_iou(top1, gt)
            if iou >= best_iou:
                best_iou = iou
                best_gt = gt
        pos_ious.append(best_iou)
        boundary_maes.append(0.5 * (abs(top1[0] - best_gt[0]) + abs(top1[1] - best_gt[1])))

    n_pos = len(pos_ious)
    auroc = _binary_auroc(np.asarray(pres_scores, dtype=np.float32), np.asarray(pres_labels, dtype=np.float32))
    return {
        "n_positive": float(n_pos),
        "n_absent": float(absent_total),
        "R1@0.3": float(np.mean([x >= 0.3 for x in pos_ious])) if n_pos else 0.0,
        "R1@0.5": float(np.mean([x >= 0.5 for x in pos_ious])) if n_pos else 0.0,
        "R1@0.7": float(np.mean([x >= 0.7 for x in pos_ious])) if n_pos else 0.0,
        "mIoU": float(np.mean(pos_ious)) if n_pos else 0.0,
        "boundary_MAE_s": float(np.mean(boundary_maes)) if boundary_maes else 0.0,
        "temporal_AP": float(np.mean(aps)) if aps else 0.0,
        "presence_AUROC": auroc,
        "absent_FPR": float(absent_fp / absent_total) if absent_total else 0.0,
    }


def bootstrap_video_ci(
    records: list[dict[str, Any]],
    metric_key: str = "mIoU",
    n_bootstrap: int = 500,
    seed: int = 42,
    **eval_kwargs: Any,
) -> tuple[float, float, float]:
    """Video-level clustered bootstrap 95% CI (accounts for correlated queries per video)."""
    by_video: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        by_video[str(rec["video_id"])].append(rec)
    video_ids = sorted(by_video.keys())
    if not video_ids:
        return (0.0, 0.0, 0.0)

    rng = np.random.default_rng(seed)
    if metric_key in {"mIoU", "R1@0.3", "R1@0.5", "R1@0.7", "temporal_AP", "absent_FPR"}:
        count_key = "n_absent" if metric_key == "absent_FPR" else "n_positive"
        metrics = [evaluate_predictions(by_video[v], **eval_kwargs) for v in video_ids]
        counts = np.asarray([m[count_key] for m in metrics])
        sums = counts * np.asarray([m[metric_key] for m in metrics])
        sampled = rng.choice(len(video_ids), size=(n_bootstrap, len(video_ids)), replace=True)
        arr = (sums[sampled].sum(axis=1) / counts[sampled].sum(axis=1).clip(min=1.0)).astype(np.float32)
    else:
        scores: list[float] = []
        for _ in range(n_bootstrap):
            sampled_ids = rng.choice(video_ids, size=len(video_ids), replace=True)
            sampled_records = [r for vid in sampled_ids for r in by_video[str(vid)]]
            scores.append(evaluate_predictions(sampled_records, **eval_kwargs)[metric_key])
        arr = np.asarray(scores, dtype=np.float32)
    return (
        float(np.mean(arr)),
        float(np.percentile(arr, 2.5)),
        float(np.percentile(arr, 97.5)),
    )


def paired_video_bootstrap_test(
    records_a: list[dict[str, Any]],
    records_b: list[dict[str, Any]],
    metric_key: str = "mIoU",
    n_bootstrap: int = 5000,
    seed: int = 42,
    eval_kwargs_a: dict[str, Any] | None = None,
    eval_kwargs_b: dict[str, Any] | None = None,
) -> dict[str, float]:
    """Paired video-clustered bootstrap test comparing model A minus model B."""
    kw_a = dict(eval_kwargs_a or {})
    kw_b = dict(eval_kwargs_b or {})
    by_vid_a: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_vid_b: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records_a:
        by_vid_a[str(r["video_id"])].append(r)
    for r in records_b:
        by_vid_b[str(r["video_id"])].append(r)
    common_vids = sorted(set(by_vid_a.keys()) & set(by_vid_b.keys()))
    if not common_vids:
        return {"n_videos": 0.0, "diff_mean": 0.0, "ci_low": 0.0, "ci_high": 0.0, "p_one_sided": 1.0, "p_two_sided": 1.0}

    rng = np.random.default_rng(seed)
    ids = rng.choice(len(common_vids), size=(n_bootstrap, len(common_vids)), replace=True)
    if metric_key in {"mIoU", "R1@0.3", "R1@0.5", "R1@0.7", "temporal_AP", "absent_FPR"}:
        count_key = "n_absent" if metric_key == "absent_FPR" else "n_positive"

        def aggregate(rows: dict[str, list[dict[str, Any]]], kw: dict[str, Any]) -> tuple[float, np.ndarray]:
            per_video = [evaluate_predictions(rows[v], **kw) for v in common_vids]
            counts = np.asarray([m[count_key] for m in per_video], dtype=np.float64)
            sums = counts * np.asarray([m[metric_key] for m in per_video])
            estimate = float(sums.sum() / max(1.0, counts.sum()))
            return estimate, sums[ids].sum(axis=1) / counts[ids].sum(axis=1).clip(min=1.0)

        val_a, sampled_a = aggregate(by_vid_a, kw_a)
        val_b, sampled_b = aggregate(by_vid_b, kw_b)
        diffs = (sampled_a - sampled_b).astype(np.float32)
    else:
        val_a = evaluate_predictions([r for v in common_vids for r in by_vid_a[v]], **kw_a)[metric_key]
        val_b = evaluate_predictions([r for v in common_vids for r in by_vid_b[v]], **kw_b)[metric_key]
        diffs = np.empty(n_bootstrap, dtype=np.float32)
        for b, indices in enumerate(ids):
            recs_a = [r for i in indices for r in by_vid_a[common_vids[i]]]
            recs_b = [r for i in indices for r in by_vid_b[common_vids[i]]]
            diffs[b] = evaluate_predictions(recs_a, **kw_a)[metric_key] - evaluate_predictions(recs_b, **kw_b)[metric_key]
    obs_diff = float(val_a - val_b)

    p_le_zero = float((np.sum(diffs <= 0.0) + 1.0) / (n_bootstrap + 1.0))
    p_ge_zero = float((np.sum(diffs >= 0.0) + 1.0) / (n_bootstrap + 1.0))
    return {
        "n_videos": float(len(common_vids)),
        "score_a": float(val_a),
        "score_b": float(val_b),
        "diff_mean": float(obs_diff),
        "boot_mean": float(diffs.mean()),
        "ci_low": float(np.percentile(diffs, 2.5)),
        "ci_high": float(np.percentile(diffs, 97.5)),
        "p_one_sided": p_le_zero,
        "p_two_sided": min(1.0, 2.0 * min(p_le_zero, p_ge_zero)),
    }
