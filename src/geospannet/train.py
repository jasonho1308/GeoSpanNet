"""Training, controlled multimodal ablation runner, and slice evaluation for Full GeoSpanNet."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import datetime as dt
import json
import multiprocessing as mp
import os
import random
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

from geospannet.data.manifest import load_manifest
from geospannet.data.dataset import GeoSpanDataset, LengthBucketBatchSampler, collate_geospan_batch
from geospannet.eval.metrics import bootstrap_video_ci, evaluate_predictions
from geospannet.models.geospannet_lite import (
    GeoSpanNetConfig,
    GeoSpanNetLite,
    ModelMode,
    boundary_giou_l1_loss,
    focal_bce_loss,
    moment_detr_set_loss,
    soft_dice_loss,
)
from geospannet.models.tvg_baselines import (
    TVG_BASELINE_MODES,
    TVGBaselineConfig,
    build_tvg_baseline,
)

TRAINING_FREE_MODES: set[str] = {"B1_asr_ocr", "B2_clip", "B3_geoclip", "B4_fixed"}

ALL_ABLATION_SPECS: list[tuple[str, ModelMode, bool]] = [
    ("B1_asr_ocr", "B1_asr_ocr", False),
    ("B2_clip", "B2_clip", False),
    ("B3_geoclip", "B3_geoclip", False),
    ("B4_fixed", "B4_fixed", False),
    ("M1_semantic", "M1_semantic", False),
    ("M2_geo_concat", "M2_geo_concat", False),
    ("M3_gated", "M3_gated", False),
    ("M3_text2geo", "M3_text2geo", False),
    ("M3_shuffled", "M3_gated", True),
    ("M4_no_geo", "M4_no_geo", False),
    ("M4_multimodal", "M4_multimodal", False),
    ("M4_text2geo", "M4_text2geo", False),
    ("M5_full_audio", "M5_full_audio", False),
]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_device(requested: str = "auto") -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def current_git_commit(cwd: Path | None = None) -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(cwd) if cwd else None,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return "untracked"


def discover_split_files(
    feature_dir: Path,
    manifest_path: Path | None = None,
) -> dict[str, list[Path]]:
    """Group cached .pt video feature bundles into train/val/test splits."""
    split_by_vid: dict[str, str] = {}
    if manifest_path is not None:
        manifest = load_manifest(manifest_path)
        for row in manifest:
            split_by_vid[str(row["video_id"])] = str(row.get("split", "train"))

    grouped: dict[str, list[Path]] = {"train": [], "val": [], "test": []}
    for path in sorted(feature_dir.glob("*.pt")):
        vid = path.stem
        if split_by_vid:
            if vid not in split_by_vid:
                continue
            split = split_by_vid[vid]
        else:
            bundle = torch.load(path, map_location="cpu", weights_only=True)
            split = str(bundle.get("split", "train"))
        if split not in grouped:
            raise ValueError(f"Invalid split for {vid}: {split!r}")
        grouped[split].append(path)
    return grouped


def _forward_batch(model: torch.nn.Module, batch: dict[str, Any], device: torch.device) -> dict[str, torch.Tensor]:
    mode = str(getattr(model, "mode", ""))
    need_lang = mode in (
        "B1_asr_ocr",
        "UniVTG_MM",
        "MomentDETR_MM",
        "M4_no_geo",
        "M4_multimodal",
        "M4_text2geo",
        "M5_full_audio",
    )
    need_aud = mode == "M5_full_audio"
    return model(
        v_clip=batch["v_clip"].to(device, non_blocking=True),
        v_geo=batch["v_geo"].to(device, non_blocking=True),
        q_clip=batch["q_clip"].to(device, non_blocking=True),
        q_geo=batch["q_geo"].to(device, non_blocking=True),
        q_coords=batch["q_coords"].to(device, non_blocking=True),
        has_geo=batch["has_geo"].to(device, non_blocking=True),
        padding_mask=batch["padding_mask"].to(device, non_blocking=True),
        v_asr=batch["v_asr"].to(device, non_blocking=True) if need_lang else None,
        v_ocr=batch["v_ocr"].to(device, non_blocking=True) if need_lang else None,
        v_audio=batch["v_audio"].to(device, non_blocking=True) if need_aud else None,
        asr_lex=batch["asr_lex"].to(device, non_blocking=True) if need_lang else None,
        ocr_lex=batch["ocr_lex"].to(device, non_blocking=True) if need_lang else None,
        q_osm=batch["q_osm"].to(device, non_blocking=True),
        q_audio=batch["q_audio"].to(device, non_blocking=True) if need_aud else None,
    )


def compute_batch_loss(
    outputs: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    focal_alpha: float,
    focal_gamma: float,
    text2geo_weight: float,
    presence_weight: float = 0.35,
    intent_loss_weight: float = 0.5,
    dice_weight: float = 0.0,
    boundary_giou_weight: float = 0.0,
    boundary_l1_weight: float = 0.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    seg_loss = focal_bce_loss(
        logits=outputs["logits"],
        targets=batch["target"],
        valid_mask=batch["valid_mask"],
        alpha=focal_alpha,
        gamma=focal_gamma,
    )
    dice_loss = (
        dice_weight * soft_dice_loss(outputs["logits"], batch["target"], batch["valid_mask"])
        if dice_weight > 0.0
        else torch.zeros((), device=seg_loss.device)
    )

    # Optional anchor-free 1D-GIoU + Smooth-L1 boundary regression loss (GeoSpanNet-P3 / UniVTG)
    if "boundary_preds" in outputs and (boundary_giou_weight > 0.0 or boundary_l1_weight > 0.0):
        bnd_giou, bnd_l1 = boundary_giou_l1_loss(
            outputs["boundary_preds"],
            batch["target"],
            batch["valid_mask"],
            giou_weight=boundary_giou_weight,
            l1_weight=boundary_l1_weight,
        )
    else:
        bnd_giou = torch.zeros((), device=seg_loss.device)
        bnd_l1 = torch.zeros((), device=seg_loss.device)

    # Optional Moment-DETR optimal 1-to-1 set matching loss
    if "moment_spans" in outputs and "moment_logits" in outputs:
        detr_loss = moment_detr_set_loss(
            outputs["moment_spans"],
            outputs["moment_logits"],
            batch["target"],
            batch["valid_mask"],
        )
    else:
        detr_loss = torch.zeros((), device=seg_loss.device)

    # Class-balanced presence BCE (prevents collapse to the 80% positive prior)
    pres_raw = F.binary_cross_entropy_with_logits(
        outputs["presence_logit"], batch["is_present"], reduction="none"
    )
    pos_m = batch["is_present"] > 0.5
    neg_m = ~pos_m
    if pos_m.any() and neg_m.any():
        pres_loss = 0.5 * (pres_raw[pos_m].mean() + pres_raw[neg_m].mean())
    else:
        pres_loss = pres_raw.mean()

    has_geo = batch["has_geo"]
    has_t2g_grad = bool(outputs["pred_geo"].requires_grad)
    if intent_loss_weight > 0.0 and has_t2g_grad:
        intent_raw = F.binary_cross_entropy_with_logits(outputs["intent_logit"], has_geo, reduction="none")
        g_pos = has_geo > 0.5
        g_neg = ~g_pos
        if g_pos.any() and g_neg.any():
            intent_loss = 0.5 * (intent_raw[g_pos].mean() + intent_raw[g_neg].mean())
        else:
            intent_loss = intent_raw.mean()
    else:
        intent_loss = torch.zeros((), device=seg_loss.device)

    geo_mask = has_geo > 0.5
    if geo_mask.any() and has_t2g_grad:
        target_geo = F.normalize(batch["q_geo"][geo_mask], dim=-1)
        pred_geo = outputs["pred_geo"][geo_mask]
        align_loss = (1.0 - (pred_geo * target_geo).sum(dim=-1)).mean()
    else:
        align_loss = torch.zeros((), device=seg_loss.device)

    total = (
        seg_loss
        + dice_loss
        + bnd_giou
        + bnd_l1
        + detr_loss
        + presence_weight * pres_loss
        + text2geo_weight * (align_loss + intent_loss_weight * intent_loss)
    )
    parts = {
        "loss_total": float(total.detach().item()),
        "loss_seg": float(seg_loss.detach().item()),
        "loss_dice": float(dice_loss.detach().item()),
        "loss_bnd_giou": float(bnd_giou.detach().item()),
        "loss_bnd_l1": float(bnd_l1.detach().item()),
        "loss_detr": float(detr_loss.detach().item()),
        "loss_pres": float(pres_loss.detach().item()),
        "loss_geo_align": float(align_loss.detach().item()),
        "loss_intent": float(intent_loss.detach().item()),
    }
    return total, parts


@torch.inference_mode()
def collect_predictions(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> list[dict[str, Any]]:
    model.eval()
    records: list[dict[str, Any]] = []
    for batch in loader:
        out = _forward_batch(model, batch, device)
        probs = torch.sigmoid(out["logits"]).cpu().numpy()
        alphas = out["alpha"].cpu().numpy()
        s_sem = out["s_sem"].cpu().numpy()
        s_geo = out["s_geo"].cpu().numpy()
        pres_probs = torch.sigmoid(out["presence_logit"]).cpu().numpy()
        bpreds = out["boundary_preds"].cpu().numpy() if "boundary_preds" in out else None
        mspans = out["moment_spans"].cpu().numpy() if "moment_spans" in out else None
        mprobs = torch.sigmoid(out["moment_logits"]).cpu().numpy() if "moment_logits" in out else None
        valid = batch["valid_mask"].numpy()
        targets = batch["target"].numpy()

        for i in range(len(batch["video_ids"])):
            t = int(valid[i].sum())
            rec: dict[str, Any] = {
                "video_id": batch["video_ids"][i],
                "query_text": batch["query_texts"][i],
                "fps": float(batch["fps"][i]),
                "gt_spans": batch["gt_spans"][i],
                "is_absent": bool(batch["is_absent"][i]),
                "is_spoken": bool(batch["is_spoken"][i]),
                "has_ocr_match": bool(batch["has_ocr_match"][i]),
                "geo_spread_km": float(batch["geo_spread_km"][i]),
                "is_multicity": bool(batch["is_multicity"][i]),
                "presence_prob": float(pres_probs[i]),
                "probs": np.round(probs[i, :t], 4).tolist(),
                "alpha_mean": float(alphas[i, :t].mean()) if t > 0 else 0.0,
                "s_sem_mean": float(s_sem[i, :t].mean()) if t > 0 else 0.0,
                "s_geo_mean": float(s_geo[i, :t].mean()) if t > 0 else 0.0,
                "target": targets[i, :t].tolist(),
            }
            if bpreds is not None:
                rec["boundary_preds"] = np.round(bpreds[i, :t], 4).tolist()
            if mspans is not None and mprobs is not None:
                rec["moment_spans"] = np.round(mspans[i], 4).tolist()
                rec["moment_probs"] = np.round(mprobs[i], 4).tolist()
            records.append(rec)
    return records


def evaluate_slices(
    records: list[dict[str, Any]],
    threshold: float,
    smooth_kernel: int,
    min_span_frames: int,
    presence_threshold: float | None = None,
) -> dict[str, dict[str, float]]:
    """Evaluate diagnostic slices: spoken, unspoken, unspoken_no_ocr."""
    pos_recs = [r for r in records if not r.get("is_absent", False)]
    slices = {
        "spoken": [r for r in pos_recs if r.get("is_spoken", False)],
        "unspoken": [r for r in pos_recs if not r.get("is_spoken", False)],
        "unspoken_no_ocr": [
            r for r in pos_recs if (not r.get("is_spoken", False)) and (not r.get("has_ocr_match", False))
        ],
        "multicity": [r for r in pos_recs if r.get("is_multicity", False)],
        "withincity": [r for r in pos_recs if not r.get("is_multicity", False)],
    }
    out: dict[str, dict[str, float]] = {}
    for name, subset in slices.items():
        if subset:
            out[name] = evaluate_predictions(
                subset,
                threshold=threshold,
                smooth_kernel=smooth_kernel,
                min_span_frames=min_span_frames,
                presence_threshold=presence_threshold,
            )
        else:
            out[name] = {"n_positive": 0.0, "mIoU": 0.0, "R1@0.5": 0.0, "temporal_AP": 0.0}
    return out


def tune_thresholds(
    records: list[dict[str, Any]],
    smooth_kernel: int,
    min_span_frames: int,
    target_absent_fpr: float = 0.15,
) -> tuple[float, float, dict[str, float]]:
    """Decoupled validation threshold tuning with a calibrated absent-FPR budget:
      1. Tune frame-level span threshold purely for positive-query mIoU (pthr=None).
      2. Tune video-level presence_prob threshold separately to maximize val mIoU
         subject to val absent_FPR <= target_absent_fpr (fallback: lowest FPR).
    """
    # Step 1: frame boundary threshold (localization quality on present queries)
    best_frame_thr = 0.5
    best_miou = -1.0
    for thr in np.linspace(0.10, 0.75, 14):
        m = evaluate_predictions(
            records,
            threshold=float(thr),
            smooth_kernel=smooth_kernel,
            min_span_frames=min_span_frames,
            presence_threshold=None,
        )
        if m["mIoU"] > best_miou:
            best_miou = m["mIoU"]
            best_frame_thr = float(thr)

    # Step 2: video-level presence threshold (calibrated to target_absent_fpr)
    base_metrics = evaluate_predictions(
        records,
        threshold=best_frame_thr,
        smooth_kernel=smooth_kernel,
        min_span_frames=min_span_frames,
        presence_threshold=0.0,
    )
    if base_metrics.get("n_absent", 0.0) <= 0.0:
        return best_frame_thr, 0.0, base_metrics

    all_pres = [float(r.get("presence_prob", 0.5)) for r in records]
    abs_pres = [float(r.get("presence_prob", 0.5)) for r in records if r.get("is_absent", False)]
    cand_set = {0.0, 0.5}
    cand_set.update(float(x) for x in np.quantile(all_pres, np.linspace(0.02, 0.98, 49)))
    if abs_pres:
        cand_set.update(float(x) + 1e-4 for x in abs_pres)
    cand_pres = sorted(cand_set)

    feasible_best: tuple[float, float, dict[str, float]] | None = None
    fallback_best: tuple[float, float, float, dict[str, float]] | None = None
    for pthr in cand_pres:
        m = evaluate_predictions(
            records,
            threshold=best_frame_thr,
            smooth_kernel=smooth_kernel,
            min_span_frames=min_span_frames,
            presence_threshold=pthr,
        )
        fpr = m["absent_FPR"]
        miou = m["mIoU"]
        if fpr <= target_absent_fpr + 1e-9:
            if feasible_best is None or (miou, -fpr) > (feasible_best[1], -feasible_best[2]["absent_FPR"]):
                feasible_best = (float(pthr), miou, m)
        if fallback_best is None or (-fpr, miou) > (-fallback_best[1], fallback_best[2]):
            fallback_best = (float(pthr), fpr, miou, m)

    if feasible_best is not None:
        return best_frame_thr, feasible_best[0], feasible_best[2]
    assert fallback_best is not None
    return best_frame_thr, fallback_best[0], fallback_best[3]


def train_and_evaluate(
    feature_dir: Path,
    out_dir: Path,
    cfg_dict: dict[str, Any],
    mode: ModelMode = "M4_multimodal",
    manifest_path: Path | None = None,
    shuffle_coords: bool = False,
    device_str: str = "auto",
    epochs_override: int | None = None,
    seed_override: int | None = None,
    run_name: str | None = None,
    text2geo_ckpt: Path | None = None,
) -> dict[str, Any]:
    seed = int(seed_override if seed_override is not None else cfg_dict.get("seed", 42))
    set_seed(seed)
    device = select_device(device_str)

    data_cfg = cfg_dict.get("data", {})
    model_cfg_raw = cfg_dict.get("model", {})
    train_cfg = cfg_dict.get("training", {})
    eval_cfg = cfg_dict.get("evaluation", {})

    epochs = int(epochs_override if epochs_override is not None else train_cfg.get("epochs", 25))
    batch_size = int(train_cfg.get("batch_size", 16))
    max_frames = int(data_cfg.get("max_frames", 900))
    absent_ratio = float(data_cfg.get("absent_query_ratio", 0.2))
    temporal_crop_prob = float(data_cfg.get("temporal_crop_prob", 0.0))
    min_crop_ratio = float(data_cfg.get("min_crop_ratio", 0.55))
    hard_absent_ratio = float(data_cfg.get("hard_absent_ratio", 0.0))
    hard_absent_topk = int(data_cfg.get("hard_absent_topk", 10))
    smooth_kernel = int(eval_cfg.get("smooth_kernel", 3))
    min_span_frames = int(eval_cfg.get("min_span_frames", 2))
    bootstrap_samples = int(eval_cfg.get("bootstrap_samples", 500))
    target_absent_fpr = float(eval_cfg.get("target_absent_fpr", 0.15))

    splits = discover_split_files(feature_dir=feature_dir, manifest_path=manifest_path)
    if not splits["train"]:
        raise RuntimeError(f"No training .pt feature bundles found in {feature_dir}")
    if not splits["val"] or not splits["test"]:
        raise ValueError("Separate train, val and test feature bundles are required; refusing split reuse")
    val_files, test_files = splits["val"], splits["test"]

    train_ds = GeoSpanDataset(
        splits["train"],
        max_frames=max_frames,
        absent_ratio=absent_ratio,
        shuffle_coords=shuffle_coords,
        seed=seed,
        temporal_crop_prob=temporal_crop_prob,
        min_crop_ratio=min_crop_ratio,
        hard_absent_ratio=hard_absent_ratio,
        hard_absent_topk=hard_absent_topk,
    )
    val_ds = GeoSpanDataset(
        val_files, max_frames=max_frames, absent_ratio=absent_ratio, shuffle_coords=shuffle_coords, seed=seed + 1
    )
    test_ds = GeoSpanDataset(
        test_files, max_frames=max_frames, absent_ratio=absent_ratio, shuffle_coords=shuffle_coords, seed=seed + 2
    )

    if not all(len(ds) for ds in (train_ds, val_ds, test_ds)):
        raise ValueError("Each split needs at least one annotated query")
    train_loader = DataLoader(
        train_ds,
        batch_sampler=LengthBucketBatchSampler(train_ds.lengths, batch_size=batch_size, shuffle=True, seed=seed),
        collate_fn=collate_geospan_batch,
    )
    val_loader = DataLoader(
        val_ds,
        batch_sampler=LengthBucketBatchSampler(val_ds.lengths, batch_size=batch_size, shuffle=False, seed=seed + 1),
        collate_fn=collate_geospan_batch,
    )
    test_loader = DataLoader(
        test_ds,
        batch_sampler=LengthBucketBatchSampler(test_ds.lengths, batch_size=batch_size, shuffle=False, seed=seed + 2),
        collate_fn=collate_geospan_batch,
    )

    sample_clip_dim = int(train_ds[0]["v_clip"].shape[-1])
    sample_geo_dim = int(train_ds[0]["v_geo"].shape[-1])
    sample_aud_dim = int(train_ds[0]["v_audio"].shape[-1])

    resolved_t2g_ckpt = text2geo_ckpt
    if resolved_t2g_ckpt is None and model_cfg_raw.get("text2geo_ckpt"):
        resolved_t2g_ckpt = Path(str(model_cfg_raw["text2geo_ckpt"]))
    t2g_payload: dict[str, Any] | None = None
    t2g_hidden_dim = int(model_cfg_raw.get("text2geo_hidden_dim", 0))
    t2g_blocks = int(model_cfg_raw.get("text2geo_blocks", 2))
    if resolved_t2g_ckpt is not None and resolved_t2g_ckpt.is_file():
        t2g_payload = torch.load(resolved_t2g_ckpt, map_location="cpu", weights_only=True)
        t2g_hidden_dim = int(t2g_payload.get("hidden_dim", t2g_hidden_dim or 256))
        t2g_blocks = int(t2g_payload.get("num_blocks", t2g_blocks))

    use_boundary_head = bool(model_cfg_raw.get("use_boundary_head", False))
    if mode in TVG_BASELINE_MODES:
        tvg_cfg = TVGBaselineConfig(
            mode=mode,  # type: ignore[arg-type]
            clip_dim=sample_clip_dim,
            d_model=int(model_cfg_raw.get("d_model", 128)),
            n_heads=int(model_cfg_raw.get("n_heads", 4)),
            n_layers=int(model_cfg_raw.get("n_layers", 3)),
            dec_layers=int(model_cfg_raw.get("dec_layers", 2)),
            ffn_dim=int(model_cfg_raw.get("ffn_dim", 256)),
            dropout=float(model_cfg_raw.get("dropout", 0.25)),
            modality_dropout=float(model_cfg_raw.get("modality_dropout", 0.25)),
            max_frames=max(max_frames, 1200),
            num_moment_queries=int(model_cfg_raw.get("num_moment_queries", 10)),
        )
        model: torch.nn.Module = build_tvg_baseline(tvg_cfg).to(device)
        t2g_payload = None
    else:
        model_cfg = GeoSpanNetConfig(
            mode=mode,
            clip_dim=sample_clip_dim,
            geo_dim=sample_geo_dim,
            audio_dim=sample_aud_dim,
            proj_dim=int(model_cfg_raw.get("proj_dim", 32)),
            d_model=int(model_cfg_raw.get("d_model", 96)),
            n_heads=int(model_cfg_raw.get("n_heads", 4)),
            n_layers=int(model_cfg_raw.get("n_layers", 2)),
            ffn_dim=int(model_cfg_raw.get("ffn_dim", 192)),
            dropout=float(model_cfg_raw.get("dropout", 0.25)),
            modality_dropout=float(model_cfg_raw.get("modality_dropout", 0.20)),
            max_frames=max(max_frames, 1200),
            text2geo_hidden_dim=t2g_hidden_dim,
            text2geo_blocks=t2g_blocks,
            use_boundary_head=use_boundary_head,
        )
        model = GeoSpanNetLite(model_cfg).to(device)
        if t2g_payload is not None:
            state = t2g_payload.get("state_dict", t2g_payload)
            model.text_to_geo.load_state_dict(state, strict=True)
    n_params = model.count_trainable_params()

    # Compute labeled geo fraction on train_ds to guard pretrained intent_head on unlabeled corpora
    n_train_pos = 0
    n_train_geo = 0
    for s_rec in train_ds.samples:
        if not s_rec["is_absent"]:
            n_train_pos += 1
            q_item = train_ds.videos[s_rec["query_video_id"]]["queries"][s_rec["query_idx"]]
            if q_item.get("has_geo", False):
                n_train_geo += 1
    train_geo_ratio = n_train_geo / max(1, n_train_pos)

    label = run_name or (f"{mode}_shuffled" if shuffle_coords else mode)
    run_dir = out_dir / f"{label}_seed{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)

    history: list[dict[str, float]] = []
    best_val_score = -1e9
    best_ckpt_path = run_dir / "best_model.pt"

    if mode in TRAINING_FREE_MODES:
        torch.save(model.state_dict(), best_ckpt_path)
    else:
        base_lr = float(train_cfg.get("lr", 1e-3))
        wd = float(train_cfg.get("weight_decay", 2e-2))
        t2g_lr_scale = float(train_cfg.get("text2geo_lr_scale", 0.1 if t2g_payload is not None else 1.0))
        if t2g_payload is not None and t2g_lr_scale <= 0.0:
            for p in model.text_to_geo.parameters():
                p.requires_grad = False
            param_groups = [{"params": [p for p in model.parameters() if p.requires_grad], "lr": base_lr}]
        elif t2g_payload is not None and t2g_lr_scale != 1.0:
            t2g_ids = {id(p) for p in model.text_to_geo.parameters()}
            param_groups = [
                {"params": [p for p in model.parameters() if id(p) not in t2g_ids], "lr": base_lr},
                {"params": list(model.text_to_geo.parameters()), "lr": base_lr * t2g_lr_scale},
            ]
        else:
            param_groups = [{"params": list(model.parameters()), "lr": base_lr}]

        optimizer = torch.optim.AdamW(param_groups, lr=base_lr, weight_decay=wd)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
        focal_alpha = float(train_cfg.get("focal_alpha", 0.75))
        focal_gamma = float(train_cfg.get("focal_gamma", 2.0))
        text2geo_weight = float(train_cfg.get("text2geo_loss_weight", 0.25))
        presence_weight = float(train_cfg.get("presence_loss_weight", 0.35))
        # Guard: if using a pretrained text2geo_ckpt on a mostly-unlabeled corpus (<15% has_geo),
        # disable intent_loss so missing geocodes don't crush intent_logit to 0.
        default_intent_w = 0.0 if (t2g_payload is not None and train_geo_ratio < 0.15) else 0.5
        intent_loss_weight = float(train_cfg.get("intent_loss_weight", default_intent_w))
        dice_weight = float(train_cfg.get("dice_loss_weight", 0.0))
        has_bnd = use_boundary_head or mode in ("UniVTG_CLIP", "UniVTG_MM")
        boundary_giou_weight = float(train_cfg.get("boundary_giou_weight", 1.0 if has_bnd else 0.0))
        boundary_l1_weight = float(train_cfg.get("boundary_l1_weight", 2.0 if has_bnd else 0.0))
        grad_clip = float(train_cfg.get("grad_clip", 1.0))

        for epoch in range(1, epochs + 1):
            model.train()
            epoch_losses: list[float] = []
            for batch in train_loader:
                optimizer.zero_grad(set_to_none=True)
                out = _forward_batch(model, batch, device)
                batch_dev = {
                    "target": batch["target"].to(device),
                    "valid_mask": batch["valid_mask"].to(device),
                    "has_geo": batch["has_geo"].to(device),
                    "is_present": batch["is_present"].to(device),
                    "q_geo": batch["q_geo"].to(device),
                }
                loss, _ = compute_batch_loss(
                    out,
                    batch_dev,
                    focal_alpha=focal_alpha,
                    focal_gamma=focal_gamma,
                    text2geo_weight=text2geo_weight,
                    presence_weight=presence_weight,
                    intent_loss_weight=intent_loss_weight,
                    dice_weight=dice_weight,
                    boundary_giou_weight=boundary_giou_weight,
                    boundary_l1_weight=boundary_l1_weight,
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
                epoch_losses.append(float(loss.detach().item()))
            scheduler.step()

            val_recs = collect_predictions(model, val_loader, device)
            # Fast per-epoch localization check (full 2D threshold tuning runs once on best checkpoint)
            val_metrics = max(
                (
                    evaluate_predictions(
                        val_recs,
                        threshold=float(thr),
                        smooth_kernel=smooth_kernel,
                        min_span_frames=min_span_frames,
                    )
                    for thr in (0.15, 0.25, 0.35, 0.45, 0.55, 0.65)
                ),
                key=lambda m: m["mIoU"],
            )
            mean_loss = float(np.mean(epoch_losses)) if epoch_losses else 0.0
            history.append(
                {
                    "epoch": float(epoch),
                    "train_loss": mean_loss,
                    "val_mIoU": val_metrics["mIoU"],
                    "val_R1@0.5": val_metrics["R1@0.5"],
                    "val_temporal_AP": val_metrics["temporal_AP"],
                    "val_presence_AUROC": val_metrics["presence_AUROC"],
                    "val_absent_FPR": val_metrics["absent_FPR"],
                }
            )
            val_score = 0.45 * val_metrics["mIoU"] + 0.45 * val_metrics["temporal_AP"] + 0.10 * val_metrics["presence_AUROC"]
            if val_score >= best_val_score:
                best_val_score = val_score
                torch.save(model.state_dict(), best_ckpt_path)

    model.load_state_dict(torch.load(best_ckpt_path, map_location=device, weights_only=True))
    val_recs = collect_predictions(model, val_loader, device)
    best_thr, best_pres_thr, val_best = tune_thresholds(
        val_recs,
        smooth_kernel=smooth_kernel,
        min_span_frames=min_span_frames,
        target_absent_fpr=target_absent_fpr,
    )

    test_recs = collect_predictions(model, test_loader, device)
    test_metrics = evaluate_predictions(
        test_recs,
        threshold=best_thr,
        smooth_kernel=smooth_kernel,
        min_span_frames=min_span_frames,
        presence_threshold=best_pres_thr,
    )
    test_loc_metrics = evaluate_predictions(
        test_recs,
        threshold=best_thr,
        smooth_kernel=smooth_kernel,
        min_span_frames=min_span_frames,
        presence_threshold=0.0,
    )
    test_slices = evaluate_slices(
        test_recs,
        threshold=best_thr,
        smooth_kernel=smooth_kernel,
        min_span_frames=min_span_frames,
        presence_threshold=best_pres_thr,
    )
    ci_mean, ci_low, ci_high = bootstrap_video_ci(
        test_recs,
        metric_key="mIoU",
        n_bootstrap=bootstrap_samples,
        seed=seed,
        threshold=best_thr,
        smooth_kernel=smooth_kernel,
        min_span_frames=min_span_frames,
        presence_threshold=best_pres_thr,
    )

    summary: dict[str, Any] = {
        "run_name": label,
        "mode": mode,
        "shuffle_coords": shuffle_coords,
        "seed": seed,
        "device": str(device),
        "trainable_params": n_params,
        "git_commit": current_git_commit(),
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "n_videos": {k: len(v) for k, v in splits.items()},
        "n_samples": {"train": len(train_ds), "val": len(val_ds), "test": len(test_ds)},
        "tuned_threshold": round(best_thr, 3),
        "tuned_presence_threshold": round(best_pres_thr, 3),
        "val_metrics": val_best,
        "test_metrics": test_metrics,
        "test_loc_metrics": test_loc_metrics,
        "test_slices": test_slices,
        "test_mIoU_bootstrap_95ci": {
            "mean": round(ci_mean, 4),
            "low": round(ci_low, 4),
            "high": round(ci_high, 4),
        },
        "history": history,
    }

    (run_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (run_dir / "test_predictions.json").write_text(
        json.dumps(test_recs, indent=2), encoding="utf-8"
    )
    return summary


def format_ablation_markdown(summaries: list[dict[str, Any]]) -> str:
    lines = [
        "| Run | Params | Thr/PThr | R1@0.3 | R1@0.5 | R1@0.7 | mIoU (95% CI) | loc_mIoU | tAP | Pres AUC | Absent FPR | Spoken | Unsp+NoOCR | MultiCity | WithinCity |",
        "|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in summaries:
        tm = s["test_metrics"]
        loc_miou = s.get("test_loc_metrics", tm).get("mIoU", tm["mIoU"])
        ci = s["test_mIoU_bootstrap_95ci"]
        sl = s.get("test_slices", {})
        sp_miou = sl.get("spoken", {}).get("mIoU", 0.0)
        un_miou = sl.get("unspoken_no_ocr", {}).get("mIoU", 0.0)
        mc_miou = sl.get("multicity", {}).get("mIoU", 0.0)
        wc_miou = sl.get("withincity", {}).get("mIoU", 0.0)
        pthr = float(s.get("tuned_presence_threshold", 0.0))
        lines.append(
            f"| {s['run_name']} | {s['trainable_params']:,} | {s['tuned_threshold']:.2f}/{pthr:.2f} | "
            f"{tm['R1@0.3']:.3f} | {tm['R1@0.5']:.3f} | {tm['R1@0.7']:.3f} | "
            f"{tm['mIoU']:.3f} [{ci['low']:.3f}, {ci['high']:.3f}] | {loc_miou:.3f} | "
            f"{tm['temporal_AP']:.3f} | {tm.get('presence_AUROC', 0.5):.3f} | {tm['absent_FPR']:.3f} | "
            f"{sp_miou:.3f} | {un_miou:.3f} | {mc_miou:.3f} | {wc_miou:.3f} |"
        )
    return "\n".join(lines)


def _run_ablation_worker(task: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    """Top-level picklable worker for parallel multi-process ablation execution."""
    threads = int(task.get("torch_threads", 0))
    if threads > 0:
        torch.set_num_threads(threads)
    summary = train_and_evaluate(
        feature_dir=Path(task["feature_dir"]),
        out_dir=Path(task["out_dir"]),
        cfg_dict=task["cfg_dict"],
        mode=task["mode"],
        manifest_path=Path(task["manifest_path"]) if task["manifest_path"] else None,
        shuffle_coords=bool(task["shuffle_coords"]),
        device_str=str(task["device_str"]),
        epochs_override=task["epochs_override"],
        seed_override=task["seed_override"],
        run_name=str(task["run_name"]),
        text2geo_ckpt=Path(task["text2geo_ckpt"]) if task.get("text2geo_ckpt") else None,
    )
    return int(task["order_idx"]), summary


def main() -> None:
    from geospannet.paths import add_path_args, resolve_paths

    parser = argparse.ArgumentParser(description="Train and evaluate Full GeoSpanNet.")
    add_path_args(parser)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--feature-dir", type=Path, default=None)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--mode", default="M4_multimodal")
    parser.add_argument("--shuffle-coords", action="store_true")
    parser.add_argument("--all-modes", action="store_true", help="Run full B1..M5 ablation table.")
    parser.add_argument("--workers", type=int, default=1, help="Parallel processes for --all-modes (best with --device cpu).")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--run-name", default=None, help="Optional custom run directory label.")
    parser.add_argument("--text2geo-ckpt", type=Path, default=None, help="Optional pretrained NeuralTextToGeoEncoder checkpoint.")
    args = parser.parse_args()

    resolved = resolve_paths(
        profile=args.profile,
        paths_config=args.paths_config,
        overrides={
            "config": args.config,
            "feature_dir": args.feature_dir,
            "manifest": args.manifest,
            "run_dir": args.out_dir,
        },
    )
    args.config = resolved.config
    args.feature_dir = resolved.feature_dir
    args.out_dir = resolved.run_dir
    if args.manifest is None and resolved.manifest.is_file():
        args.manifest = resolved.manifest

    cfg_dict = yaml.safe_load(args.config.read_text(encoding="utf-8"))

    if args.all_modes:
        n_total = len(ALL_ABLATION_SPECS)
        n_workers = max(1, min(int(args.workers), n_total))
        if n_workers > 1:
            cpu_cnt = os.cpu_count() or 4
            threads_per_worker = max(1, cpu_cnt // n_workers)
            print(
                f"Running {n_total} ablation modes across {n_workers} parallel workers "
                f"(device={args.device}, torch_threads={threads_per_worker}/worker)...",
                flush=True,
            )
            tasks = [
                {
                    "order_idx": idx,
                    "feature_dir": str(args.feature_dir),
                    "out_dir": str(args.out_dir),
                    "cfg_dict": cfg_dict,
                    "mode": mode,
                    "manifest_path": str(args.manifest) if args.manifest else None,
                    "shuffle_coords": shuf,
                    "device_str": args.device,
                    "epochs_override": args.epochs,
                    "seed_override": args.seed,
                    "run_name": name,
                    "torch_threads": threads_per_worker,
                    "text2geo_ckpt": str(args.text2geo_ckpt) if args.text2geo_ckpt else None,
                }
                for idx, (name, mode, shuf) in enumerate(ALL_ABLATION_SPECS)
            ]
            ordered: dict[int, dict[str, Any]] = {}
            ctx = mp.get_context("spawn")
            with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
                futs = [ex.submit(_run_ablation_worker, t) for t in tasks]
                done_cnt = 0
                for fut in as_completed(futs):
                    order_idx, summary = fut.result()
                    ordered[order_idx] = summary
                    done_cnt += 1
                    tm = summary["test_metrics"]
                    print(
                        f"[{done_cnt}/{n_total}] {summary['run_name']:14s} "
                        f"thr={summary['tuned_threshold']:.2f}/{summary['tuned_presence_threshold']:.2f} "
                        f"R1@0.5={tm['R1@0.5']:.3f} mIoU={tm['mIoU']:.3f} tAP={tm['temporal_AP']:.3f} "
                        f"AUC={tm['presence_AUROC']:.3f} FPR={tm['absent_FPR']:.3f}",
                        flush=True,
                    )
            summaries = [ordered[i] for i in range(n_total)]
        else:
            summaries = []
            for idx, (name, mode, shuf) in enumerate(ALL_ABLATION_SPECS, start=1):
                summary = train_and_evaluate(
                    feature_dir=args.feature_dir,
                    out_dir=args.out_dir,
                    cfg_dict=cfg_dict,
                    mode=mode,
                    manifest_path=args.manifest,
                    shuffle_coords=shuf,
                    device_str=args.device,
                    epochs_override=args.epochs,
                    seed_override=args.seed,
                    run_name=name,
                    text2geo_ckpt=args.text2geo_ckpt,
                )
                summaries.append(summary)
                tm = summary["test_metrics"]
                print(
                    f"[{idx}/{n_total}] {name:14s} "
                    f"thr={summary['tuned_threshold']:.2f}/{summary['tuned_presence_threshold']:.2f} "
                    f"R1@0.5={tm['R1@0.5']:.3f} mIoU={tm['mIoU']:.3f} tAP={tm['temporal_AP']:.3f} "
                    f"AUC={tm['presence_AUROC']:.3f} FPR={tm['absent_FPR']:.3f}",
                    flush=True,
                )
        table = format_ablation_markdown(summaries)
        args.out_dir.mkdir(parents=True, exist_ok=True)
        (args.out_dir / "ablation_summary.md").write_text(table + "\n", encoding="utf-8")
        (args.out_dir / "ablation_summary.json").write_text(
            json.dumps(summaries, indent=2), encoding="utf-8"
        )
        print(table)
    else:
        summary = train_and_evaluate(
            feature_dir=args.feature_dir,
            out_dir=args.out_dir,
            cfg_dict=cfg_dict,
            mode=args.mode,
            manifest_path=args.manifest,
            shuffle_coords=args.shuffle_coords,
            device_str=args.device,
            epochs_override=args.epochs,
            seed_override=args.seed,
            run_name=args.run_name,
            text2geo_ckpt=args.text2geo_ckpt,
        )
        print(format_ablation_markdown([summary]))


if __name__ == "__main__":
    main()