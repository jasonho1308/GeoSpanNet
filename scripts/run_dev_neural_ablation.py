#!/usr/bin/env python3
"""Run 3-seed neural GeoSpanNet ablation strictly on Clean97 dev splits (train=34, val=12).

Zero test bundles are loaded or touched. Compares:
  - M4_no_geo
  - M4_multimodal (cleaned LLM+Nominatim coordinates + OSM)
  - M4_multimodal_shifted (shuffled/misaligned geo negative control)
  - M4_text2geo_pre (pretrained GeoNames Text2Geo)
using identical seeds (42, 43, 44) and configs/default.yaml.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader
import yaml

from geospannet.data.dataset import GeoSpanDataset, LengthBucketBatchSampler, collate_geospan_batch
from geospannet.eval.metrics import evaluate_predictions
from geospannet.models.geospannet_lite import GeoSpanNetConfig, GeoSpanNetLite
from geospannet.train import (
    _forward_batch,
    collect_predictions,
    compute_batch_loss,
    evaluate_slices,
    set_seed,
    tune_thresholds,
)
from train_proposal_ranker import coverage


def train_one(
    train_paths: list[Path],
    val_paths: list[Path],
    cfg: dict[str, Any],
    mode: str,
    seed: int,
    device: torch.device,
    shuffle_coords: bool = False,
    text2geo_ckpt: Path | None = None,
) -> dict[str, Any]:
    set_seed(seed)
    dc, mc, tc, ev = cfg["data"], cfg["model"], cfg["training"], cfg["evaluation"]
    max_frames = int(dc.get("max_frames", 900))
    absent_ratio = float(dc.get("absent_query_ratio", 0.2))

    train_ds = GeoSpanDataset(
        train_paths,
        max_frames=max_frames,
        absent_ratio=absent_ratio,
        shuffle_coords=shuffle_coords,
        seed=seed,
    )
    val_ds = GeoSpanDataset(
        val_paths,
        max_frames=max_frames,
        absent_ratio=absent_ratio,
        shuffle_coords=shuffle_coords,
        seed=seed + 1,
    )

    ex = train_ds[0]
    t2g_payload = None
    t2g_hidden = int(mc.get("text2geo_hidden_dim", 0))
    t2g_blocks = int(mc.get("text2geo_blocks", 2))
    if text2geo_ckpt is not None and text2geo_ckpt.is_file():
        t2g_payload = torch.load(text2geo_ckpt, map_location="cpu", weights_only=True)
        t2g_hidden = int(t2g_payload.get("hidden_dim", t2g_hidden or 256))
        t2g_blocks = int(t2g_payload.get("num_blocks", t2g_blocks))

    model = GeoSpanNetLite(
        GeoSpanNetConfig(
            mode=mode,  # type: ignore[arg-type]
            clip_dim=ex["v_clip"].shape[-1],
            geo_dim=ex["v_geo"].shape[-1],
            audio_dim=ex["v_audio"].shape[-1],
            proj_dim=int(mc.get("proj_dim", 32)),
            d_model=int(mc.get("d_model", 96)),
            n_heads=int(mc.get("n_heads", 4)),
            n_layers=int(mc.get("n_layers", 2)),
            ffn_dim=int(mc.get("ffn_dim", 192)),
            dropout=float(mc.get("dropout", 0.25)),
            modality_dropout=float(mc.get("modality_dropout", 0.45)),
            max_frames=max(max_frames, 1200),
            text2geo_hidden_dim=t2g_hidden,
            text2geo_blocks=t2g_blocks,
        )
    ).to(device)
    if t2g_payload is not None:
        model.text_to_geo.load_state_dict(t2g_payload.get("state_dict", t2g_payload), strict=True)

    batch_size = int(tc.get("batch_size", 16))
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

    lr = float(tc.get("lr", 1e-3))
    wd = float(tc.get("weight_decay", 2e-2))
    if t2g_payload is not None:
        t2g_ids = {id(p) for p in model.text_to_geo.parameters()}
        param_groups = [
            {"params": [p for p in model.parameters() if id(p) not in t2g_ids], "lr": lr},
            {"params": list(model.text_to_geo.parameters()), "lr": lr * 0.1},
        ]
    else:
        param_groups = [{"params": list(model.parameters()), "lr": lr}]

    epochs = int(tc.get("epochs", 25))
    optimizer = torch.optim.AdamW(param_groups, weight_decay=wd)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    smooth_k = int(ev.get("smooth_kernel", 3))
    min_f = int(ev.get("min_span_frames", 2))
    target_fpr = float(ev.get("target_absent_fpr", 0.15))

    best_score = -1e9
    best_state = None
    for _ in range(epochs):
        model.train()
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            out = _forward_batch(model, batch, device)
            bdev = {
                "target": batch["target"].to(device),
                "valid_mask": batch["valid_mask"].to(device),
                "has_geo": batch["has_geo"].to(device),
                "is_present": batch["is_present"].to(device),
                "q_geo": batch["q_geo"].to(device),
            }
            loss, _ = compute_batch_loss(
                out,
                bdev,
                focal_alpha=float(tc.get("focal_alpha", 0.75)),
                focal_gamma=float(tc.get("focal_gamma", 2.0)),
                text2geo_weight=float(tc.get("text2geo_loss_weight", 0.25)),
                presence_weight=float(tc.get("presence_loss_weight", 0.35)),
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(tc.get("grad_clip", 1.0)))
            optimizer.step()
        scheduler.step()

        val_recs = collect_predictions(model, val_loader, device)
        vm = max(
            (evaluate_predictions(val_recs, threshold=float(t), smooth_kernel=smooth_k, min_span_frames=min_f)
             for t in (0.15, 0.25, 0.35, 0.45, 0.55)),
            key=lambda m: m["mIoU"],
        )
        sc = 0.45 * vm["mIoU"] + 0.45 * vm["temporal_AP"] + 0.10 * vm["presence_AUROC"]
        if sc >= best_score:
            best_score = sc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict(best_state)
    val_recs = collect_predictions(model, val_loader, device)
    thr, pthr, val_cal = tune_thresholds(val_recs, smooth_kernel=smooth_k, min_span_frames=min_f, target_absent_fpr=target_fpr)
    val_ungated = evaluate_predictions(val_recs, threshold=thr, smooth_kernel=smooth_k, min_span_frames=min_f, presence_threshold=0.0)
    val_slices = evaluate_slices(val_recs, threshold=thr, smooth_kernel=smooth_k, min_span_frames=min_f, presence_threshold=pthr)

    return {
        "mode": mode,
        "shuffle_coords": shuffle_coords,
        "seed": seed,
        "params": model.count_trainable_params(),
        "thr": round(thr, 3),
        "pthr": round(pthr, 3),
        "val_cal": val_cal,
        "val_ungated": val_ungated,
        "val_slices": val_slices,
        "state_dict": best_state,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, default=Path("data/geo_clean_manifest_llm_v1.json"))
    p.add_argument("--features", type=Path, default=Path("data/features_clean97_llm_v1"))
    p.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    p.add_argument("--geo-checkpoint", type=Path, default=Path("runs/pretrained/text2geo_geonames.pt"))
    p.add_argument("--out-dir", type=Path, default=Path("runs/sota_track/dev_neural_llm_v1"))
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    p.add_argument("--device", type=str, default="auto")
    args = p.parse_args()

    t0 = time.monotonic()
    torch.set_num_threads(4)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print(f"Using device: {device}", flush=True)
    cfg = yaml.safe_load(args.config.read_text())
    groups, paths = coverage(json.loads(args.manifest.read_text()), args.features)

    specs = [
        ("M1_semantic", "M1_semantic", False, None),
        ("M3_gated_cleaned", "M3_gated", False, None),
        ("M3_text2geo_pre", "M3_text2geo", False, args.geo_checkpoint),
        ("M4_no_geo", "M4_no_geo", False, None),
        ("M4_multimodal_cleaned", "M4_multimodal", False, None),
        ("M4_multimodal_shuffled", "M4_multimodal", True, None),
        ("M4_text2geo_pre", "M4_text2geo", False, args.geo_checkpoint),
    ]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    all_runs: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for label, mode, shuf, ckpt in specs:
        for seed in args.seeds:
            r0 = time.monotonic()
            res = train_one(paths["train"], paths["val"], cfg, mode, seed, device, shuffle_coords=shuf, text2geo_ckpt=ckpt)
            torch.save(res["state_dict"], args.out_dir / f"{label}_seed{seed}.pt")
            rec = {k: v for k, v in res.items() if k != "state_dict"}
            all_runs[label].append(rec)
            print(
                f"  {label:24s} seed={seed} ({time.monotonic()-r0:.1f}s) | "
                f"val_mIoU={rec['val_cal']['mIoU']:.4f} loc={rec['val_ungated']['mIoU']:.4f} "
                f"R1@0.5={rec['val_cal']['R1@0.5']:.4f} PresAUC={rec['val_cal']['presence_AUROC']:.4f} "
                f"AbsFPR={rec['val_cal']['absent_FPR']:.4f}",
                flush=True,
            )

    agg = {}
    for label, runs in all_runs.items():
        def ms(vals):
            return {"mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals)), 4)}
        agg[label] = {
            "params": runs[0]["params"],
            "val_mIoU": ms([r["val_cal"]["mIoU"] for r in runs]),
            "val_loc_mIoU": ms([r["val_ungated"]["mIoU"] for r in runs]),
            "val_R1@0.5": ms([r["val_cal"]["R1@0.5"] for r in runs]),
            "val_tAP": ms([r["val_cal"]["temporal_AP"] for r in runs]),
            "val_PresAUC": ms([r["val_cal"]["presence_AUROC"] for r in runs]),
            "val_AbsentFPR": ms([r["val_cal"]["absent_FPR"] for r in runs]),
            "val_UnspNoOCR": ms([r["val_slices"].get("unspoken_no_ocr", {}).get("mIoU", 0.0) for r in runs]),
            "per_seed": runs,
        }

    summary = {
        "scope": "dev_only_3seed_neural_ablation_cleaned_cache_no_test",
        "elapsed_s": round(time.monotonic() - t0, 2),
        "n_train_videos": len(paths["train"]),
        "n_val_videos": len(paths["val"]),
        "models": agg,
    }
    out_json = args.out_dir / "summary.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nSaved {out_json} in {summary['elapsed_s']}s")
    for label, s in agg.items():
        print(
            f"{label:24s} | mIoU={s['val_mIoU']['mean']:.4f}±{s['val_mIoU']['std']:.4f} | "
            f"loc={s['val_loc_mIoU']['mean']:.4f} | R1@0.5={s['val_R1@0.5']['mean']:.4f} | "
            f"PresAUC={s['val_PresAUC']['mean']:.4f} | AbsFPR={s['val_AbsentFPR']['mean']:.4f}"
        )


if __name__ == "__main__":
    main()
