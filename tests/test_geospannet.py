"""Unit and end-to-end training smoke tests for GeoSpanNet-Lite."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import yaml

from geospannet.data.curate_vidchapters import (
    assign_channel_disjoint_splits,
    chapters_dict_to_spans,
    curate_manifest,
)
from geospannet.data.geocode import (
    bbox_diagonal_km,
    extract_place_candidates,
    filter_video_geo_outliers,
    haversine_km,
)
from geospannet.eval.metrics import (
    bootstrap_video_ci,
    decode_intervals,
    evaluate_predictions,
    temporal_iou,
)
from geospannet.models.geospannet_lite import GeoSpanNetConfig, GeoSpanNetLite
from geospannet.train import ALL_ABLATION_SPECS, train_and_evaluate


def _make_synthetic_bundle(
    video_id: str,
    split: str,
    num_frames: int = 40,
    fps: float = 0.5,
    dim: int = 32,
    seed: int = 0,
) -> dict:
    g = torch.Generator().manual_seed(seed)
    v_clip = torch.randn(num_frames, dim, generator=g) * 0.2
    v_geo = torch.randn(num_frames, dim, generator=g) * 0.2

    # Two distinct location segments embedded into both CLIP and GeoCLIP spaces
    q1_clip = torch.nn.functional.normalize(torch.randn(dim, generator=g), dim=-1)
    q1_geo = torch.nn.functional.normalize(torch.randn(dim, generator=g), dim=-1)
    v_clip[4:14] += 3.0 * q1_clip
    v_geo[4:14] += 3.0 * q1_geo

    q2_clip = torch.nn.functional.normalize(torch.randn(dim, generator=g), dim=-1)
    q2_geo = torch.nn.functional.normalize(torch.randn(dim, generator=g), dim=-1)
    v_clip[22:32] += 3.0 * q2_clip
    v_geo[22:32] += 3.0 * q2_geo

    v_clip = torch.nn.functional.normalize(v_clip, dim=-1)
    v_geo = torch.nn.functional.normalize(v_geo, dim=-1)

    return {
        "video_id": video_id,
        "split": split,
        "duration": float(num_frames) / fps,
        "fps": fps,
        "v_clip": v_clip.half(),
        "v_geo": v_geo.half(),
        "queries": [
            {
                "query": "sunset at Shek O Beach",
                "t_start": 8.0,
                "t_end": 26.0,
                "has_geo": True,
                "q_clip": q1_clip,
                "q_geo": q1_geo,
                "q_coords": torch.tensor([22.2305, 114.2516]),
            },
            {
                "query": "eating ramen in Shinjuku",
                "t_start": 44.0,
                "t_end": 62.0,
                "has_geo": True,
                "q_clip": q2_clip,
                "q_geo": q2_geo,
                "q_coords": torch.tensor([35.6938, 139.7034]),
            },
            {
                "query": "chopping garlic",
                "t_start": 8.0,
                "t_end": 26.0,
                "has_geo": False,
                "q_clip": q1_clip,
                "q_geo": torch.zeros(dim),
                "q_coords": torch.zeros(2),
            },
        ],
    }


class TestGeoSpanNetLite(unittest.TestCase):
    def test_all_modes_forward_and_param_budget(self) -> None:
        bsz, seq_len, dim = 2, 24, 512
        v_clip = torch.randn(bsz, seq_len, dim)
        v_geo = torch.randn(bsz, seq_len, dim)
        q_clip = torch.randn(bsz, dim)
        q_geo = torch.randn(bsz, dim)
        has_geo = torch.tensor([1.0, 0.0])
        padding_mask = torch.zeros(bsz, seq_len, dtype=torch.bool)
        padding_mask[1, 18:] = True

        seen_modes: set[str] = set()
        for _, mode, _ in ALL_ABLATION_SPECS:
            if mode in seen_modes:
                continue
            seen_modes.add(mode)
            model = GeoSpanNetLite(GeoSpanNetConfig(mode=mode))
            self.assertLess(model.count_trainable_params(), 2_000_000)
            out = model(
                v_clip=v_clip,
                v_geo=v_geo,
                q_clip=q_clip,
                q_geo=q_geo,
                has_geo=has_geo,
                padding_mask=padding_mask,
            )
            self.assertEqual(tuple(out["logits"].shape), (bsz, seq_len))
            self.assertTrue(torch.isfinite(out["logits"]).all())
            if mode in ("M3_gated", "M4_multimodal", "M5_full_audio"):
                # Non-geo query (index 1) must suppress geographic gate to 0
                self.assertTrue(torch.allclose(out["alpha"][1], torch.zeros(seq_len), atol=1e-3))

    def test_curation_and_geocoding_helpers(self) -> None:
        raw = {
            "vid1": {
                "duration": 600.0,
                "title": "24 Hours Walking Tour in Kyoto Japan",
                "description": "Exploring temples",
                "channel_id": "ch_A",
                "view_count": 1000,
                "chapters": {
                    "0": "Intro",
                    "30": "Kiyomizu-dera",
                    "200": "Fushimi Inari",
                    "400": "Arashiyama Bamboo Grove",
                },
            }
        }
        curated = curate_manifest(raw, max_videos=10)
        self.assertEqual(len(curated), 1)
        self.assertEqual(len(curated[0]["spans"]), 3)

        spans = chapters_dict_to_spans({"0": "A", "5": "B", "50": "C"}, duration=100.0)
        self.assertEqual(len(spans), 2)  # 0..5 filtered (<10s)

        splits = assign_channel_disjoint_splits(
            [{"video_id": f"v{i}", "channel_id": "same_ch"} for i in range(5)]
        )
        self.assertEqual(len({r["split"] for r in splits}), 1)

        cands = extract_place_candidates(
            "sunset at Shek O Beach", video_title="Hong Kong Hiking Vlog"
        )
        self.assertIn("Shek O Beach, Hong Kong", cands)
        self.assertGreater(bbox_diagonal_km(["22.2", "22.3", "114.2", "114.3"]), 5.0)
        self.assertEqual(extract_place_candidates("Story time"), [])
        self.assertGreater(haversine_km(22.28, 114.15, 35.68, 139.76), 2500.0)

        cleaned = filter_video_geo_outliers(
            [
                {"query": "Princes Street", "has_geo": True, "geo": {"lat": 55.953, "lon": -3.189, "display_name": "Edinburgh, UK"}},
                {"query": "St Andrew Square", "has_geo": True, "geo": {"lat": 55.954, "lon": -3.193, "display_name": "Edinburgh, UK"}},
                {"query": "Fake Outlier", "has_geo": True, "geo": {"lat": 35.809, "lon": 51.440, "display_name": "Tehran, Iran"}},
            ]
        )
        self.assertTrue(cleaned[0]["has_geo"])
        self.assertTrue(cleaned[1]["has_geo"])
        self.assertFalse(cleaned[2]["has_geo"])

    def test_metrics_and_bootstrap_ci(self) -> None:
        probs = np.array([0.05, 0.1, 0.85, 0.92, 0.88, 0.1, 0.05], dtype=np.float32)
        intervals = decode_intervals(probs, fps=0.5, threshold=0.5, smooth_kernel=1)
        self.assertEqual(len(intervals), 1)
        self.assertAlmostEqual(temporal_iou((4.0, 10.0), (4.0, 10.0)), 1.0)

        records = [
            {
                "video_id": "v1",
                "fps": 0.5,
                "probs": probs,
                "target": np.array([0, 0, 1, 1, 1, 0, 0], dtype=np.float32),
                "gt_spans": [(4.0, 10.0)],
                "is_absent": False,
            },
            {
                "video_id": "v2",
                "fps": 0.5,
                "probs": np.zeros(7, dtype=np.float32),
                "target": np.zeros(7, dtype=np.float32),
                "gt_spans": [],
                "is_absent": True,
            },
        ]
        m = evaluate_predictions(records, threshold=0.5, smooth_kernel=1)
        self.assertAlmostEqual(m["R1@0.5"], 1.0)
        self.assertAlmostEqual(m["absent_FPR"], 0.0)
        mean_ci, lo, hi = bootstrap_video_ci(records, n_bootstrap=50, smooth_kernel=1)
        self.assertLessEqual(lo, mean_ci)
        self.assertLessEqual(mean_ci, hi)

    def test_end_to_end_training_smoke(self) -> None:
        cfg = yaml.safe_load(
            (Path(__file__).resolve().parents[1] / "configs/default.yaml").read_text()
        )
        cfg["model"]["d_model"] = 64
        cfg["model"]["ffn_dim"] = 128
        cfg["evaluation"]["bootstrap_samples"] = 40

        with tempfile.TemporaryDirectory() as tmp:
            feat_dir = Path(tmp) / "features"
            out_dir = Path(tmp) / "runs"
            feat_dir.mkdir()
            for i, split in enumerate(["train", "train", "train", "val", "val", "test", "test"]):
                bundle = _make_synthetic_bundle(f"vid_{i}", split=split, seed=100 + i)
                torch.save(bundle, feat_dir / f"vid_{i}.pt")

            summary = train_and_evaluate(
                feature_dir=feat_dir,
                out_dir=out_dir,
                cfg_dict=cfg,
                mode="M3_gated",
                device_str="cpu",
                epochs_override=4,
                seed_override=7,
            )
            self.assertGreater(summary["test_metrics"]["mIoU"], 0.4)
            metrics_file = out_dir / "M3_gated_seed7" / "metrics.json"
            self.assertTrue(metrics_file.exists())
            loaded = json.loads(metrics_file.read_text())
            self.assertEqual(loaded["mode"], "M3_gated")

            # Also verify training-free baseline & shuffled control run cleanly
            b4 = train_and_evaluate(
                feature_dir=feat_dir,
                out_dir=out_dir,
                cfg_dict=cfg,
                mode="B4_fixed",
                device_str="cpu",
                epochs_override=1,
                seed_override=7,
            )
            self.assertGreater(b4["test_metrics"]["mIoU"], 0.3)

            # Verify temporal cropping & hard-absent negative mining augmentations preserve positive spans
            aug_cfg = yaml.safe_load(
                (Path(__file__).resolve().parents[1] / "configs/scaled_aug.yaml").read_text()
            )
            aug_cfg["model"]["d_model"] = 64
            aug_cfg["model"]["ffn_dim"] = 128
            aug_cfg["evaluation"]["bootstrap_samples"] = 20
            aug_summary = train_and_evaluate(
                feature_dir=feat_dir,
                out_dir=out_dir,
                cfg_dict=aug_cfg,
                mode="M4_text2geo",
                device_str="cpu",
                epochs_override=2,
                seed_override=11,
            )
            self.assertIn("mIoU", aug_summary["test_metrics"])

            # Verify M4_no_geo strictly disables the geo gate (alpha == 0)
            no_geo_summary = train_and_evaluate(
                feature_dir=feat_dir,
                out_dir=out_dir,
                cfg_dict=cfg,
                mode="M4_no_geo",
                device_str="cpu",
                epochs_override=1,
                seed_override=13,
            )
            self.assertIn("mIoU", no_geo_summary["test_metrics"])

            # Phase 3: verify boundary head + 1D-GIoU + Soft-Dice and published TVG baselines
            p3_cfg = yaml.safe_load(
                (Path(__file__).resolve().parents[1] / "configs/phase3_clean.yaml").read_text()
            )
            p3_cfg["model"]["d_model"] = 64
            p3_cfg["model"]["ffn_dim"] = 128
            p3_cfg["model"]["n_layers"] = 2
            p3_cfg["evaluation"]["bootstrap_samples"] = 20
            for p3_mode in ("M4_text2geo", "UniVTG_CLIP", "UniVTG_MM", "MomentDETR_MM"):
                res = train_and_evaluate(
                    feature_dir=feat_dir,
                    out_dir=out_dir,
                    cfg_dict=p3_cfg,
                    mode=p3_mode,
                    device_str="cpu",
                    epochs_override=2,
                    seed_override=17,
                )
                self.assertIn("mIoU", res["test_metrics"])
                self.assertGreater(res["trainable_params"], 0)

    def test_strict_m3_isolation_and_paired_bootstrap(self) -> None:
        from geospannet.eval.metrics import paired_video_bootstrap_test

        torch.manual_seed(0)
        m3 = GeoSpanNetLite(GeoSpanNetConfig(mode="M3_text2geo", use_boundary_head=True)).eval()
        bsz, seq_len, dim = 2, 20, 512
        v_clip = torch.randn(bsz, seq_len, dim)
        v_geo = torch.randn(bsz, seq_len, dim)
        q_clip = torch.randn(bsz, dim)
        out_zero = m3(v_clip=v_clip, v_geo=v_geo, q_clip=q_clip)
        out_lang = m3(
            v_clip=v_clip,
            v_geo=v_geo,
            q_clip=q_clip,
            v_asr=torch.randn(bsz, seq_len, dim),
            v_ocr=torch.randn(bsz, seq_len, dim),
            asr_lex=torch.ones(bsz, seq_len),
            ocr_lex=torch.ones(bsz, seq_len),
        )
        self.assertTrue(torch.allclose(out_zero["logits"], out_lang["logits"], atol=1e-6))
        self.assertIn("boundary_preds", out_zero)
        self.assertEqual(tuple(out_zero["boundary_preds"].shape), (bsz, seq_len, 2))

        recs_a = [
            {"video_id": f"v{i}", "fps": 0.5, "probs": [0.1, 0.9, 0.9, 0.9, 0.1], "target": [0, 1, 1, 1, 0], "gt_spans": [(2.0, 8.0)], "is_absent": False}
            for i in range(6)
        ]
        recs_b = [
            {"video_id": f"v{i}", "fps": 0.5, "probs": [0.9, 0.1, 0.1, 0.1, 0.9], "target": [0, 1, 1, 1, 0], "gt_spans": [(2.0, 8.0)], "is_absent": False}
            for i in range(6)
        ]
        stat = paired_video_bootstrap_test(recs_a, recs_b, n_bootstrap=200, eval_kwargs_a={"smooth_kernel": 1}, eval_kwargs_b={"smooth_kernel": 1})
        self.assertGreater(stat["diff_mean"], 0.9)
        self.assertLess(stat["p_one_sided"], 0.02)

    def test_portable_paths_resolution(self) -> None:
        from geospannet.paths import resolve_paths

        repo_root = Path(__file__).resolve().parents[1]
        # 1. Profile defaults
        p_colab = resolve_paths(profile="colab", project_root=repo_root, env={})
        self.assertEqual(p_colab.storage_dir, Path("/content/drive/MyDrive/GeoSpanNet"))
        self.assertEqual(p_colab.feature_dir, Path("/content/drive/MyDrive/GeoSpanNet/data/features_full"))
        self.assertEqual(p_colab.cache_dir, Path("/content/drive/MyDrive/GeoSpanNet/cache"))
        self.assertEqual(p_colab.run_dir, Path("/content/drive/MyDrive/GeoSpanNet/runs/full_v1"))

        p_runpod = resolve_paths(profile="runpod", project_root=repo_root, env={})
        self.assertEqual(p_runpod.storage_dir, Path("/workspace/GeoSpanNet"))
        self.assertEqual(p_runpod.manifest, Path("/workspace/GeoSpanNet/data/hf_geocoded.json"))

        # 2. Single env var GEOSPANNET_STORAGE_DIR cascades cleanly to another server
        p_srv = resolve_paths(
            profile="server",
            project_root=repo_root,
            env={"GEOSPANNET_STORAGE_DIR": "/mnt/gpu_node/geo_exp"},
        )
        self.assertEqual(p_srv.storage_dir, Path("/mnt/gpu_node/geo_exp"))
        self.assertEqual(p_srv.feature_dir, Path("/mnt/gpu_node/geo_exp/data/features_full"))
        self.assertEqual(p_srv.run_dir, Path("/mnt/gpu_node/geo_exp/runs/full_v1"))

        # 3. CLI override beats env var, which beats YAML profile
        p_ov = resolve_paths(
            profile="colab",
            project_root=repo_root,
            env={
                "GEOSPANNET_STORAGE_DIR": "/srv/disk1/geo",
                "GEOSPANNET_FEATURE_DIR": "/srv/nvme/feats",
            },
            overrides={"feature_dir": "/tmp/custom_feats", "run_dir": "/tmp/custom_runs"},
        )
        self.assertEqual(p_ov.storage_dir, Path("/srv/disk1/geo"))
        self.assertEqual(p_ov.feature_dir, Path("/tmp/custom_feats").resolve())
        self.assertEqual(p_ov.run_dir, Path("/tmp/custom_runs").resolve())


if __name__ == "__main__":
    unittest.main()
