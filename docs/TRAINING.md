# Training and Evaluation

This guide covers feature extraction, neural temporal-grounding training (`GeoSpan`), and proposal-ranker fitting (`GeoRef`) from local MP4 videos.

## Prerequisites

Install [Pixi](https://pixi.sh), then set up the locked environment from the repository root:

```bash
pixi install
pixi run test
```

Pixi installs Python 3.12, FFmpeg, PyTorch, OpenCLIP, and GeoCLIP. The first feature-extraction run downloads frozen OpenCLIP (`ViT-B-16`, `openai`) and GeoCLIP weights unless they are already cached locally. Optional `--with-ocr` requires `easyocr`; optional `--with-audio` downloads `laion/larger_clap_general`.

## 1. Prepare videos and a manifest

Place local videos under a directory as `<video_id>.mp4` (for example `data/videos/vid_001.mp4`) and create a JSON manifest (`data/manifest.json`) containing a non-empty list of records:

```json
[
  {
    "video_id": "vid_001",
    "channel_id": "creator_a",
    "split": "train",
    "duration": 120.0,
    "spans": [
      {
        "query": "Eiffel Tower",
        "t_start": 10.0,
        "t_end": 28.0,
        "geo": {
          "lat": 48.8584,
          "lon": 2.2945,
          "osm_desc": "tower"
        }
      }
    ]
  }
]
```

Manifest and split requirements (enforced by `src/geospannet/data/manifest.py` and `src/geospannet/train.py`):

- Every `video_id` must be unique and match `[A-Za-z0-9_-][A-Za-z0-9_.-]*`.
- Every `split` must be strictly `"train"`, `"val"`, or `"test"`.
- If `channel_id` is present, no creator may appear in more than one split.
- `train`, `val`, and `test` must each contain at least one cached feature bundle with annotated queries (`train.py` refuses split fallback).
- Include at least 2 videos per split (3+ when using hard-negative mining) so cross-video absent-query synthesis is active.

Optional VidChapters curation and Nominatim geocoding helpers are also available via `pixi run curate --help` and `pixi run geocode --help`.

## 2. Extract frozen multimodal features

```bash
pixi run extract \
  --manifest data/manifest.json \
  --video-dir data/videos \
  --out-dir data/features \
  --fps 0.5 \
  --device auto
```

- Writes FP16 feature bundles to `data/features/<video_id>.pt` and skips already-cached videos.
- Add `--with-ocr` and/or `--with-audio` if those optional modalities and packages are installed.
- `is_spoken` and `has_ocr_match` fields stored in bundles inspect ground-truth windows for evaluation slice reporting only; they are not model inputs.

## 3. Train and evaluate neural GeoSpan models

Single mode (for example `M4_multimodal` or `M4_text2geo`):

```bash
pixi run train \
  --config configs/default.yaml \
  --manifest data/manifest.json \
  --feature-dir data/features \
  --out-dir runs/m4 \
  --mode M4_multimodal \
  --device auto
```

Full ablation suite (`B1_asr_ocr` through `M5_full_audio`):

```bash
pixi run train \
  --config configs/default.yaml \
  --manifest data/manifest.json \
  --feature-dir data/features \
  --out-dir runs/ablations \
  --all-modes \
  --workers 4 \
  --device cpu
```

Outputs per run:

- `runs/.../<mode>_seed<seed>/best_model.pt` — best validation checkpoint.
- `runs/.../<mode>_seed<seed>/metrics.json` — validation-tuned localization/presence thresholds, test metrics, slice metrics, and 95% video-bootstrap `mIoU` CI.
- `runs/.../ablation_summary.{json,md}` — written when `--all-modes` is used.

Pass `--text2geo-ckpt <path>` to initialize `M3_text2geo` / `M4_text2geo` from a pretrained `NeuralTextToGeoEncoder` checkpoint (see `scripts/pretrain_text2geo.py`). To load newly trained checkpoints in the local demo alongside the bundled weights, run:

```bash
pixi run demo --run-dirs runs/m4
```

## 4. Fit and export the GeoRef proposal ranker

Fit the train-only weighted Ridge proposal ranker (`georef-ridge-v1`) on training bundles and export a standalone weight file for the demo:

```bash
pixi run ranker \
  --manifest data/manifest.json \
  --features data/features \
  --out weights/georef.json
```

Add `--allow-partial` if your local `data/features` directory intentionally holds a subset of the training videos listed in the manifest.

## 5. Additional evaluation scripts

Research evaluation scripts live under `scripts/` (run with `PYTHONPATH=scripts` from the repository root):

- `scripts/build_georef_cache.py` — paced Wikimedia Commons reference-photo cache builder. Requires setting `GEOSPANNET_USER_AGENT` to an identifiable application name and contact.
- `scripts/eval_georef_val.py` — validation-only pairwise scale analysis and full-video proposal reranking with creator-bootstrap CIs and time-shifted controls.
- `scripts/run_dev_neural_ablation.py` — 3-seed neural ablation on train/val splits.
- `scripts/train_proposal_ranker.py` and `scripts/probe_geo_rerank.py` — proposal-ranking diagnostics.

## Notes and caveats

- **Always pass `--manifest` explicitly** when training on custom data; omitting it falls back to the default path in `configs/paths.yaml` if that file exists.
- **Memory usage:** `GeoSpanDataset` preloads `.pt` feature bundles into CPU RAM.
- **Checkpoint safety:** feature bundles and checkpoints are loaded with `torch.load(..., weights_only=True)`.
