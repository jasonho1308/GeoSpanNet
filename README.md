# GeoSpanNet

Find the part of a video that best fits a text prompt and optional reference photos. This repository combines the local web demo (`src/geospannet/demo.py`), feature extraction, neural training, GeoRef proposal ranking, evaluation, and tests.

**Paper:** [GeoSpanNet: Temporal Grounding of Place Names in Video Using Reference Images (PDF)](docs/GeoSpanNet_Paper.pdf)

![GeoSpanNet architecture: GeoSpan neural temporal grounder and GeoRef photo-based clip ranker](docs/assets/architecture.png)

## Run the demo

Install [Pixi](https://pixi.sh) and extract this repository. From its root, run `sh demo.sh` on Apple Silicon macOS or x86-64 Linux. On x86-64 Windows, run `demo.bat`. You can also use `pixi run demo`. Open **http://127.0.0.1:7860** and keep the terminal open. Stop with Ctrl+C.

Pixi prepares Python, FFmpeg and the ML packages. The first upload loads the frozen OpenCLIP and GeoCLIP encoders and can download their pretrained weights if not cached. Allow time and disk space for these downloads. The project-specific weights are included; no training set, Git history, cloud account or API key is needed for local search.

1. Upload a browser-playable MP4. Indexing uses local CPU or accelerator resources.
2. Enter a place or event. Optionally select multiple local photos or Google Images thumbnails.
3. Choose **Locate in Video**. Click a ranked interval to seek to it.

GeoRef and the matched baseline rank candidate intervals **even when the target is absent**. Reference photos adjust the order, not a yes/no verdict. The neural M4 model has its own learned presence head; its threshold can still produce false positives. A transcript mention is not visual confirmation.

## Research workflow

See [Training and evaluation](docs/TRAINING.md) and [Weights and limitations](weights/README.md). Run `pixi run test` for offline unit tests and a small training smoke test after setup. Run `pixi run python scripts/check_demo_upload.py --help` for a live check against a running server.

---

This project is created for ELEC4542 Project Submission at the University of Hong Kong.
