# Bundled Weights and Limitations

This repository includes two compact project-specific weight files so the local demo runs immediately without a dataset or training run.

## Included artifacts

| Path | Size | Component | Training / Calibration Provenance |
|---|---:|---|---|
| `weights/M4_text2geo_seed42/best_model.pt` & `metrics.json` | ~3.8 MB | **GeoSpan** (`M4_text2geo_pre`, seed 42) | Trained on the Clean97 travel subset (34 cached training videos, 12 validation videos, creator-disjoint splits) with a pretrained GeoNames/OSM `NeuralTextToGeoEncoder` (`text2geo_hidden_dim=256`, `text2geo_blocks=2`). Validation-tuned thresholds: `tuned_threshold=0.35`, `tuned_presence_threshold=0.557`. |
| `weights/georef.json` | ~4 KB | **GeoRef-Contrastive** & **Text baseline** (`georef-ridge-v1`) | Train-only weighted Ridge proposal ranker (`ridge_alpha=0.1`, 23 base proposal and curve features) fitted on 34/64 Clean97 training videos (370 positive queries). |

## External frozen encoders (downloaded on demand)

The frozen feature extractors are **not** committed to Git:

- **OpenCLIP `ViT-B-16` (`openai`)** — frame, text, and reference-photo embeddings.
- **GeoCLIP** — frame-level geographic embeddings.

On the first video upload or feature-extraction run, these weights download automatically to the local Hugging Face / OpenCLIP / GeoCLIP cache if not already present.

## Scope and limitations

1. **Ranking only vs. presence detection:** `GeoRef-Contrastive` and the matched text baseline (`Ranker-no_geo`) rank candidate intervals **even when the queried place does not appear in the video**. Reference photos re-order candidates via category-contrastive visual similarity; they do not provide a yes/no presence verdict.
2. **Neural presence head calibration:** `M4_text2geo` includes a learned presence head with a validation-tuned threshold (`0.557`). On out-of-domain uploads, visually similar scenes, or short clips, it can still emit false positives or miss brief appearances.
3. **Held-out benchmark findings (Clean97 test):** Reference photos helped most on fine-grained same-category `<25 km` pairwise discrimination (`63.9%` vs. `56.2%` CLIP text over 169 pairs). On full-video localization across 125 positive queries, adding reference photos gave a modest mean IoU lift (`0.2914` vs. `0.2841` no-geo), while recall at IoU 0.5 moved from `28.8%` to `27.2%` and the 95% creator-bootstrap interval against time-shifted photos crossed zero.
4. **Chapter supervision vs. visual confirmation:** Training and evaluation chapters mark topical segments rather than frame-accurate visual visibility; spoken or on-screen mentions do not prove a landmark is visible.
5. **Licenses:** Code and the bundled project weights in this directory are released under the repository's MIT License. Third-party pretrained encoders (OpenCLIP, GeoCLIP) and user-supplied media remain subject to their respective licenses.
