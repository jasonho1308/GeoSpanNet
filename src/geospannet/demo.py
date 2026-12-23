"""Local GeoSpanNet demo. Run with python -m geospannet.demo --port 7860."""

from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import uuid
import tempfile
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from geospannet.data.extract_features import (
    encode_video_and_queries,
    lexical_overlap_score,
    select_device,
    tokenize_place_words,
)
from geospannet.eval.metrics import decode_intervals, smooth_probabilities, temporal_iou
from geospannet.models.geospannet_lite import GeoSpanNetConfig, GeoSpanNetLite
from .demo_images import (
    MAX_PHOTO_TOTAL_BYTES,
    MAX_REFERENCE_IMAGES,
    google_images_available,
    local_images,
    search_images,
    selected_images,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
RANKER_PATH = REPO_ROOT / "weights" / "georef.json"

HF_VIDEO_BASE = "https://huggingface.co/datasets/lucas-ventura/chapter-llama/resolve/main/videos"
MAX_JSON_BYTES = 16 * 1024
MAX_QUERY_LENGTH = 500
MAX_IMAGE_QUERY_LENGTH = 250
MAX_PHOTO_JSON_BYTES = 4 * ((MAX_PHOTO_TOTAL_BYTES + 2) // 3) + MAX_JSON_BYTES


def upload_duration(path: Path) -> float:
    """Use container metadata, not rounded frame counts or chapter labels."""
    probe = subprocess.run(
        ['ffprobe', '-v', 'error', '-protocol_whitelist', 'file,pipe', '-f', 'mov',
         '-enable_drefs', '0', '-select_streams', 'v:0', '-show_entries', 'stream=codec_type:format=duration',
         '-of', 'json', str(path)], capture_output=True, timeout=15,
    )
    if probe.returncode:
        raise ValueError('Choose a readable MP4 video.')
    info = json.loads(probe.stdout)
    if not info.get('streams'):
        raise ValueError('The upload contains no video stream.')
    seconds = float(info.get('format', {}).get('duration', 0))
    if not math.isfinite(seconds) or not 6 <= seconds <= 3600:
        raise ValueError('Choose an MP4 between 6 seconds and 1 hour long.')
    return seconds


def decode_uploaded_frames(path: Path, directory: Path, fps: float) -> list[Path]:
    """Decode only local MP4 tracks, with external media references disabled."""
    subprocess.run(
        ['ffmpeg', '-hide_banner', '-loglevel', 'error', '-threads', '1',
         '-protocol_whitelist', 'file,pipe', '-f', 'mov', '-enable_drefs', '0',
         '-i', str(path), '-map', '0:v:0', '-vf', f'fps={fps}', '-q:v', '3',
         str(directory / 'frame_%06d.jpg')],
        check=True, capture_output=True,
    )
    frames = sorted(directory.glob('frame_*.jpg'))
    if not frames:
        raise ValueError('Could not decode video frames.')
    return frames


def _load_yaml_model_cfg(config_path: Path) -> dict[str, Any]:
    if config_path.is_file():
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
        return raw.get("model", {})
    return {}


class DemoRuntimeError(RuntimeError):
    """An inference or encoder failure with a user-facing message."""


class DemoEngine:
    """Holds cached video index, loaded GeoSpanNet checkpoints, and lazy CLIP/GeoCLIP encoders."""

    def __init__(
        self,
        feature_dir: Path | None = None,
        manifest_path: Path | None = None,
        run_dirs: list[Path] | None = None,
        config_path: Path = REPO_ROOT / "configs" / "default.yaml",
        device_str: str = "auto",
        extra_feature_dirs: list[Path] | None = None,
        georef_paths: list[Path] | None = None,
    ) -> None:
        self.feature_dir = feature_dir
        self.feature_dirs = ([feature_dir] if feature_dir is not None else []) + [
            p for p in (extra_feature_dirs or []) if p != feature_dir
        ]
        self.config_path = config_path
        self.device = select_device(device_str)
        self.model_cfg_dict = _load_yaml_model_cfg(config_path)
        self._lock = threading.Lock()

        # Lazy-loaded frozen encoders (loaded on first custom query / upload)
        self._clip_model: Any = None
        self._clip_preprocess: Any = None
        self._clip_tokenizer: Any = None
        self._geoclip_model: Any = None
        self._uploads = tempfile.TemporaryDirectory(prefix="geospannet-")
        self._text_cache: dict[str, torch.Tensor] = {}

        # Load Wikimedia Commons GeoRef embeddings (val + test) if present
        self.georef_index: dict[tuple[str, str], dict[str, Any]] = {}
        for gp in (georef_paths or []):
            if gp.is_file():
                try:
                    raw = torch.load(gp, map_location="cpu", weights_only=True)
                    for k, v in raw.items():
                        if isinstance(k, tuple) and len(k) >= 2 and isinstance(v, dict) and "embs" in v:
                            self.georef_index[(str(k[0]), str(k[1]).strip().lower())] = v
                except Exception:
                    pass
        self._no_geo_ranker: Any = None
        self._ranker_helpers: Any = None

        # Load manifest metadata for titles/URLs
        self.meta_by_id: dict[str, dict[str, Any]] = {}
        if manifest_path is not None and manifest_path.is_file():
            try:
                rows = json.loads(manifest_path.read_text(encoding="utf-8"))
                for r in rows:
                    self.meta_by_id[str(r["video_id"])] = r
            except Exception:
                pass

        # Index cached .pt videos (metadata only to stay lightweight in RAM)
        self.videos: dict[str, dict[str, Any]] = {}
        self._bundle_cache: dict[str, dict[str, Any]] = {}
        self._index_videos()

        # Discover available trained models + zero-shot baselines
        self.models: dict[str, dict[str, Any]] = {}
        self._discover_models(run_dirs or [])

    def _index_videos(self) -> None:
        for fdir in self.feature_dirs:
            if not fdir.is_dir():
                continue
            for pt in sorted(fdir.glob("*.pt")):
                vid = pt.stem
                meta = self.meta_by_id.get(vid, {})
                try:
                    d = torch.load(pt, map_location="cpu", weights_only=True)
                except Exception:
                    continue
                queries = []
                for q in d.get("queries", []):
                    queries.append(
                        {
                            "query": str(q.get("query", "")),
                            "t_start": float(q.get("t_start", 0.0)),
                            "t_end": float(q.get("t_end", 0.0)),
                            "has_geo": bool(q.get("has_geo", False)),
                            "is_spoken": bool(q.get("is_spoken", False)),
                            "has_ocr_match": bool(q.get("has_ocr_match", False)),
                        }
                    )
                self.videos[vid] = {
                    "video_id": vid,
                    "title": str(meta.get("title") or d.get("title") or vid),
                    "split": str(meta.get("split") or d.get("split", "train")),
                    "duration": round(float(d.get("duration", 0.0)), 1),
                    "fps": float(d.get("fps", 0.5)),
                    "num_frames": int(d["v_clip"].shape[0]),
                    "pt_path": str(pt),
                    "video_url": f"{HF_VIDEO_BASE}/{vid[:2]}/{vid}.mp4",
                    "youtube_url": f"https://www.youtube.com/watch?v={vid}",
                    "queries": queries,
                    "is_uploaded": False,
                }

    def _discover_models(self, run_dirs: list[Path]) -> None:
        for directory in [REPO_ROOT / "weights", *run_dirs]:
            if not directory.is_dir():
                continue
            for sub in sorted(directory.iterdir()):
                metrics_p = sub / "metrics.json"
                ckpt_p = sub / "best_model.pt"
                if not metrics_p.is_file() or not ckpt_p.is_file():
                    continue
                try:
                    m = json.loads(metrics_p.read_text(encoding="utf-8"))
                    mode = str(m["mode"])
                    threshold = float(m["tuned_threshold"])
                    presence_threshold = float(m["tuned_presence_threshold"])
                except (OSError, ValueError, KeyError, TypeError):
                    continue
                key = f"{directory.name}/{sub.name}"
                variant = str(m.get("variant", mode))
                label = f"{variant} (seed {m['seed']})" if "seed" in m else variant
                self.models[key] = {
                    "key": key,
                    "label": label,
                    "mode": mode,
                    "ckpt_path": ckpt_p,
                    "text2geo_hidden_dim": m.get("text2geo_hidden_dim", self.model_cfg_dict.get("text2geo_hidden_dim", 0)),
                    "text2geo_blocks": m.get("text2geo_blocks", self.model_cfg_dict.get("text2geo_blocks", 2)),
                    "threshold": threshold,
                    "presence_threshold": presence_threshold,
                    "model": None,
                }

        if RANKER_PATH.is_file():
            for name, label, mode in (
                ("GeoRef-Contrastive", "GeoRef-Contrastive · Ranking only", "GEOREF_CONTRASTIVE"),
                ("Ranker-no_geo", "Text baseline · Ranking only", "RANKER_NO_GEO"),
            ):
                key = f"georef/{name}"
                self.models[key] = {
                    "key": key,
                    "label": label,
                    "mode": mode,
                    "threshold": None,
                    "presence_threshold": None,
                }

    def _ensure_georef_ranker(self) -> tuple[Any, Any]:
        """Lazily load the bundled, fitted proposal ranker."""
        if self._no_geo_ranker is None:
            from geospannet.ranker import load_ranker

            try:
                self._no_geo_ranker, self._ranker_helpers = load_ranker(RANKER_PATH)
            except Exception as exc:
                raise DemoRuntimeError("GeoRef ranker is unavailable. Check the bundled weights.") from exc
        return self._no_geo_ranker, self._ranker_helpers

    def _get_model(self, model_key: str) -> tuple[GeoSpanNetLite, dict[str, Any]]:
        info = self.models[model_key]
        if info["model"] is None:
            cfg = GeoSpanNetConfig(
                mode=info["mode"],
                proj_dim=int(self.model_cfg_dict.get("proj_dim", 32)),
                d_model=int(self.model_cfg_dict.get("d_model", 96)),
                n_heads=int(self.model_cfg_dict.get("n_heads", 4)),
                n_layers=int(self.model_cfg_dict.get("n_layers", 2)),
                ffn_dim=int(self.model_cfg_dict.get("ffn_dim", 192)),
                dropout=float(self.model_cfg_dict.get("dropout", 0.25)),
                modality_dropout=0.0,
                text2geo_hidden_dim=int(info["text2geo_hidden_dim"]),
                text2geo_blocks=int(info["text2geo_blocks"]),
            )
            if info.get("ckpt_path") is None:
                raise DemoRuntimeError("Model checkpoint is unavailable.")
            try:
                net = GeoSpanNetLite(cfg)
                sd = torch.load(info["ckpt_path"], map_location="cpu", weights_only=True)
                if isinstance(sd, dict) and "model_state_dict" in sd:
                    sd = sd["model_state_dict"]
                net.load_state_dict(sd, strict=True)
            except Exception as exc:
                raise DemoRuntimeError("Could not load the model checkpoint with its expected architecture.") from exc
            net = net.to(self.device).eval()
            info["model"] = net
        return info["model"], info

    def _ensure_clip(self) -> None:
        if self._clip_model is not None:
            return
        import open_clip

        try:
            model, _, preprocess = open_clip.create_model_and_transforms("ViT-B-16", pretrained="openai")
        except Exception as exc:
            raise DemoRuntimeError("Could not load the CLIP encoder. Check the pretrained model cache.") from exc
        self._clip_model = model.to(self.device).eval()
        self._clip_preprocess = preprocess
        self._clip_tokenizer = open_clip.get_tokenizer("ViT-B-16")

    def _ensure_geoclip(self) -> None:
        if self._geoclip_model is not None:
            return
        from geoclip import GeoCLIP

        try:
            self._geoclip_model = GeoCLIP().to(self.device).eval()
        except Exception as exc:
            raise DemoRuntimeError("Could not load the GeoCLIP encoder. Check the pretrained model cache.") from exc

    @torch.inference_mode()
    def encode_query_text(self, text: str) -> torch.Tensor:
        key = text.strip().lower()
        if key in self._text_cache:
            return self._text_cache[key]
        self._ensure_clip()
        tokens = self._clip_tokenizer([text.strip()]).to(self.device)
        emb = F.normalize(self._clip_model.encode_text(tokens).float(), dim=-1).squeeze(0).cpu()
        self._text_cache[key] = emb
        return emb

    def _load_bundle(self, video_id: str) -> dict[str, Any]:
        if video_id in self._bundle_cache:
            return self._bundle_cache[video_id]
        info = self.videos[video_id]
        try:
            d = torch.load(info["pt_path"], map_location="cpu", weights_only=True)
        except Exception as exc:
            raise DemoRuntimeError("Could not load the indexed video features.") from exc
        # Keep a small LRU of 8 videos in RAM
        if len(self._bundle_cache) >= 8:
            oldest = next(iter(self._bundle_cache))
            del self._bundle_cache[oldest]
        self._bundle_cache[video_id] = d
        return d

    def ingest_uploaded_mp4(self, filename: str, staged_path: Path, fps: float = 0.5) -> dict[str, Any]:
        """Extract CLIP + GeoCLIP features for a user-uploaded .mp4 clip and register it."""
        with self._lock:
            vid = 'upload_' + uuid.uuid4().hex
            upload_dir = Path(self._uploads.name)
            mp4_path = upload_dir / f'{vid}.mp4'
            pt_path = upload_dir / f'{vid}.pt'
            try:
                staged_path.replace(mp4_path)
                duration = upload_duration(mp4_path)
                self._ensure_clip()
                self._ensure_geoclip()
                rec = {"video_id": vid, "split": "upload", "duration": duration, "spans": [], "asr": None}
                with tempfile.TemporaryDirectory(dir=upload_dir) as frame_dir:
                    frames = decode_uploaded_frames(mp4_path, Path(frame_dir), fps)
                    # A non-finite frame contaminates every temporal score. Never cache it.
                    def extract(device):
                        return encode_video_and_queries(
                            video_record=rec, video_path=mp4_path, clip_model=self._clip_model,
                            clip_preprocess=self._clip_preprocess, clip_tokenizer=self._clip_tokenizer,
                            geoclip_model=self._geoclip_model, device=device, fps=fps, batch_size=32, pre_decoded_frames=frames,
                        )

                    def valid(features):
                        return all(torch.isfinite(features[k]).all().item() for k in ('v_clip', 'v_geo'))

                    bundle = extract(self.device)
                    if not valid(bundle) and self.device.type != 'cpu':
                        try:
                            self._clip_model.cpu()
                            self._geoclip_model.cpu()
                            bundle = extract(torch.device('cpu'))
                        finally:
                            self._clip_model.to(self.device)
                            self._geoclip_model.to(self.device)
                    if not valid(bundle):
                        raise ValueError('Could not index this video reliably. Try a different MP4 export.')
                torch.save(bundle, pt_path)
            except Exception:
                mp4_path.unlink(missing_ok=True)
                pt_path.unlink(missing_ok=True)
                raise
            if len(self._bundle_cache) >= 8:
                del self._bundle_cache[next(iter(self._bundle_cache))]
            self._bundle_cache[vid] = bundle
            info = {
                "video_id": vid,
                "title": f"[Uploaded] {filename}",
                "split": "upload",
                "duration": round(float(bundle.get("duration", 0.0)), 1),
                "fps": float(bundle.get("fps", fps)),
                "num_frames": int(bundle["v_clip"].shape[0]),
                "pt_path": str(pt_path),
                "local_mp4": str(mp4_path),
                "video_url": f"/uploads/{vid}.mp4",
                "youtube_url": "",
                "queries": [],
                "is_uploaded": True,
            }
            self.videos[vid] = info
            return info

    @torch.inference_mode()
    def run_query(
        self,
        video_id: str,
        query_text: str,
        model_keys: list[str],
        custom_threshold: float | None = None,
        custom_pthr: float | None = None,
        reference_ids: list[str] | None = None,
    ) -> dict[str, Any]:
        if video_id not in self.videos:
            raise ValueError("Unknown video_id")
        query_text = query_text.strip()
        if not query_text:
            raise ValueError("Query text cannot be empty")

        references = []
        selected_source = "none"
        if reference_ids:
            georef_key = next(
                (key for key, info in self.models.items() if info["mode"] == "GEOREF_CONTRASTIVE"),
                None,
            )
            if georef_key is None:
                raise ValueError("GeoRef is unavailable for selected reference images")
            if georef_key not in model_keys:
                model_keys = [*model_keys, georef_key]
            references, selected_source = selected_images(query_text, reference_ids)
            if len(references) != len(reference_ids):
                raise DemoRuntimeError("Could not retrieve all selected reference images")

        with self._lock:
            bundle = self._load_bundle(video_id)
            fps = float(bundle.get("fps", 0.5))
            duration = float(bundle.get("duration", len(bundle["v_clip"]) / fps))
            v_clip = bundle["v_clip"].float()
            t_len = int(v_clip.shape[0])
            v_geo = bundle["v_geo"].float()
            v_asr = bundle.get("v_asr", torch.zeros_like(v_clip)).float()
            v_ocr = bundle.get("v_ocr", torch.zeros_like(v_clip)).float()
            v_audio = bundle.get("v_audio", torch.zeros_like(v_clip)).float()
            selected_embs = None
            if references:
                self._ensure_clip()
                batch = torch.stack([self._clip_preprocess(image) for image in references]).to(self.device)
                embs = self._clip_model.encode_image(batch).float()
                if (
                    embs.shape != (len(references), v_clip.shape[-1])
                    or not torch.isfinite(embs).all()
                    or (embs.norm(dim=-1) <= 1e-6).any()
                ):
                    raise DemoRuntimeError("Selected reference image embeddings are invalid")
                selected_embs = F.normalize(embs, dim=-1).cpu()
            asr_texts: list[str] = list(bundle.get("asr_texts", [""] * t_len))
            ocr_texts: list[str] = list(bundle.get("ocr_texts", [""] * t_len))

            # Reuse cached query embedding if exact match to a dataset query (instant, no CLIP load needed)
            matched_gt: dict[str, Any] | None = None
            q_clip: torch.Tensor | None = None
            q_geo = torch.zeros(v_geo.shape[-1], dtype=torch.float32)
            q_osm = torch.zeros(v_clip.shape[-1], dtype=torch.float32)
            q_audio = torch.zeros(v_audio.shape[-1], dtype=torch.float32)
            has_geo_val = 0.0

            for q in bundle.get("queries", []):
                if str(q.get("query", "")).strip().lower() == query_text.lower():
                    matched_gt = {
                        "query": str(q["query"]),
                        "t_start": float(q["t_start"]),
                        "t_end": float(q["t_end"]),
                        "is_spoken": bool(q.get("is_spoken", False)),
                        "has_ocr_match": bool(q.get("has_ocr_match", False)),
                    }
                    q_clip = q["q_clip"].float()
                    q_geo = q.get("q_geo", q_geo).float()
                    q_osm = q.get("q_osm", q_osm).float()
                    q_audio = q.get("q_audio", q_audio).float()
                    has_geo_val = 1.0 if q.get("has_geo", False) else 0.0
                    break

            if q_clip is None:
                q_clip = self.encode_query_text(query_text)

            q_toks = tokenize_place_words(query_text)
            asr_lex_np = np.array([lexical_overlap_score(q_toks, txt) for txt in asr_texts], dtype=np.float32)
            ocr_lex_np = np.array([lexical_overlap_score(q_toks, txt) for txt in ocr_texts], dtype=np.float32)

            # Move tensors once to device
            dev = self.device
            t_v_clip = v_clip.unsqueeze(0).to(dev)
            t_v_geo = v_geo.unsqueeze(0).to(dev)
            t_v_asr = v_asr.unsqueeze(0).to(dev)
            t_v_ocr = v_ocr.unsqueeze(0).to(dev)
            t_v_aud = v_audio.unsqueeze(0).to(dev)
            t_q_clip = q_clip.unsqueeze(0).to(dev)
            t_q_geo = q_geo.unsqueeze(0).to(dev)
            t_q_osm = q_osm.unsqueeze(0).to(dev)
            t_q_aud = q_audio.unsqueeze(0).to(dev)
            t_has_geo = torch.tensor([has_geo_val], dtype=torch.float32, device=dev)
            t_pad = torch.zeros((1, t_len), dtype=torch.bool, device=dev)
            t_asr_lex = torch.from_numpy(asr_lex_np).unsqueeze(0).to(dev)
            t_ocr_lex = torch.from_numpy(ocr_lex_np).unsqueeze(0).to(dev)

            results: list[dict[str, Any]] = []
            for mk in model_keys:
                if mk not in self.models:
                    continue
                info = self.models[mk]
                reference_source = "none"
                reference_count = 0
                ranking_only = info['mode'] in ('GEOREF_CONTRASTIVE', 'RANKER_NO_GEO')
                if ranking_only:
                    use_georef = info["mode"] == "GEOREF_CONTRASTIVE"
                    v_c_norm = F.normalize(v_clip, dim=-1)
                    q_c_norm = F.normalize(q_clip, dim=-1)
                    s_sem_np = (v_c_norm @ q_c_norm).numpy()
                    s_geo_np = (F.normalize(v_geo, dim=-1) @ F.normalize(q_geo, dim=-1)).numpy() if has_geo_val > 0 else np.zeros(t_len, dtype=np.float32)
                    s_osm_np = (v_c_norm @ F.normalize(q_osm, dim=-1)).numpy() if q_osm.abs().sum() > 0 else np.zeros(t_len, dtype=np.float32)

                    ref_embs = None
                    if use_georef:
                        if selected_embs is not None:
                            ref_embs = selected_embs
                        else:
                            ref_entry = self.georef_index.get((video_id, query_text.lower()))
                            if ref_entry is not None:
                                ref_embs = ref_entry["embs"]
                    ranker, rh = self._ensure_georef_ranker()
                    if ranker is None or rh is None:
                        raise DemoRuntimeError('GeoRef ranker is unavailable. Select a neural model instead.')
                    item_dict = {
                        "v_clip": v_clip,
                        "v_geo": v_geo,
                        "v_asr": v_asr,
                        "v_ocr": v_ocr,
                        "q_clip": q_clip,
                        "q_geo": q_geo,
                        "q_osm": q_osm,
                        "asr_lex": torch.from_numpy(asr_lex_np),
                        "ocr_lex": torch.from_numpy(ocr_lex_np),
                        "fps": fps,
                        "has_geo": torch.tensor(has_geo_val),
                    }
                    pool, x_base = rh["base_features"](item_dict)
                    s_no = rh["predict"](ranker, x_base)
                    _, _, ref_contr, has_ref = rh["compute_georef_curves"](v_c_norm, ref_embs, q_osm)
                    if use_georef and selected_embs is not None and not has_ref:
                        raise DemoRuntimeError("GeoRef could not use the selected reference images")
                    contr_curve = smooth_probabilities(rh["standardize"](ref_contr), 3) if has_ref else np.zeros(t_len, dtype=np.float32)
                    if use_georef and has_ref:
                        reference_source = selected_source if selected_embs is not None else "cached_wikimedia"
                        reference_count = len(ref_embs)
                        vals = [0.5 * cf[0] + 0.5 * cf[3] for s_i, e_i, _ in pool for cf in [rh["curve_features"](contr_curve, s_i, e_i)]]
                        p_sig = rh["standardize"](np.asarray(vals, dtype=np.float64))
                        b_std = max(float(s_no.std()), 1e-4)
                        s_fused = s_no + 0.20 * b_std * p_sig
                        alpha_np = np.full(t_len, 0.20, dtype=np.float32)
                    else:
                        s_fused = s_no
                        alpha_np = np.zeros(t_len, dtype=np.float32)
                    order = np.argsort(-s_fused)
                    raw_spans = []
                    probs = np.zeros(t_len, dtype=np.float32)
                    s_min, s_max = float(s_fused.min()), float(s_fused.max())
                    for idx_p in order[:5]:
                        s_i, e_i, _ = pool[int(idx_p)]
                        sc_norm = float((s_fused[int(idx_p)] - s_min) / (s_max - s_min + 1e-6))
                        raw_spans.append((round(s_i / fps, 1), round(e_i / fps, 1), round(sc_norm, 3)))
                        probs[int(s_i):int(e_i)] = np.maximum(probs[int(s_i):int(e_i)], sc_norm)
                    smoothed = smooth_probabilities(probs, kernel=3)
                    s_sem = s_sem_np
                    s_geo = contr_curve if (use_georef and has_ref) else s_geo_np
                    alpha = alpha_np
                    # No presence classifier: return the ranked proposals unconditionally.
                    thr = pthr = pres_prob = is_present = None
                else:
                    net, info = self._get_model(mk)
                    out = net(
                        v_clip=t_v_clip,
                        v_geo=t_v_geo,
                        q_clip=t_q_clip,
                        q_geo=t_q_geo,
                        has_geo=t_has_geo,
                        padding_mask=t_pad,
                        v_asr=t_v_asr,
                        v_ocr=t_v_ocr,
                        v_audio=t_v_aud,
                        asr_lex=t_asr_lex,
                        ocr_lex=t_ocr_lex,
                        q_osm=t_q_osm,
                        q_audio=t_q_aud,
                    )
                    probs = torch.sigmoid(out["logits"])[0].cpu().numpy()
                    smoothed = smooth_probabilities(probs, kernel=3)
                    pres_prob = float(torch.sigmoid(out["presence_logit"])[0].item())
                    s_sem = out["s_sem"][0].cpu().numpy()
                    s_geo = out["s_geo"][0].cpu().numpy()
                    alpha = out["alpha"][0].cpu().numpy()

                    thr = float(custom_threshold) if custom_threshold is not None else float(info['threshold'])
                    pthr = float(custom_pthr) if custom_pthr is not None else float(info['presence_threshold'])
                    raw_spans = decode_intervals(probs, fps=fps, threshold=thr, smooth_kernel=3, min_span_frames=2)
                    is_present = pres_prob >= pthr
                spans_out = []
                for s_t, e_t, sc in raw_spans[:5]:
                    if self.videos[video_id].get("is_uploaded"):
                        e_t = min(e_t, duration)
                        if s_t >= e_t:
                            continue
                    mid_i = min(t_len - 1, max(0, int(((s_t + e_t) * 0.5) * fps)))
                    iou_val = (
                        round(temporal_iou((s_t, e_t), (matched_gt["t_start"], matched_gt["t_end"])), 3)
                        if matched_gt is not None
                        else None
                    )
                    spans_out.append(
                        {
                            "t_start": round(s_t, 1),
                            "t_end": round(e_t, 1),
                            "score": round(sc, 3),
                            "iou_vs_gt": iou_val,
                            "asr_snippet": asr_texts[mid_i][:180],
                            "ocr_snippet": ocr_texts[mid_i][:120],
                        }
                    )

                # Downsample curves to <= 300 points for crisp browser canvas rendering
                stride = max(1, t_len // 300)
                idx_grid = np.arange(0, t_len, stride)
                results.append(
                    {
                        "model_key": mk,
                        "label": info["label"],
                        "mode": info["mode"],
                        "reference_source": reference_source,
                        "reference_count": reference_count,
                        "ranking_only": ranking_only,
                        "threshold": None if ranking_only else round(thr, 3),
                        "presence_threshold": None if ranking_only else round(pthr, 3),
                        "presence_prob": None if ranking_only else round(pres_prob, 4),
                        "predicted_present": None if ranking_only else bool(is_present and spans_out),
                        "spans": spans_out if ranking_only or is_present else [],
                        "raw_top_spans": spans_out,
                        "times": [round(float(i) / fps, 1) for i in idx_grid],
                        "probs": [round(float(smoothed[i]), 4) for i in idx_grid],
                        "s_sem": [round(float(s_sem[i]), 4) for i in idx_grid],
                        "s_geo": [round(float(s_geo[i]), 4) for i in idx_grid],
                        "alpha": [round(float(alpha[i]), 4) for i in idx_grid],
                    }
                )

            return {
                "video_id": video_id,
                "duration": round(duration if self.videos[video_id].get("is_uploaded") else t_len / fps, 1),
                "fps": fps,
                "query": query_text,
                "matched_gt": matched_gt,
                "results": results,
            }


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>GeoSpanNet — Interactive Video Localization Demo</title>
<style>
  :root{color-scheme:light;--bg:#f5f6f5;--card:#fff;--fg:#1e2423;--muted:#606b68;--border:#dfe4e1;--accent:#006e59;--green:#066b51;--mint:#eaf7f1;--amber:#9a5900;--red:#a23a2d;--purple:#7657ac;accent-color:var(--accent)}
  *{box-sizing:border-box}
  body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.5 -apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;-webkit-font-smoothing:antialiased}
  h1,h2,p{margin:0} h1{font-size:21px;letter-spacing:-.8px} h2{font-size:17px;letter-spacing:-.45px;font-weight:650} a{color:var(--accent);text-decoration:none}
  header{background:white;border-bottom:1px solid var(--border)}
  .bar,.layout{max-width:1376px;margin:auto;padding:0 clamp(16px,3vw,44px)}
  .bar,.brand,.row,.section-head,.tools,summary{display:flex;align-items:center;gap:10px;flex-wrap:wrap}
  .bar{min-height:72px;justify-content:space-between;padding-block:12px}.brand{gap:11px}.brand svg{display:block}.sub,.status,.note,.tools{font-size:12px;color:var(--muted)}
  .tagline{border-left:1px solid var(--border);padding-left:14px;margin-left:4px;color:var(--muted);font-size:13px}
  .tools{gap:18px}.tools label,.image-picker label,.models-box label{display:flex;align-items:center;gap:7px;cursor:pointer}
  .layout{display:grid;grid-template-columns:clamp(270px,24vw,316px) minmax(0,1fr);align-items:start;gap:22px;padding-block:26px 56px}
  .panel,.result-card{background:white;min-width:0;border:1px solid var(--border);border-radius:18px;padding:21px;box-shadow:0 2px 6px #19372905,0 1px 2px #19372905}
  .section-head{justify-content:space-between;margin-bottom:14px}.section-head h2{overflow-wrap:anywhere;line-height:1.3}.section-head a{font-size:12px;font-weight:600;white-space:nowrap}
  .step{color:var(--accent);font-size:11px;font-weight:700;letter-spacing:1.6px;text-transform:uppercase;margin-bottom:5px}
  .note{margin:6px 0 14px}.status:not(:empty){margin-top:8px;overflow-wrap:anywhere}.status:empty{display:none}
  input,button,select{font:inherit;color:inherit}input[type=checkbox]{width:15px;height:15px;margin:0;flex:none}
  input[type=text],select{border:1px solid #d5dcd8;border-radius:10px;padding:9px 11px;background:white;min-width:0;font-size:13px}
  input::placeholder{color:#737d79}input[type=text]:focus{border-color:var(--accent);outline:3px solid #dff3ea}
  :focus-visible{outline:3px solid #5cc6a8;outline-offset:3px}
  button,input::file-selector-button{border:1px solid transparent;border-radius:10px;background:var(--accent);color:white;padding:10px 15px;cursor:pointer;font-size:13px;font-weight:600;transition:background .15s,border-color .15s,box-shadow .15s}
  button:disabled{opacity:.5;cursor:default}button:not(:disabled):hover{background:#005544}
  button.secondary,input::file-selector-button,.chip{background:white;color:var(--fg);border-color:var(--border)}
  button.secondary:not(:disabled):hover,.chip:not(:disabled):hover,input::file-selector-button:hover{background:#f3faf6;color:var(--accent);border-color:#9fcebe}
  #mp4Upload{background:#fafbf9;padding:14px 10px;width:100%;border:1px dashed #bdcac4;border-radius:12px;color:var(--muted);font-size:12px;overflow:hidden;text-overflow:ellipsis}
  input::file-selector-button{padding:7px 10px;margin-right:8px;font-size:12px}#uploadBtn{width:100%;margin-top:10px;background:var(--mint);color:var(--accent);border-color:#d0e9df}
  details.library{border-top:1px solid var(--border);margin-top:20px;padding-top:16px}summary{cursor:pointer;list-style:none;font-weight:600;justify-content:space-between;font-size:13px}summary::-webkit-details-marker{display:none}summary::after{content:'⌄';font-size:17px;line-height:1;color:var(--muted)}details[open]>summary:after{transform:rotate(180deg)}
  .filters{display:flex;gap:7px;margin:14px 0 8px}.filters input{flex:1}.filters select{max-width:103px}.filters input,.filters select{padding:8px;font-size:12px}
  .video-list{max-height:46vh;overflow:auto;scrollbar-width:thin;padding:2px;display:grid;gap:4px}
  .v-item{padding:11px 10px;border:1px solid transparent;border-radius:10px;cursor:pointer;font-size:13px;overflow-wrap:anywhere;line-height:1.4}
  .v-item:hover{background:var(--bg)}.v-item.active{color:#125f4d;background:var(--mint);border-color:#b3dfcf;font-weight:600}
  .v-meta{display:flex;align-items:center;gap:9px;margin-top:6px;color:var(--muted);font-size:11px;font-weight:400;font-variant-numeric:tabular-nums}
  .badge,#selectedImageCount{display:inline-block;background:#eff2f0;padding:2px 7px;border-radius:6px;font-size:11px;font-weight:600;letter-spacing:.15px}
  .b-test,.b-upload,.b-yes,#selectedImageCount{background:#def3e9;color:#11694d}.b-no{background:#fff0ec;color:var(--red)}.b-val{background:#fff6e3;color:var(--amber)}
  video{display:block;width:100%;background:#eef0ef;max-height:clamp(210px,38vh,450px);border-radius:12px;object-fit:contain}
  .search{margin-top:22px}.search h2{font-size:21px;letter-spacing:-.65px;margin-bottom:12px}.prompt{gap:9px}#queryInput{flex:1;min-width:130px;font-size:15px;padding:12px 14px;height:48px}#runBtn{height:48px;padding-inline:20px;font-size:14px}
  .chip{font-size:12px;padding:5px 10px;border-radius:99px;font-weight:500;max-width:100%;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
  #presetChips{flex-wrap:nowrap;overflow-x:auto;scrollbar-width:thin;padding-bottom:4px}#presetChips:empty{display:none}#presetChips button{flex:none}
  .image-picker{padding-block:17px 16px}.image-picker label{font-size:14px;font-weight:600}.image-picker button.secondary{padding:5px 10px;font-size:12px}.image-picker .row{gap:9px}
  .image-grid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:10px}.image-grid:not(:empty){margin-top:14px}
  .image-option{min-width:0;position:relative;background:#fff;color:var(--fg);padding:4px;border:2px solid #e8ebe9;border-radius:12px;text-align:left}
  .image-option:not(:disabled):hover{border-color:#92c9b7;background:white}.image-option[aria-pressed=true],.image-option[aria-pressed=true]:hover{border-color:var(--accent);background:var(--mint)}
  .image-option::after{content:'';position:absolute;top:10px;right:10px;width:20px;height:20px;border-radius:50%;border:1px solid white;box-shadow:0 1px 5px #0002;background:#ffffffbd;text-align:center;line-height:20px}
  .image-option[aria-pressed=true]::after{content:'✓';background:var(--accent);color:white}.image-option img{display:block;width:100%;aspect-ratio:1.65;object-fit:cover;border-radius:7px;background:var(--bg)}
  .image-option span{display:block;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;font-size:11px;margin:7px 4px 4px;font-weight:500}
  .advanced{border-top:1px solid var(--border);padding-top:15px}.advanced summary{color:#4a5551}.advanced .sub{margin-left:auto;font-weight:400}.models-box{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(255px,100%),1fr));gap:6px;margin-top:14px}.models-box label{font-size:12px;background:#f8f9f8;padding:8px;border-radius:7px;overflow-wrap:anywhere}.models-box label:has(:checked){background:var(--mint);color:#125f4d}
  #queryStatus:not(:empty){padding:11px 13px;background:var(--bg);border-radius:9px;margin-top:15px}#queryStatus.error{color:var(--red);background:#fff1ed}
  .result-card{margin-top:15px;box-shadow:none;padding:17px;border-radius:14px}.result-card strong{overflow-wrap:anywhere}.span-btn{margin:6px 6px 0 0;background:#f2f6f4;border:1px solid #dae7e0;color:#155745;padding:7px 10px;font-size:12px;font-variant-numeric:tabular-nums}.span-btn:not(:disabled):hover{color:white}
  .timeline{display:block;width:100%;height:112px;background:#f8f9f8;border-radius:9px;margin-top:14px;cursor:crosshair}.snippet{margin-top:12px;padding:10px 12px;border-radius:8px;background:#f3f6f4;color:var(--muted);font-size:12px}
  @media(max-width:900px){.layout{grid-template-columns:1fr;gap:14px;padding-block:14px}.panel{padding:16px}.video-list{max-height:230px}.tagline,.tools .sub{display:none}.bar{min-height:60px}.section-head h2{font-size:15px}.source{display:grid;grid-template-columns:minmax(0,1fr) auto;column-gap:12px;align-items:center}.source>*{grid-column:1/-1}.source #mp4Upload{grid-column:1}.source #uploadBtn{grid-column:2;margin:0}.source details{margin-top:12px;padding-top:12px}}
  @media(max-width:570px){.bar,.layout{padding-inline:11px}.panel{border-radius:14px;padding:14px}.brand h1{font-size:18px}.image-grid{grid-template-columns:repeat(2,minmax(0,1fr))}.image-picker .row{gap:6px}.image-picker button.secondary{padding:4px 7px}.image-picker label{font-size:13px}.source #mp4Upload,.source #uploadBtn{grid-column:1/-1}.source #uploadBtn{margin-top:9px}#runBtn{width:100%;height:42px}.search h2{font-size:19px}.result-card{padding:12px}#queryInput{flex-basis:100%}.advanced summary{font-size:12px}.tools{gap:4px}}
</style>
</head>
<body>
<header><div class="bar">
  <div class="brand"><svg width="33" height="33" viewBox="0 0 36 36" aria-hidden="true"><rect width="36" height="36" rx="11" fill="#006e59"/><path d="M14 9H9v6m13-6h5v6M9 21v6h5m8 0h5v-6" stroke="white" fill="none" stroke-width="2" stroke-linecap="round"/><path d="M15 12.5 24 18l-9 5.5Z" fill="#fff"/></svg><h1>GeoSpanNet</h1><span class="tagline">Video search</span></div>
  <div class="tools"><span id="headerStats" class="sub"></span><label title="Hide labelled chapters and overlap scores"><input type="checkbox" id="blindMode">Blind test</label></div>
</div></header>
<main class="layout">
  <aside class="panel source">
    <div class="step">Source</div><h2>Upload a video</h2>
    <p class="note">MP4 · 6 sec to 1 hour<br>Processed on this computer. Pretrained encoders may need downloading on first use.</p>
    <input type="file" id="mp4Upload" accept="video/mp4" aria-label="Choose an MP4">
    <button id="uploadBtn">Index video</button><div class="status" id="uploadStatus" role="status"></div>
    <details class="library" id="library" open><summary>Video library</summary>
      <div class="filters"><select id="splitFilter" aria-label="Dataset split"><option value="test">Test split</option><option value="val">Validation</option><option value="train">Training</option><option value="all">All videos</option></select><input type="text" id="videoSearch" aria-label="Filter videos" placeholder="Filter videos…"></div>
      <div class="video-list" id="videoList"></div>
    </details>
  </aside>
  <div class="panel workspace">
    <div class="section-head"><h2 id="activeVideoTitle">Select a video</h2><a id="ytLink" href="#" target="_blank" rel="noopener" style="display:none">YouTube ↗</a></div>
    <video id="player" controls preload="none"></video>
    <section class="search">
      <h2>What are you looking for?</h2>
      <div class="row prompt"><input type="text" id="queryInput" aria-label="Place or event to locate" maxlength="500" placeholder="A place, scene or event…"><button id="runBtn">Locate in Video</button></div>
      <div id="presetChips" class="row" style="margin-top:10px"></div>
      <section class="image-picker" aria-label="Reference image picker">
        <div class="row"><label for="localPhotos">Reference photos</label>
          <input type="file" id="localPhotos" accept="image/jpeg,image/png,image/webp" multiple disabled>
          <span id="selectedImageCount" aria-live="polite" style="margin-left:auto">0 selected</span>
          <button type="button" class="secondary" id="clearImagesBtn" disabled>Clear</button>
        </div>
        <div class="status">Choose up to 8 local JPEG, PNG or WebP photos (8 MB and 24 megapixels each, 16 MB total).</div>
        <div class="row" style="margin-top:10px">
          <label><input type="checkbox" id="imageSearchEnabled" disabled>Automatic Google Images</label>
          <button type="button" class="secondary" id="findImagesBtn" disabled>Find images</button>
          <a id="manualImagesLink" href="https://www.google.com/search?udm=2" target="_blank" rel="noopener noreferrer">Open Google Images ↗</a>
        </div>
        <div class="status" id="googleDisclosure">Automatic search sends your prompt to Google as you type. The manual link also shares the prompt. Save relevant photos and choose them above.</div>
        <div class="image-grid" id="imageGrid" role="group" aria-label="Available reference images"></div>
        <div class="status" id="imageStatus" role="status"></div>
      </section>
      <details class="advanced"><summary>Advanced · Models<span class="sub" id="modelCount"></span></summary><div class="models-box" id="modelsBox"></div></details>
      <div class="status" id="queryStatus" role="status"></div>
    </section>
    <div id="resultsArea"></div>
  </div>
</main>
<script>
let allVideos = [];
let allModels = [];
let activeVideo = null;
let lastResponse = null;
let imageLookupVersion = 0;
let imageLookupTimer = null;
let imageLookupController = null;
let localPhotoVersion = 0;
let googleAvailable = false;
let queryVersion = 0;
const selectedReferenceIds = new Set();
const maxReferenceImages = 8;
const maxImageQueryLength = 250;

function escapeHtml(value) {
  return String(value).replace(/[&<>"']/g, ch => ({
    '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
  }[ch]));
}

function fmtTime(sec) {
  sec = Math.max(0, Math.round(sec));
  const m = Math.floor(sec / 60), s = sec % 60;
  return `${m}:${String(s).padStart(2, '0')}`;
}

async function boot() {
  const res = await fetch('/api/init');
  const data = await res.json();
  allVideos = data.videos || [];
  allModels = data.models || [];
  googleAvailable = Boolean(data.google_images_available);
  document.getElementById('imageSearchEnabled').disabled = !googleAvailable;
  if (!googleAvailable) document.getElementById('googleDisclosure').textContent =
    'Automatic Google Images requires ego-browser. Open Google Images manually, save photos, and choose them above. Opening Google Images shares your search prompt.';

  document.getElementById('headerStats').textContent =
    `${allVideos.length} indexed videos • ${allModels.length} models ready • Device: ${data.device}`;
  document.getElementById('library').open = allVideos.length > 0 && window.innerWidth > 900;
  renderModels();
  updateModelCount();
  document.getElementById('modelsBox').onchange = updateModelCount;
  renderVideoList();
  const firstTest = allVideos.filter(v => v.is_uploaded).at(-1) || allVideos.find(v => v.split === 'test') || allVideos[0];
  if (firstTest) selectVideo(firstTest.video_id);
  else resetImagePicker();
}

function updateModelCount() {
  document.getElementById('modelCount').textContent = `${document.querySelectorAll('#modelsBox input:checked').length} selected`;
}
function renderModels() {
  const box = document.getElementById('modelsBox');
  box.innerHTML = '';
  // Pre-select GeoRef-Contrastive (Ours), matched Ranker no_geo, and neural M4_text2geo
  const preferred = ['GEOREF_CONTRASTIVE', 'RANKER_NO_GEO', 'M4_text2geo'];
  const checkedModes = new Set();
  allModels.forEach(m => {
    let checked = false;
    if (preferred.includes(m.mode) && !checkedModes.has(m.mode)) {
      checked = true;
      checkedModes.add(m.mode);
    }
    const lbl = document.createElement('label');
    const input = document.createElement('input');
    input.type = 'checkbox';
    input.value = m.key;
    input.checked = checked;
    lbl.append(input, document.createTextNode(' ' + m.label));
    box.appendChild(lbl);
  });
}

function renderVideoList() {
  const split = document.getElementById('splitFilter').value;
  const q = document.getElementById('videoSearch').value.trim().toLowerCase();
  const list = document.getElementById('videoList');
  list.innerHTML = '';
  const filtered = allVideos.filter(v => {
    if (split !== 'all' && v.split !== split && v.split !== 'upload') return false;
    if (q && !(v.title.toLowerCase().includes(q) || v.video_id.toLowerCase().includes(q))) return false;
    return true;
  });
  filtered.forEach(v => {
    const div = document.createElement('div');
    div.className = 'v-item' + (activeVideo && activeVideo.video_id === v.video_id ? ' active' : '');
    div.tabIndex = 0;
    div.setAttribute('role','button');
    div.onclick = () => selectVideo(v.video_id);
    div.onkeydown = e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); div.click(); } };
    div.innerHTML = `
      <div>${escapeHtml(v.title.replace(/^\[Uploaded\] /,''))}</div>
      <div class="v-meta">
        <span class="badge b-${escapeHtml(v.split)}">${escapeHtml(v.split)}</span>
        <span>${fmtTime(v.duration)}</span>
        <span>${v.queries.length} chapters</span>
      </div>`;
    list.appendChild(div);
  });
}

function selectVideo(vid) {
  activeVideo = allVideos.find(v => v.video_id === vid);
  if (!activeVideo) return;
  document.getElementById('activeVideoTitle').textContent = activeVideo.title.replace(/^\[Uploaded\] /,'');
  const yt = document.getElementById('ytLink');
  if (activeVideo.youtube_url) { yt.href = activeVideo.youtube_url; yt.style.display = 'inline'; }
  else { yt.style.display = 'none'; }
  const player = document.getElementById('player');
  player.preload = activeVideo.is_uploaded ? 'metadata' : 'none';
  player.src = activeVideo.video_url;
  renderVideoList();
  renderPresetChips();
  resetQueryResults();
  resetImagePicker();
}

function renderPresetChips() {
  const box = document.getElementById('presetChips');
  box.innerHTML = '';
  if (!activeVideo || !activeVideo.queries.length) return;
  const blind = document.getElementById('blindMode').checked;
  activeVideo.queries.slice(0, 12).forEach(q => {
    const btn = document.createElement('button');
    btn.className = 'chip';
    const tag = q.is_spoken ? '🎙' : (q.has_ocr_match ? '🔤' : '👁');
    btn.textContent = blind ? `${q.query}` : `${tag} ${q.query} (${fmtTime(q.t_start)})`;
    btn.title = 'Click to query this place';
    btn.onclick = () => applyPreset(q.query);
    box.appendChild(btn);
  });
  // Add one guaranteed-absent test button
  const absBtn = document.createElement('button');
  absBtn.className = 'chip';
  absBtn.style.borderColor = '#e6c6bf';
  absBtn.textContent = '🚫 Test absent: Machu Picchu';
  absBtn.onclick = () => applyPreset('Machu Picchu');
  box.appendChild(absBtn);
}

function seekTo(sec) {
  const player = document.getElementById('player');
  player.currentTime = Math.max(0, sec);
  player.play().catch(() => {});
}

function resetQueryResults() {
  queryVersion++;
  lastResponse = null;
  document.getElementById('queryStatus').textContent = '';
  document.getElementById('resultsArea').replaceChildren();
}

function georefCheckbox() {
  const model = allModels.find(m => m.mode === 'GEOREF_CONTRASTIVE');
  return Array.from(document.querySelectorAll('#modelsBox input')).find(el => el.value === model?.key);
}

function syncReferenceSelection() {
  const count = selectedReferenceIds.size;
  document.getElementById('selectedImageCount').textContent = `${count} selected`;
  document.getElementById('clearImagesBtn').disabled = count === 0;
  const georef = georefCheckbox();
  if (georef) {
    if (count) georef.checked = true;
    georef.disabled = count > 0;
    updateModelCount();
  }
}

function updateImageControls(schedule = false) {
  const query = document.getElementById('queryInput').value.trim();
  const canChoose = Boolean(activeVideo && query && georefCheckbox());
  const canSearch = canChoose && googleAvailable && query.length <= maxImageQueryLength &&
    document.getElementById('imageSearchEnabled').checked;
  document.getElementById('localPhotos').disabled = !canChoose;
  document.getElementById('findImagesBtn').disabled = !canSearch;
  document.getElementById('manualImagesLink').href =
    'https://www.google.com/search?udm=2&safe=active&q=' + encodeURIComponent(query);
  if (schedule || !canSearch) clearTimeout(imageLookupTimer);
  if (schedule && canSearch) imageLookupTimer = setTimeout(lookupImages, 1200);
}

function resetImagePicker(schedule = false) {
  imageLookupVersion++;
  localPhotoVersion++;
  clearTimeout(imageLookupTimer);
  imageLookupController?.abort();
  imageLookupController = null;
  selectedReferenceIds.clear();
  document.getElementById('imageGrid').replaceChildren();
  document.getElementById('localPhotos').value = '';
  syncReferenceSelection();
  updateImageControls(schedule);
  document.getElementById('imageStatus').textContent = !georefCheckbox() ? 'GeoRef is unavailable.' : '';
}

function removePhotoSource(source) {
  document.querySelectorAll('#imageGrid .image-option').forEach(el => {
    if (el.dataset.source === source) {
      selectedReferenceIds.delete(el.dataset.id);
      el.remove();
    }
  });
  syncReferenceSelection();
}

function showPhotos(images, source, autoSelect = false) {
  if (!Array.isArray(images)) throw new Error('Invalid image results');
  const previous = Array.from(selectedReferenceIds).sort().join(',');
  removePhotoSource(source);
  const grid = document.getElementById('imageGrid');
  const status = document.getElementById('imageStatus');
  for (const image of images) {
    if (typeof image.id !== 'string' || typeof image.title !== 'string' ||
        typeof image.thumbnail !== 'string' || !image.thumbnail.startsWith('data:image/jpeg;base64,')) continue;
    const option = document.createElement('button');
    option.type = 'button';
    option.className = 'image-option';
    option.dataset.id = image.id;
    option.dataset.source = source;
    option.title = image.title;
    if (autoSelect && selectedReferenceIds.size < maxReferenceImages) selectedReferenceIds.add(image.id);
    option.setAttribute('aria-pressed', String(selectedReferenceIds.has(image.id)));
    const thumb = document.createElement('img');
    thumb.src = image.thumbnail;
    thumb.alt = '';
    const caption = document.createElement('span');
    caption.textContent = image.title || 'Reference photo';
    option.append(thumb, caption);
    option.onclick = () => {
      if (selectedReferenceIds.has(image.id)) selectedReferenceIds.delete(image.id);
      else if (selectedReferenceIds.size < maxReferenceImages) selectedReferenceIds.add(image.id);
      else {
        status.textContent = `Choose up to ${maxReferenceImages} reference images.`;
        return;
      }
      option.setAttribute('aria-pressed', String(selectedReferenceIds.has(image.id)));
      syncReferenceSelection();
      resetQueryResults();
      status.textContent = 'Select Locate in Video when ready.';
    };
    grid.appendChild(option);
  }
  syncReferenceSelection();
  if (previous !== Array.from(selectedReferenceIds).sort().join(',')) resetQueryResults();
}

async function lookupImages() {
  const query = document.getElementById('queryInput').value.trim();
  if (!query || query.length > maxImageQueryLength || !activeVideo ||
      !googleAvailable || !document.getElementById('imageSearchEnabled').checked || !georefCheckbox()) return;
  clearTimeout(imageLookupTimer);
  imageLookupController?.abort();
  const controller = new AbortController();
  imageLookupController = controller;
  const revision = ++imageLookupVersion;
  const status = document.getElementById('imageStatus');
  status.textContent = 'Searching Google Images…';
  try {
    const res = await fetch('/api/images', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({query}),
      signal: controller.signal
    });
    const data = await res.json();
    if (revision !== imageLookupVersion) return;
    if (!res.ok) throw new Error(data.error || 'Image search failed');
    showPhotos(data.images, 'google_images');
    status.textContent = data.images.length
      ? `Choose relevant photos (up to ${maxReferenceImages} total).`
      : 'No Google photos found. Local photos and text search are available.';
  } catch (err) {
    if (revision !== imageLookupVersion || err.name === 'AbortError') return;
    status.textContent = 'Image search error: ' + err.message;
  } finally {
    if (imageLookupController === controller) imageLookupController = null;
  }
}

function readPhoto(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result.split(',', 2)[1]);
    reader.onerror = () => reject(new Error('Could not read the selected photo.'));
    reader.readAsDataURL(file);
  });
}

async function chooseLocalPhotos(event) {
  const input = event.target;
  const files = Array.from(input.files);
  input.value = '';
  if (!files.length) return;
  const status = document.getElementById('imageStatus');
  if (files.length > maxReferenceImages || files.some(f => f.size > 8 * 1024 * 1024) ||
      files.reduce((total, f) => total + f.size, 0) > 16 * 1024 * 1024) {
    status.textContent = 'Choose up to 8 photos, at most 8 MB each and 16 MB total.';
    return;
  }
  const query = document.getElementById('queryInput').value.trim();
  const revision = ++localPhotoVersion;
  input.disabled = true;
  status.textContent = 'Preparing local photos…';
  try {
    const photos = await Promise.all(files.map(readPhoto));
    if (revision !== localPhotoVersion) return;
    const res = await fetch('/api/references', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({query, photos})
    });
    const data = await res.json();
    if (revision !== localPhotoVersion) return;
    if (!res.ok) throw new Error(data.error || 'Could not load photos');
    showPhotos(data.images, 'local_photos', true);
    status.textContent = 'Local photos added. Select or deselect photos before locating.';
  } catch (err) {
    if (revision === localPhotoVersion) status.textContent = err.message;
  } finally {
    if (revision === localPhotoVersion) updateImageControls();
  }
}

function applyPreset(query) {
  document.getElementById('queryInput').value = query;
  resetQueryResults();
  resetImagePicker(true);
  runQuery();
}

async function runQuery() {
  if (!activeVideo || document.getElementById('runBtn').disabled) return;
  const query = document.getElementById('queryInput').value.trim();
  if (!query) return;
  const selected = Array.from(document.querySelectorAll('#modelsBox input:checked')).map(el => el.value);
  if (!selected.length) { alert('Select at least one model.'); return; }
  const reference_ids = Array.from(selectedReferenceIds);
  const video_id = activeVideo.video_id;
  resetQueryResults();
  const revision = queryVersion;
  const status = document.getElementById('queryStatus');
  status.classList.remove('error');
  status.textContent = 'Searching the video…';
  const t0 = performance.now();
  try {
    const res = await fetch('/api/query', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({ video_id, query, models: selected, reference_ids })
    });
    const data = await res.json();
    if (revision !== queryVersion) return;
    if (!res.ok) throw new Error(data.error || 'Query failed');
    lastResponse = data;
    status.textContent = `Done in ${((performance.now() - t0)/1000).toFixed(2)}s • Click any span or timeline point to jump video.`;
    renderResults(data);
  } catch (err) {
    if (revision !== queryVersion) return;
    status.classList.add('error');
    status.textContent = err.message;
  }
}

function drawTimeline(canvas, r, gt, duration, blind) {
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth || 720, h = 112;
  canvas.width = w * dpr; canvas.height = h * dpr;
  const ctx = canvas.getContext('2d');
  ctx.scale(dpr, dpr);
  ctx.fillStyle = '#f8f9f8';
  ctx.fillRect(0, 0, w, h);

  const padL = 32, padR = 10, padT = 12, padB = 20;
  const plotW = w - padL - padR, plotH = h - padT - padB;
  const xOf = t => padL + (t / Math.max(duration, 1)) * plotW;
  const yOf = p => padT + (1 - Math.max(0, Math.min(1, p))) * plotH;

  // Ground truth highlight
  if (gt && !blind) {
    ctx.fillStyle = 'rgba(56, 211, 159, 0.22)';
    ctx.fillRect(xOf(gt.t_start), padT, Math.max(2, xOf(gt.t_end) - xOf(gt.t_start)), plotH);
  }
  // Predicted span highlights
  (r.spans || []).forEach((sp, i) => {
    ctx.fillStyle = i === 0 ? 'rgba(91, 140, 255, 0.30)' : 'rgba(91, 140, 255, 0.14)';
    ctx.fillRect(xOf(sp.t_start), padT, Math.max(2, xOf(sp.t_end) - xOf(sp.t_start)), plotH);
  });
  if (!r.ranking_only) {
    ctx.strokeStyle = '#ae6700';
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(padL, yOf(r.threshold));
    ctx.lineTo(w - padR, yOf(r.threshold));
    ctx.stroke();
    ctx.setLineDash([]);
  }

  // Probability curve
  ctx.strokeStyle = '#2266ab';
  ctx.lineWidth = 2;
  ctx.beginPath();
  r.times.forEach((t, i) => {
    const x = xOf(t), y = yOf(r.probs[i]);
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  });
  ctx.stroke();

  // GeoCLIP gate weight alpha (subtle purple)
  if (!r.ranking_only && r.alpha && r.alpha.some(v => v > 0.01)) {
    ctx.strokeStyle = 'rgba(115, 77, 171, 0.65)';
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    r.times.forEach((t, i) => {
      const x = xOf(t), y = yOf(r.alpha[i]);
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.stroke();
  }

  // Axis ticks
  ctx.fillStyle = '#53615c';
  ctx.font = '10px sans-serif';
  ctx.fillText('1.0', 4, padT + 4);
  if (!r.ranking_only) ctx.fillText(r.threshold.toFixed(2), 4, yOf(r.threshold) + 3);
  ctx.fillText('0.0', 4, padT + plotH);
  for (let k = 0; k <= 4; k++) {
    const t = (duration * k) / 4;
    ctx.fillText(fmtTime(t), xOf(t) - 10, h - 5);
  }

  canvas.onclick = (ev) => {
    const rect = canvas.getBoundingClientRect();
    const relX = (ev.clientX - rect.left - padL) / plotW;
    if (relX >= 0 && relX <= 1) seekTo(relX * duration);
  };
}

function renderResults(data) {
  const area = document.getElementById('resultsArea');
  area.innerHTML = '';
  const blind = document.getElementById('blindMode').checked;
  if (data.matched_gt && !blind) {
    const gt = data.matched_gt;
    const gtDiv = document.createElement('div');
    gtDiv.className = 'snippet';
    gtDiv.style.borderLeft = '3px solid var(--green)';
    gtDiv.innerHTML = `<strong>Ground-truth chapter:</strong> "${escapeHtml(gt.query)}" @ <a href="#" style="color:var(--green)" onclick="seekTo(${gt.t_start});return false;">${fmtTime(gt.t_start)} – ${fmtTime(gt.t_end)}</a> • Spoken: ${gt.is_spoken ? 'Yes' : 'No'} • OCR: ${gt.has_ocr_match ? 'Yes' : 'No'}`;
    area.appendChild(gtDiv);
  }
  const ordered = [...data.results].sort((a,b) => Number(b.reference_count>0)-Number(a.reference_count>0));
  ordered.forEach(r => {
    const card = document.createElement('div');
    card.className = 'result-card';
    const isRanker = r.ranking_only;
    const verdict = isRanker
      ? '<span class="badge">Ranking only</span>'
      : r.predicted_present
        ? `<span class="badge b-yes">PRESENT (p=${r.presence_prob.toFixed(2)})</span>`
        : `<span class="badge b-no">${r.raw_top_spans.length ? 'REJECTED' : 'NO INTERVAL'} (p=${r.presence_prob.toFixed(2)}, threshold ${r.presence_threshold.toFixed(2)})</span>`;
    let spansHtml = '';
    if (r.spans.length) {
      r.spans.forEach((sp, i) => {
        const iouTxt = (sp.iou_vs_gt !== null && !blind) ? ` • IoU=${sp.iou_vs_gt.toFixed(2)}` : '';
        const detail = isRanker ? iouTxt : ` (conf ${sp.score.toFixed(2)}${iouTxt})`;
        spansHtml += `<button class="span-btn" onclick="seekTo(${sp.t_start})">▶ #${i+1} ${fmtTime(sp.t_start)}–${fmtTime(sp.t_end)}${detail}</button>`;
      });
    } else {
      spansHtml = isRanker ? 'No candidate intervals available.' : 'No interval passed the detection thresholds.';
    }
    const topSp = (r.spans[0] || r.raw_top_spans[0]);
    const evHtml = topSp && (topSp.asr_snippet || topSp.ocr_snippet)
      ? `<div class="snippet">${topSp.asr_snippet ? '<strong>ASR @ peak:</strong> ' + escapeHtml(topSp.asr_snippet) + '<br/>' : ''}${topSp.ocr_snippet ? '<strong>OCR @ peak:</strong> ' + escapeHtml(topSp.ocr_snippet) : ''}</div>`
      : '';
    const sourceLabel = ({google_images: 'Google Images', local_photos: 'Local photos',
      mixed: 'Local photos + Google Images', cached_wikimedia: 'Cached Wikimedia Commons'})[r.reference_source] || 'None';
    card.innerHTML = `
      <div class="row" style="justify-content:space-between;">
        <strong title="${escapeHtml(r.label)}">${escapeHtml(r.mode === 'GEOREF_CONTRASTIVE' ? 'GeoRef · Visual search' : r.mode === 'RANKER_NO_GEO' ? 'Text baseline' : r.label)}</strong>
        ${verdict}
      </div>
      ${isRanker ? `<div class="snippet">${r.mode === 'GEOREF_CONTRASTIVE' ? 'GeoRef' : 'This baseline'} ranks time intervals. It cannot tell whether the target is absent.</div>` : ''}
      <div class="status">Reference images: ${sourceLabel} (${r.reference_count})</div>
      <div style="margin-top:6px;">${spansHtml}</div>
      <canvas class="timeline"></canvas>
      <div class="status">${isRanker ? 'Blue shows relative ranking, not the probability that the target is present.' : `Blue = frame probability · Dashed amber = threshold (${r.threshold.toFixed(2)}) · Purple = GeoCLIP gate`}${data.matched_gt && !blind ? ' · Green = labelled interval' : ''}</div>
      ${evHtml}`;
    area.appendChild(card);
    drawTimeline(card.querySelector('canvas'), r, data.matched_gt, data.duration, blind);
  });
}

document.getElementById('splitFilter').onchange = renderVideoList;
document.getElementById('videoSearch').oninput = renderVideoList;
document.getElementById('runBtn').onclick = runQuery;
document.getElementById('queryInput').onkeydown = e => { if (e.key === 'Enter') runQuery(); };
document.getElementById('queryInput').oninput = () => {
  resetQueryResults();
  resetImagePicker(true);
};
document.getElementById('imageSearchEnabled').onchange = () => {
  imageLookupVersion++;
  imageLookupController?.abort();
  imageLookupController = null;
  if (!document.getElementById('imageSearchEnabled').checked) {
    removePhotoSource('google_images');
    resetQueryResults();
  }
  updateImageControls(true);
};
document.getElementById('findImagesBtn').onclick = lookupImages;
document.getElementById('localPhotos').onchange = chooseLocalPhotos;
document.getElementById('clearImagesBtn').onclick = () => {
  selectedReferenceIds.clear();
  document.querySelectorAll('#imageGrid .image-option').forEach(el => el.setAttribute('aria-pressed', 'false'));
  syncReferenceSelection();
  resetQueryResults();
  document.getElementById('imageStatus').textContent = 'Selection cleared.';
};
document.getElementById('blindMode').onchange = () => {
  renderPresetChips();
  if (lastResponse) renderResults(lastResponse);
};
document.getElementById('uploadBtn').onclick = async () => {
  const f = document.getElementById('mp4Upload').files[0];
  if (!f) { alert('Choose an .mp4 file first.'); return; }
  const st = document.getElementById('uploadStatus');
  document.getElementById('uploadBtn').disabled = true;
  document.getElementById('runBtn').disabled = true;
  st.textContent = `Uploading & extracting ${f.name}…`;
  try {
    const res = await fetch('/api/upload?' + new URLSearchParams({filename: f.name}), {
      method: 'POST', headers: {'Content-Type': 'video/mp4'}, body: f
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || 'Upload failed');
    allVideos.unshift(data.video);
    document.getElementById('splitFilter').value = 'all';
    document.getElementById('videoSearch').value = '';
    selectVideo(data.video.video_id);
    if (document.getElementById('queryInput').value.trim()) resetImagePicker(true);
    document.getElementById('queryInput').focus();
    st.textContent = `Ready: ${data.video.title} (${data.video.num_frames} frames)`;
  } catch (err) {
    st.textContent = 'Upload error: ' + err.message;
  } finally {
    document.getElementById('uploadBtn').disabled = false;
    document.getElementById('runBtn').disabled = false;
  }
};

boot();
</script>
</body>
</html>
"""


def public_video(info: dict[str, Any]) -> dict[str, Any]:
    fields = ("video_id", "title", "split", "duration", "fps", "num_frames",
              "video_url", "youtube_url", "queries", "is_uploaded")
    return {key: info[key] for key in fields if key in info}


def make_handler(engine: DemoEngine) -> type[BaseHTTPRequestHandler]:
    class DemoHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_json(self, payload: dict[str, Any], code: int = 200) -> None:
            try:
                body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode('utf-8')
            except ValueError:
                code = 500
                body = b'{"error":"Invalid numerical result. Re-index the clip and try again."}'
            try:
                self.send_response(code)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("Cross-Origin-Resource-Policy", "same-origin")
                self.end_headers()
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                # The picker may cancel a lookup while the provider finishes.
                pass

        def _allow_request(self, *, write: bool = False) -> bool:
            hosts = self.headers.get_all("Host", [])
            host = hosts[0] if len(hosts) == 1 else ""
            if (
                self.client_address[0] not in ("127.0.0.1", "::1")
                or not re.fullmatch(r"(?:localhost|127\.0\.0\.1)(?::[0-9]{1,5})?", host, re.I)
                or not self.path.startswith("/") or self.path.startswith("//")
            ):
                self._send_json({"error": "Only loopback requests are allowed"}, code=403)
                return False
            port = int(host.split(":", 1)[1]) if ":" in host else 80
            if not 1 <= port <= 65535 or (hasattr(self, "server") and port != self.server.server_port):
                self._send_json({"error": "Invalid Host port"}, code=403)
                return False
            if write and (
                self.headers.get("Origin") not in (None, f"http://{host.lower()}")
                or self.headers.get("Sec-Fetch-Site") not in (None, "same-origin", "none")
            ):
                self._send_json({"error": "Only same-origin requests are allowed"}, code=403)
                return False
            return True

        def _content_length(self) -> int:
            lengths = self.headers.get_all("Content-Length", [])
            if self.headers.get("Transfer-Encoding") or len(lengths) != 1 or not lengths[0].isascii() or not lengths[0].isdigit():
                raise ValueError("Invalid request length")
            length = int(lengths[0])
            if length <= 0:
                raise ValueError("Empty request")
            return length

        def _read_json(self, max_bytes: int = MAX_JSON_BYTES) -> dict[str, Any] | None:
            if self.headers.get_content_type() != "application/json":
                self._send_json({"error": "Expected application/json"}, code=415)
                return None
            try:
                length = self._content_length()
            except ValueError:
                self._send_json({"error": "Invalid JSON request length"}, code=400)
                return None
            if length > max_bytes:
                self._send_json({"error": "JSON request is too large"}, code=413)
                return None
            try:
                raw = self.rfile.read(length)
                if len(raw) != length:
                    raise ValueError("Incomplete JSON request")
                body = json.loads(raw.decode("utf-8"))
                if not isinstance(body, dict):
                    raise ValueError("JSON request must be an object")
                return body
            except (ValueError, RecursionError):
                self._send_json({"error": "Invalid JSON request"}, code=400)
                return None

        def do_GET(self) -> None:
            if not self._allow_request():
                return
            parsed = urlparse(self.path)
            if parsed.path in ("/", "/index.html"):
                body = HTML_PAGE.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if parsed.path == "/api/init":
                vids = sorted(
                    list(engine.videos.values()),
                    key=lambda v: (0 if v["split"] == "test" else 1 if v["split"] == "val" else 2, v["title"]),
                )
                models = [
                    {
                        "key": m["key"],
                        "label": m["label"],
                        "mode": m["mode"],
                        "threshold": m["threshold"],
                        "presence_threshold": m["presence_threshold"],
                    }
                    for m in engine.models.values()
                ]
                self._send_json({"videos": [public_video(v) for v in vids], "models": models,
                                 "device": str(engine.device), "google_images_available": google_images_available()})
                return
            if parsed.path.startswith("/uploads/"):
                name = Path(parsed.path).name
                info = engine.videos.get(Path(name).stem)
                if not info or not info.get('is_uploaded') or parsed.path != info['video_url']:
                    self.send_error(404)
                    return
                path = Path(info['local_mp4'])
                size = path.stat().st_size
                start, end = 0, size - 1
                header = self.headers.get('Range')
                if header:
                    match = re.fullmatch(r'bytes=(\d*)-(\d*)', header)
                    if not match or not any(match.groups()) or any(len(part) > 20 for part in match.groups()):
                        self.send_error(416)
                        return
                    left, right = match.groups()
                    if left:
                        start = int(left)
                        if right:
                            end = min(end, int(right))
                    else:
                        start = max(0, size - int(right))
                    if start > end:
                        self.send_response(416)
                        self.send_header('Content-Range', f'bytes */{size}')
                        self.end_headers()
                        return
                self.send_response(206 if header else 200)
                if header:
                    self.send_header('Content-Range', f'bytes {start}-{end}/{size}')
                self.send_header('Accept-Ranges', 'bytes')
                self.send_header('Content-Type', 'video/mp4')
                self.send_header('Cache-Control', 'private, no-store')
                self.send_header('Cross-Origin-Resource-Policy', 'same-origin')
                remaining = end - start + 1
                self.send_header('Content-Length', str(remaining))
                self.end_headers()
                with path.open('rb') as stream:
                    stream.seek(start)
                    while remaining:
                        chunk = stream.read(min(remaining, 256 * 1024))
                        if not chunk:
                            break
                        try:
                            self.wfile.write(chunk)
                        except (BrokenPipeError, ConnectionResetError):
                            break  # The player cancelled this range to seek elsewhere.
                        remaining -= len(chunk)
                return
            self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            if not self._allow_request(write=True):
                return
            parsed = urlparse(self.path)
            if parsed.path in ("/api/images", "/api/references", "/api/query"):
                body = self._read_json(MAX_PHOTO_JSON_BYTES if parsed.path == "/api/references" else MAX_JSON_BYTES)
                if body is None:
                    return
                try:
                    query = body.get("query")
                    max_length = MAX_IMAGE_QUERY_LENGTH if parsed.path == "/api/images" else MAX_QUERY_LENGTH
                    if not isinstance(query, str) or not query.strip() or len(query) > max_length:
                        raise ValueError(f"Query must contain 1–{max_length} characters")
                    query = query.strip()
                    if parsed.path == "/api/images":
                        self._send_json({"images": search_images(query)})
                        return
                    if parsed.path == "/api/references":
                        self._send_json({"images": local_images(query, body.get("photos"))})
                        return

                    video_id = body.get("video_id")
                    if not isinstance(video_id, str) or not video_id:
                        raise ValueError("A video_id is required")
                    models = body.get("models", [])
                    if not isinstance(models, list) or len(models) > 64 or not all(
                        isinstance(key, str) and key for key in models
                    ):
                        raise ValueError("Models must be a list of model keys")
                    reference_ids = body.get("reference_ids", [])
                    if (
                        not isinstance(reference_ids, list)
                        or len(reference_ids) > MAX_REFERENCE_IMAGES
                        or not all(isinstance(rid, str) and 0 < len(rid) <= 256 for rid in reference_ids)
                        or len(set(reference_ids)) != len(reference_ids)
                    ):
                        raise ValueError(f"Choose up to {MAX_REFERENCE_IMAGES} distinct reference images")
                    for field in ("threshold", "presence_threshold"):
                        value = body.get(field)
                        if value is not None and (
                            type(value) not in (float, int) or not 0 <= value <= 1 or not math.isfinite(value)
                        ):
                            raise ValueError(f"{field} must be between 0 and 1")
                    out = engine.run_query(
                        video_id=video_id,
                        query_text=query,
                        model_keys=models,
                        custom_threshold=body.get("threshold"),
                        custom_pthr=body.get("presence_threshold"),
                        reference_ids=reference_ids,
                    )
                    self._send_json(out)
                except DemoRuntimeError as exc:
                    self._send_json({"error": str(exc)}, code=502)
                except RuntimeError as exc:
                    message = str(exc) if parsed.path == "/api/images" else "Could not complete model inference."
                    self._send_json({"error": message}, code=502)
                except ValueError as exc:
                    self._send_json({"error": str(exc)}, code=400)
                except Exception:
                    self._send_json({"error": "Could not complete the request. Check the indexed video and model files."}, code=500)
                return
            if parsed.path == "/api/upload":
                if self.headers.get_content_type() != "video/mp4":
                    self._send_json({"error": "Expected a raw video/mp4 request body"}, code=415)
                    return
                try:
                    remaining = self._content_length()
                    filename = parse_qs(parsed.query).get("filename", ["clip.mp4"])[0]
                    filename = filename.replace("\\", "/").rsplit("/", 1)[-1]
                    filename = "".join(c for c in filename if c.isprintable())[:240] or "clip.mp4"
                    # The browser sends the File directly. Keep request memory constant
                    # regardless of clip size, and clean up partial uploads on failure.
                    with tempfile.TemporaryDirectory(dir=engine._uploads.name) as temp:
                        staged = Path(temp) / "upload.mp4"
                        with staged.open("wb") as stream:
                            while remaining:
                                chunk = self.rfile.read(min(remaining, 1024 * 1024))
                                if not chunk:
                                    raise ValueError("Upload ended before all video bytes arrived.")
                                stream.write(chunk)
                                remaining -= len(chunk)
                        info = engine.ingest_uploaded_mp4(filename=filename, staged_path=staged)
                    self._send_json({"video": public_video(info)})
                except ValueError as exc:
                    self._send_json({"error": str(exc)}, code=400)
                except Exception:
                    self._send_json({"error": "Could not index the MP4. Check ffmpeg and the pretrained encoder caches."}, code=400)
                return
            self.send_error(HTTPStatus.NOT_FOUND)

    return DemoHandler


def main() -> None:
    parser = argparse.ArgumentParser(description="GeoSpanNet Interactive Web Demo Platform")
    parser.add_argument("--feature-dir", type=Path, default=None, help="Optional cached video features.")
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "default.yaml")
    parser.add_argument("--run-dirs", type=str, default=None, help="Optional comma-separated checkpoint directories.")
    parser.add_argument("--host", choices=["127.0.0.1", "localhost"], default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    engine = DemoEngine(
        feature_dir=args.feature_dir,
        manifest_path=args.manifest,
        run_dirs=[Path(p.strip()) for p in (args.run_dirs or "").split(",") if p.strip()],
        config_path=args.config,
        device_str=args.device,
    )
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(engine))
    print(
        f"[GeoSpanNet Demo] Serving {len(engine.videos)} videos & {len(engine.models)} models "
        f"on http://{args.host}:{args.port} (device={engine.device})",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()