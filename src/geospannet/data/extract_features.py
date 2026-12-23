"""Extract and cache multimodal features for Full GeoSpanNet.

Modalities supported (all frozen pretrained encoders):
  1. Visual Semantics: CLIP ViT-B/16 (0.5 FPS -> [T, 512])
  2. Geographic Vision & Location: GeoCLIP ViT-L/14 + LocationEncoder ([T, 512], [512])
  3. OSM Place-Type Semantics: CLIP text embedding of Nominatim category+type ([512])
  4. In-Video ASR (free from Chapter-Llama): windowed CLIP text embedding ([T, 512]) + per-frame text
  5. Sparse Frame OCR (--with-ocr): EasyOCR every N-th frame -> windowed CLIP embedding ([T, 512]) + text
  6. Ambient Audio (--with-audio): CLAP (laion/larger_clap_general) 4s windows ([T, 512]) + query audio text

Storing per-frame representations (rather than positive-only scalar curves) ensures
absent-location negative queries compute genuine, non-leaking multimodal similarities.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import re
import shutil
import subprocess
import tempfile
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

STOPWORDS = {
    "the", "and", "for", "with", "from", "into", "onto", "near", "around", "tour",
    "walk", "walking", "visit", "visiting", "vlog", "day", "part", "trip", "guide",
    "best", "things", "top", "must", "see", "view", "views", "starts", "welcome",
}


def tokenize_place_words(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9]{3,}", text.lower())
    return {w for w in words if w not in STOPWORDS and not w.isdigit()}


def lexical_overlap_score(query_tokens: set[str], frame_text: str) -> float:
    if not query_tokens or not frame_text:
        return 0.0
    text_low = frame_text.lower()
    hits = sum(1 for tok in query_tokens if tok in text_low)
    return float(hits) / float(len(query_tokens))


def download_hf_video(hf_repo: str, video_id: str, dest_path: Path) -> Path:
    """Stream a single .mp4 from a Hugging Face dataset repo into dest_path."""
    if "qvhighlights" in hf_repo.lower():
        url = f"https://huggingface.co/datasets/{hf_repo}/resolve/main/{video_id[0].lower()}/{video_id}.mp4"
    else:
        url = f"https://huggingface.co/datasets/{hf_repo}/resolve/main/videos/{video_id[:2]}/{video_id}.mp4"
    req = urllib.request.Request(url, headers={"User-Agent": "GeoSpanNet-HKU-ELEC4542/0.1"})
    with urllib.request.urlopen(req, timeout=180) as resp, dest_path.open("wb") as fout:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            fout.write(chunk)
    return dest_path


def download_ytdlp_video(video_id: str, dest_path: Path) -> Path:
    """Download a 360p/worst mp4 from YouTube via yt-dlp as fallback for non-HF videos."""
    cmd = [
        "yt-dlp",
        "--no-playlist",
        "--quiet",
        "--no-warnings",
        "-f",
        "worst[ext=mp4][height>=240]/worst[ext=mp4]/18",
        "-o",
        str(dest_path),
        f"https://www.youtube.com/watch?v={video_id}",
    ]
    subprocess.run(cmd, check=True, timeout=180)
    if not dest_path.exists() or dest_path.stat().st_size < 10_000:
        raise RuntimeError(f"yt-dlp produced missing/empty file for {video_id}")
    return dest_path


def select_device(requested: str = "auto") -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def extract_frames_ffmpeg(video_path: Path, out_dir: Path, fps: float = 0.5) -> list[Path]:
    """Decode evenly spaced JPEG frames using system ffmpeg."""
    out_dir.mkdir(parents=True, exist_ok=True)
    pattern = str(out_dir / "frame_%06d.jpg")
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-threads",
        "1",
        "-i",
        str(video_path),
        "-vf",
        f"fps={fps}",
        "-q:v",
        "3",
        pattern,
    ]
    subprocess.run(cmd, check=True)
    return sorted(out_dir.glob("frame_*.jpg"))


def extract_audio_pcm(video_path: Path, sample_rate: int = 48000) -> np.ndarray | None:
    """Decode mono float32 audio waveform directly via ffmpeg pipe."""
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(video_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-f",
        "f32le",
        "pipe:1",
    ]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0 or not proc.stdout:
        return None
    return np.frombuffer(proc.stdout, dtype=np.float32)


def build_asr_frame_texts(
    asr_dict: dict[str, Any] | None,
    num_frames: int,
    fps: float,
    half_window_sec: float = 6.0,
) -> list[str]:
    """Pool Chapter-Llama Whisper ASR segments into per-frame text windows."""
    if not asr_dict or not asr_dict.get("text"):
        return [""] * num_frames
    texts = asr_dict.get("text", [])
    starts = asr_dict.get("start", [])
    ends = asr_dict.get("end", [])
    segs = [
        (float(s), float(e), str(t).strip())
        for s, e, t in zip(starts, ends, texts)
        if str(t).strip()
    ]
    out: list[str] = []
    for idx in range(num_frames):
        t = float(idx) / float(fps)
        w_lo, w_hi = t - half_window_sec, t + half_window_sec
        chunk = [txt for s, e, txt in segs if e >= w_lo and s <= w_hi]
        out.append(" ".join(chunk)[:240].strip())
    return out


def extract_sparse_ocr_texts(
    frame_paths: list[Path],
    ocr_reader: Any,
    stride: int = 2,
) -> list[str]:
    """Run EasyOCR every `stride` frames and pool across +-stride neighbors."""
    n = len(frame_paths)
    raw_hits: list[str] = [""] * n
    for idx in range(0, n, max(1, stride)):
        try:
            res = ocr_reader.readtext(str(frame_paths[idx]), detail=0, paragraph=True)
            txt = " ".join(str(x).strip() for x in res if str(x).strip())[:180]
            raw_hits[idx] = txt
        except Exception:
            raw_hits[idx] = ""
    pooled: list[str] = []
    for idx in range(n):
        lo = max(0, idx - stride)
        hi = min(n, idx + stride + 1)
        uniq: list[str] = []
        for s in raw_hits[lo:hi]:
            if s and s not in uniq:
                uniq.append(s)
        pooled.append(" ".join(uniq)[:200].strip())
    return pooled


@torch.inference_mode()
def encode_clip_texts_dedup(
    texts: list[str],
    clip_model: Any,
    clip_tokenizer: Any,
    device: torch.device,
    dim: int,
    batch_size: int = 128,
) -> torch.Tensor:
    """Encode a per-frame list of strings with frozen CLIP text encoder (empty -> 0)."""
    out = torch.zeros(len(texts), dim, dtype=torch.float32)
    unique_non_empty = sorted({t for t in texts if t})
    if not unique_non_empty:
        return out
    emb_by_text: dict[str, torch.Tensor] = {}
    for idx in range(0, len(unique_non_empty), batch_size):
        chunk = unique_non_empty[idx : idx + batch_size]
        tokens = clip_tokenizer(chunk).to(device)
        feats = F.normalize(clip_model.encode_text(tokens).float(), dim=-1).cpu()
        for txt, vec in zip(chunk, feats):
            emb_by_text[txt] = vec
    for i, txt in enumerate(texts):
        if txt in emb_by_text:
            out[i] = emb_by_text[txt]
    return out


@torch.inference_mode()
def encode_clap_audio(
    video_path: Path,
    num_frames: int,
    fps: float,
    clap_model: Any,
    clap_processor: Any,
    device: torch.device,
    window_sec: float = 4.0,
    batch_size: int = 32,
) -> torch.Tensor:
    """Extract 4s audio windows per frame timestamp and encode with CLAP."""
    sr = 48000
    wav = extract_audio_pcm(video_path, sample_rate=sr)
    audio_dim = int(clap_model.config.projection_dim)
    if wav is None or len(wav) < sr // 4:
        return torch.zeros(num_frames, audio_dim, dtype=torch.float32)

    win_samples = int(window_sec * sr)
    half = win_samples // 2
    clips: list[np.ndarray] = []
    for idx in range(num_frames):
        center = int((float(idx) / float(fps)) * sr)
        lo = max(0, center - half)
        hi = min(len(wav), center + half)
        seg = wav[lo:hi]
        if len(seg) < win_samples:
            seg = np.pad(seg, (0, win_samples - len(seg)))
        clips.append(seg)

    feats: list[torch.Tensor] = []
    for idx in range(0, len(clips), batch_size):
        batch_wavs = clips[idx : idx + batch_size]
        inputs = clap_processor(audio=batch_wavs, sampling_rate=sr, return_tensors="pt", padding=True)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        a_emb = clap_model.get_audio_features(**inputs)
        if hasattr(a_emb, "pooler_output"):
            a_emb = a_emb.pooler_output
        a_emb = F.normalize(a_emb.float(), dim=-1).cpu()
        feats.append(a_emb)
    return torch.cat(feats, dim=0)


@torch.inference_mode()
def encode_video_and_queries(
    video_record: dict[str, Any],
    video_path: Path,
    clip_model: Any,
    clip_preprocess: Any,
    clip_tokenizer: Any,
    geoclip_model: Any,
    device: torch.device,
    fps: float = 0.5,
    batch_size: int = 32,
    ocr_reader: Any | None = None,
    ocr_stride: int = 2,
    clap_model: Any | None = None,
    clap_processor: Any | None = None,
    pre_decoded_frames: list[Path] | None = None,
) -> dict[str, Any]:
    """Compute and bundle all frozen multimodal embeddings for one video and its queries."""
    amp_ctx = (
        torch.amp.autocast("cuda", dtype=torch.float16)
        if device.type == "cuda"
        else contextlib.nullcontext()
    )
    with tempfile.TemporaryDirectory() as tmp:
        frame_paths = (
            pre_decoded_frames
            if pre_decoded_frames is not None
            else extract_frames_ffmpeg(video_path, Path(tmp), fps=fps)
        )
        if not frame_paths:
            raise RuntimeError(f"No frames decoded from {video_path}")

        clip_feats: list[torch.Tensor] = []
        geo_feats: list[torch.Tensor] = []
        for idx in range(0, len(frame_paths), batch_size):
            batch_paths = frame_paths[idx : idx + batch_size]
            imgs = [Image.open(p).convert("RGB") for p in batch_paths]

            clip_batch = torch.stack([clip_preprocess(im) for im in imgs]).to(device, non_blocking=True)
            geo_pixels = geoclip_model.image_encoder.image_processor(
                images=imgs, return_tensors="pt"
            )["pixel_values"].to(device, non_blocking=True)
            with amp_ctx:
                v_c = F.normalize(clip_model.encode_image(clip_batch).float(), dim=-1)
                v_g = F.normalize(geoclip_model.image_encoder(geo_pixels).float(), dim=-1)
            clip_feats.append(v_c.cpu())
            geo_feats.append(v_g.cpu())

        v_clip = torch.cat(clip_feats, dim=0)  # [T, 512]
        v_geo = torch.cat(geo_feats, dim=0)    # [T, 512]
        num_frames = v_clip.shape[0]
        clip_dim = v_clip.shape[-1]

        asr_texts = build_asr_frame_texts(video_record.get("asr"), num_frames=num_frames, fps=fps)
        v_asr = encode_clip_texts_dedup(asr_texts, clip_model, clip_tokenizer, device, dim=clip_dim)

        if ocr_reader is not None:
            ocr_texts = extract_sparse_ocr_texts(frame_paths, ocr_reader=ocr_reader, stride=ocr_stride)
            v_ocr = encode_clip_texts_dedup(ocr_texts, clip_model, clip_tokenizer, device, dim=clip_dim)
        else:
            ocr_texts = [""] * num_frames
            v_ocr = torch.zeros(num_frames, clip_dim, dtype=torch.float32)

    if clap_model is not None and clap_processor is not None:
        v_audio = encode_clap_audio(
            video_path=video_path,
            num_frames=num_frames,
            fps=fps,
            clap_model=clap_model,
            clap_processor=clap_processor,
            device=device,
        )
        audio_dim = v_audio.shape[-1]
    else:
        audio_dim = 512
        v_audio = torch.zeros(num_frames, audio_dim, dtype=torch.float32)

    ts = np.arange(num_frames, dtype=np.float32) / float(fps)
    queries_out: list[dict[str, Any]] = []
    for span in video_record["spans"]:
        q_text = str(span["query"])
        tokens = clip_tokenizer([q_text]).to(device)
        q_clip = F.normalize(clip_model.encode_text(tokens).float(), dim=-1).squeeze(0).cpu()

        geo_info = span.get("geo")
        if geo_info is not None:
            coords = torch.tensor(
                [[geo_info["lat"], geo_info["lon"]]], dtype=torch.float32, device=device
            )
            q_geo = F.normalize(geoclip_model.location_encoder(coords).float(), dim=-1).squeeze(0).cpu()
            q_coords = coords.squeeze(0).cpu()
            has_geo = True
            osm_desc = str(geo_info.get("osm_desc", "")).strip()
            if not osm_desc:
                cat = str(geo_info.get("category", "")).replace("_", " ").strip()
                typ = str(geo_info.get("type", "")).replace("_", " ").strip()
                osm_desc = " ".join(x for x in (cat, typ) if x and x != "yes").strip()
            if osm_desc:
                osm_tok = clip_tokenizer([f"a photo of a {osm_desc}"]).to(device)
                q_osm = F.normalize(clip_model.encode_text(osm_tok).float(), dim=-1).squeeze(0).cpu()
            else:
                q_osm = torch.zeros(clip_dim, dtype=torch.float32)
        else:
            q_geo = torch.zeros(v_geo.shape[-1], dtype=torch.float32)
            q_coords = torch.zeros(2, dtype=torch.float32)
            q_osm = torch.zeros(clip_dim, dtype=torch.float32)
            osm_desc = ""
            has_geo = False

        if clap_model is not None and clap_processor is not None:
            audio_prompt = f"ambient sound at {q_text} {osm_desc}".strip()
            a_in = clap_processor(text=[audio_prompt], return_tensors="pt", padding=True)
            a_in = {k: v.to(device) for k, v in a_in.items()}
            q_aud = clap_model.get_text_features(**a_in)
            if hasattr(q_aud, "pooler_output"):
                q_aud = q_aud.pooler_output
            q_audio = F.normalize(q_aud.float(), dim=-1).squeeze(0).cpu()
        else:
            q_audio = torch.zeros(audio_dim, dtype=torch.float32)

        q_toks = tokenize_place_words(q_text)
        t_s, t_e = float(span["t_start"]), float(span["t_end"])
        span_mask = (ts >= max(0.0, t_s - 12.0)) & (ts <= t_e + 12.0)
        is_spoken = any(
            lexical_overlap_score(q_toks, asr_texts[i]) >= 0.5
            for i in np.where(span_mask)[0]
        )
        has_ocr_match = any(
            lexical_overlap_score(q_toks, ocr_texts[i]) >= 0.5
            for i in np.where(span_mask)[0]
        )

        gt_spans_val = span.get("gt_spans")
        q_rec_out = {
            "query": q_text,
            "t_start": t_s,
            "t_end": t_e,
            "has_geo": has_geo,
        }
        if gt_spans_val:
            q_rec_out["gt_spans"] = [[float(a), float(b)] for a, b in gt_spans_val]
        queries_out.append(
            {
                **q_rec_out,
                "osm_desc": osm_desc,
                "is_spoken": bool(is_spoken),
                "has_ocr_match": bool(has_ocr_match),
                "q_clip": q_clip,
                "q_geo": q_geo,
                "q_osm": q_osm,
                "q_audio": q_audio,
                "q_coords": q_coords,
            }
        )

    return {
        "video_id": video_record["video_id"],
        "split": video_record.get("split", "train"),
        "duration": float(video_record["duration"]),
        "fps": float(fps),
        "v_clip": v_clip.half(),
        "v_geo": v_geo.half(),
        "v_asr": v_asr.half(),
        "v_ocr": v_ocr.half(),
        "v_audio": v_audio.half(),
        "asr_texts": asr_texts,
        "ocr_texts": ocr_texts,
        "queries": queries_out,
    }


def summarize_pilot_signal(feature_dir: Path) -> dict[str, Any]:
    """Compute Go/No-Go training-free in-span vs out-of-span cosine separation."""
    clip_deltas, geo_deltas, osm_deltas, asr_deltas, ocr_deltas, aud_deltas = [], [], [], [], [], []
    spoken_cnt, ocr_cnt, total_geo = 0, 0, 0

    for path in sorted(feature_dir.glob("*.pt")):
        b = torch.load(path, map_location="cpu", weights_only=True)
        v_c = b["v_clip"].float()
        v_g = b["v_geo"].float()
        v_asr = b.get("v_asr", torch.zeros_like(v_c)).float()
        v_ocr = b.get("v_ocr", torch.zeros_like(v_c)).float()
        v_aud = b.get("v_audio", torch.zeros_like(v_c)).float()
        fps = float(b["fps"])
        ts = torch.arange(v_c.shape[0], dtype=torch.float32) / fps
        for q in b["queries"]:
            if not q.get("has_geo", False):
                continue
            mask = (ts >= float(q["t_start"])) & (ts <= float(q["t_end"]))
            if mask.sum() == 0 or (~mask).sum() == 0:
                continue
            total_geo += 1
            if q.get("is_spoken"):
                spoken_cnt += 1
            if q.get("has_ocr_match"):
                ocr_cnt += 1
            sc = v_c @ q["q_clip"].float()
            sg = v_g @ q["q_geo"].float()
            clip_deltas.append(float(sc[mask].mean() - sc[~mask].mean()))
            geo_deltas.append(float(sg[mask].mean() - sg[~mask].mean()))
            if "q_osm" in q and q["q_osm"].abs().sum() > 0:
                so = v_c @ q["q_osm"].float()
                osm_deltas.append(float(so[mask].mean() - so[~mask].mean()))
            if v_asr.abs().sum() > 0:
                sa = v_asr @ q["q_clip"].float()
                asr_deltas.append(float(sa[mask].mean() - sa[~mask].mean()))
            if v_ocr.abs().sum() > 0:
                sr = v_ocr @ q["q_clip"].float()
                ocr_deltas.append(float(sr[mask].mean() - sr[~mask].mean()))
            if "q_audio" in q and v_aud.abs().sum() > 0 and q["q_audio"].abs().sum() > 0:
                su = v_aud @ q["q_audio"].float()
                aud_deltas.append(float(su[mask].mean() - su[~mask].mean()))

    if total_geo == 0:
        return {"n_geo_queries": 0}
    return {
        "n_geo_queries": total_geo,
        "spoken_pct": round(spoken_cnt / total_geo, 4),
        "ocr_match_pct": round(ocr_cnt / total_geo, 4),
        "clip_delta": round(float(np.mean(clip_deltas)), 4),
        "geoclip_delta": round(float(np.mean(geo_deltas)), 4),
        "osm_delta": round(float(np.mean(osm_deltas)), 4) if osm_deltas else 0.0,
        "asr_delta": round(float(np.mean(asr_deltas)), 4) if asr_deltas else 0.0,
        "ocr_delta": round(float(np.mean(ocr_deltas)), 4) if ocr_deltas else 0.0,
        "audio_delta": round(float(np.mean(aud_deltas)), 4) if aud_deltas else 0.0,
    }


def main() -> None:
    from geospannet.paths import add_path_args, resolve_paths

    parser = argparse.ArgumentParser(description="Precompute frozen multimodal tensors for Full GeoSpanNet.")
    add_path_args(parser)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--video-dir", type=Path, default=None)
    parser.add_argument("--hf-repo", type=str, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--fps", type=float, default=0.5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--clip-arch", default="ViT-B-16")
    parser.add_argument("--clip-pretrained", default="openai")
    parser.add_argument("--with-ocr", action="store_true", help="Enable sparse EasyOCR sign/text extraction.")
    parser.add_argument("--ocr-stride", type=int, default=2)
    parser.add_argument("--with-audio", action="store_true", help="Enable CLAP ambient audio embeddings.")
    parser.add_argument("--yt-dlp", action="store_true", help="Allow yt-dlp YouTube fallback when HF mp4 is unavailable.")
    parser.add_argument("--max-videos", type=int, default=0, help="0 = all videos in manifest.")
    parser.add_argument("--shard-index", type=int, default=0, help="0-based worker shard index for parallel extraction.")
    parser.add_argument("--num-shards", type=int, default=1, help="Total number of parallel extraction shards.")
    args = parser.parse_args()

    if args.num_shards < 1 or not (0 <= args.shard_index < args.num_shards):
        raise SystemExit(f"Invalid shard config: shard_index={args.shard_index}, num_shards={args.num_shards}")

    resolved = resolve_paths(
        profile=args.profile,
        paths_config=args.paths_config,
        overrides={
            "manifest": args.manifest,
            "video_dir": args.video_dir,
            "feature_dir": args.out_dir,
        },
    )
    args.manifest = resolved.manifest
    from geospannet.data.manifest import load_manifest
    manifest = load_manifest(args.manifest)
    args.video_dir = resolved.video_dir
    args.out_dir = resolved.feature_dir

    if args.video_dir is None and not args.hf_repo and not args.yt_dlp:
        raise SystemExit("Provide --video-dir, --hf-repo, and/or --yt-dlp.")

    import open_clip
    from geoclip import GeoCLIP

    device = select_device(args.device)
    print(f"Using device: {device} | ocr={args.with_ocr} | audio={args.with_audio}", flush=True)
    clip_model, _, clip_preprocess = open_clip.create_model_and_transforms(
        args.clip_arch, pretrained=args.clip_pretrained, device=device
    )
    clip_model.eval()
    clip_tokenizer = open_clip.get_tokenizer(args.clip_arch)

    geoclip_model = GeoCLIP().to(device)
    geoclip_model.eval()

    ocr_reader = None
    if args.with_ocr:
        import easyocr
        ocr_reader = easyocr.Reader(["en"], gpu=(device.type == "cuda"), verbose=False)

    clap_model, clap_processor = None, None
    if args.with_audio:
        from transformers import ClapModel, ClapProcessor
        clap_processor = ClapProcessor.from_pretrained("laion/larger_clap_general")
        clap_model = ClapModel.from_pretrained("laion/larger_clap_general").to(device)
        clap_model.eval()

    if args.max_videos > 0:
        manifest = manifest[: args.max_videos]
    if args.num_shards > 1:
        manifest = [rec for i, rec in enumerate(manifest) if i % args.num_shards == args.shard_index]
        print(
            f"Shard {args.shard_index + 1}/{args.num_shards}: assigned {len(manifest)} videos",
            flush=True,
        )
    args.out_dir.mkdir(parents=True, exist_ok=True)

    from concurrent.futures import ThreadPoolExecutor

    done = 0
    failed: list[str] = []
    pending: list[tuple[int, dict[str, Any]]] = []
    for idx, rec in enumerate(manifest, start=1):
        vid = rec["video_id"]
        out_file = args.out_dir / f"{vid}.pt"
        if out_file.exists():
            done += 1
            continue
        pending.append((idx, rec))

    def _fetch_remote(vid_id: str, tmp_dir: Path) -> Path:
        dest = tmp_dir / f"{vid_id}.mp4"
        if args.hf_repo:
            try:
                return download_hf_video(args.hf_repo, vid_id, dest)
            except Exception:
                dest.unlink(missing_ok=True)
                if not args.yt_dlp:
                    raise
        if args.yt_dlp:
            return download_ytdlp_video(vid_id, dest)
        raise RuntimeError(f"No remote source succeeded for {vid_id}")

    def _fetch_and_prepare(vid_id: str, tmp_dir: Path) -> tuple[Path, Path | None, list[Path] | None]:
        local_p = (args.video_dir / f"{vid_id}.mp4") if args.video_dir else None
        if local_p is not None and local_p.exists():
            vid_path = local_p
            is_temp_mp4 = False
        else:
            vid_path = _fetch_remote(vid_id, tmp_dir)
            is_temp_mp4 = True
        frames_dir = tmp_dir / f"frames_{vid_id}"
        try:
            frames = extract_frames_ffmpeg(vid_path, frames_dir, fps=args.fps)
        except Exception:
            shutil.rmtree(frames_dir, ignore_errors=True)
            if is_temp_mp4:
                vid_path.unlink(missing_ok=True)
            raise
        # If audio is disabled, free the temporary mp4 immediately after frame decode
        if is_temp_mp4 and not args.with_audio:
            vid_path.unlink(missing_ok=True)
        return (vid_path if (not is_temp_mp4 or args.with_audio) else frames_dir), frames_dir, frames

    shard_tag = f"S{args.shard_index + 1}/{args.num_shards} " if args.num_shards > 1 else ""
    dl_workers = 1 if args.num_shards > 1 else 2
    with tempfile.TemporaryDirectory() as prefetch_root, ThreadPoolExecutor(max_workers=dl_workers) as dl_pool:
        prefetch_dir = Path(prefetch_root)
        prefetch_futs: dict[str, Any] = {}

        def _queue_prefetch(pos: int) -> None:
            if pos >= len(pending):
                return
            _, nxt_rec = pending[pos]
            nxt_vid = nxt_rec["video_id"]
            local_p = (args.video_dir / f"{nxt_vid}.mp4") if args.video_dir else None
            has_source = (local_p is not None and local_p.exists()) or bool(args.hf_repo or args.yt_dlp)
            if has_source and nxt_vid not in prefetch_futs:
                prefetch_futs[nxt_vid] = dl_pool.submit(_fetch_and_prepare, nxt_vid, prefetch_dir)

        # Kick off prefetch (download + ffmpeg decode) ahead of GPU extraction
        for k in range(dl_workers):
            _queue_prefetch(k)

        for pos, (idx, rec) in enumerate(pending):
            _queue_prefetch(pos + dl_workers)
            vid = rec["video_id"]
            out_file = args.out_dir / f"{vid}.pt"
            local_path = (args.video_dir / f"{vid}.mp4") if args.video_dir else None
            dl_path: Path | None = None
            frames_dir: Path | None = None
            pre_frames: list[Path] | None = None
            try:
                if vid in prefetch_futs:
                    video_to_read, frames_dir, pre_frames = prefetch_futs.pop(vid).result()
                    if local_path is None or video_to_read != local_path:
                        dl_path = video_to_read
                elif local_path is not None and local_path.exists():
                    video_to_read = local_path
                elif args.hf_repo or args.yt_dlp:
                    dl_path = _fetch_remote(vid, prefetch_dir)
                    video_to_read = dl_path
                else:
                    continue

                bundle = encode_video_and_queries(
                    video_record=rec,
                    video_path=video_to_read,
                    clip_model=clip_model,
                    clip_preprocess=clip_preprocess,
                    clip_tokenizer=clip_tokenizer,
                    geoclip_model=geoclip_model,
                    device=device,
                    fps=args.fps,
                    batch_size=args.batch_size,
                    ocr_reader=ocr_reader,
                    ocr_stride=args.ocr_stride,
                    clap_model=clap_model,
                    clap_processor=clap_processor,
                    pre_decoded_frames=pre_frames,
                )
                tmp_file = out_file.with_suffix(".pt.tmp")
                torch.save(bundle, tmp_file)
                tmp_file.replace(out_file)
                done += 1
                print(
                    f"[{shard_tag}{idx}/{len(manifest)}] Cached {vid}: T={bundle['v_clip'].shape[0]} frames -> {out_file}",
                    flush=True,
                )
            except Exception as exc:
                failed.append(f"{vid}: {exc}")
                print(f"[{shard_tag}{idx}/{len(manifest)}] FAILED {vid}: {exc}", flush=True)
            finally:
                if frames_dir is not None:
                    shutil.rmtree(frames_dir, ignore_errors=True)
                if dl_path is not None and dl_path.is_file():
                    dl_path.unlink(missing_ok=True)

    print(f"[{shard_tag}Done] Finished feature extraction: {done} cached videos in {args.out_dir} (failed={len(failed)})", flush=True)
    if failed:
        raise SystemExit(f"Extraction failed for {len(failed)} videos; see errors above.")
    if args.num_shards == 1:
        diag = summarize_pilot_signal(args.out_dir)
        print(f"Multimodal cosine diagnostics: {json.dumps(diag)}", flush=True)


if __name__ == "__main__":
    main()