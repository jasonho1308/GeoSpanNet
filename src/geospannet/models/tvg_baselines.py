"""Published Temporal Video Grounding (TVG) baselines on identical frozen features.

Implements fair, apples-to-apples re-implementations of two widely cited TVG architectures
trained on the exact same frozen ViT-B/16 CLIP + ASR + OCR features and splits as GeoSpanNet:

  1. UniVTG (Lin et al., ICCV 2023):
     - UniVTG_CLIP: vision-only CLIP frames + text query fused via joint Transformer encoder
       with anchor-free foreground saliency + 1D boundary offset (l, r) heads + presence head.
     - UniVTG_MM: multimodal UniVTG (+ ASR/OCR frame features & lexical cues, analogous to
       UniVTG+Subtitles on QVHighlights).

  2. MomentDETR_MM (Lei et al., NeurIPS 2021):
     - Joint [V_mm; Q] Transformer encoder + Transformer decoder with K=10 learned moment
       queries predicting (center, width) intervals + foreground logits via Hungarian/optimal
       1D-GIoU + L1 set matching, plus auxiliary frame saliency and video-level presence heads.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from .geospannet_lite import SDPATemporalEncoder, _safe_cosine, masked_video_curve_stats

TVGMode = Literal["UniVTG_CLIP", "UniVTG_MM", "MomentDETR_MM"]
TVG_BASELINE_MODES: set[str] = {"UniVTG_CLIP", "UniVTG_MM", "MomentDETR_MM"}


@dataclass
class TVGBaselineConfig:
    mode: TVGMode = "UniVTG_MM"
    clip_dim: int = 512
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 3
    dec_layers: int = 2
    ffn_dim: int = 256
    dropout: float = 0.25
    modality_dropout: float = 0.25
    max_frames: int = 1200
    num_moment_queries: int = 10


class UniVTGBaseline(nn.Module):
    """UniVTG-style (ICCV 2023) joint Transformer + anchor-free foreground & boundary head."""

    def __init__(self, cfg: TVGBaselineConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.mode = cfg.mode
        self.use_lang = cfg.mode == "UniVTG_MM"

        d = cfg.d_model
        self.vid_proj = nn.Sequential(
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.clip_dim, d),
            nn.LayerNorm(d),
            nn.GELU(),
        )
        self.txt_proj = nn.Sequential(
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.clip_dim, d),
            nn.LayerNorm(d),
            nn.GELU(),
        )
        if self.use_lang:
            self.asr_proj = nn.Sequential(
                nn.Dropout(cfg.dropout),
                nn.Linear(cfg.clip_dim, d),
                nn.LayerNorm(d),
                nn.GELU(),
            )
            self.ocr_proj = nn.Sequential(
                nn.Dropout(cfg.dropout),
                nn.Linear(cfg.clip_dim, d),
                nn.LayerNorm(d),
                nn.GELU(),
            )
            self.curve_proj = nn.Sequential(
                nn.Linear(10, d),
                nn.LayerNorm(d),
                nn.GELU(),
            )
        else:
            self.curve_proj = nn.Sequential(
                nn.Linear(4, d),
                nn.LayerNorm(d),
                nn.GELU(),
            )

        # Token type embeddings: 0 = video frame, 1 = text query
        self.type_emb = nn.Embedding(2, d)
        self.pos_emb = nn.Embedding(cfg.max_frames, d)
        self.encoder = SDPATemporalEncoder(
            num_layers=cfg.n_layers,
            d_model=d,
            n_heads=cfg.n_heads,
            ffn_dim=cfg.ffn_dim,
            dropout=cfg.dropout,
        )

        # UniVTG saliency (foreground) head + residual calibrated similarity
        self.fg_head = nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, d // 2),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(d // 2, 1),
        )
        self.sem_scale = nn.Parameter(torch.tensor(4.0))
        self.sem_bias = nn.Parameter(torch.tensor(-0.8))

        # UniVTG anchor-free 1D boundary offset head: predicts (d_left, d_right) in [0, 1]
        self.boundary_head = nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, d // 2),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(d // 2, 2),
        )
        nn.init.constant_(self.boundary_head[-1].bias, -2.5)

        # Video-level presence head for fair absent-query rejection
        self.presence_head = nn.Sequential(
            nn.Linear(d + 7, 64),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(64, 1),
        )
        nn.init.constant_(self.presence_head[-1].bias, 0.5)

    def count_trainable_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(
        self,
        v_clip: torch.Tensor,
        v_geo: torch.Tensor,
        q_clip: torch.Tensor,
        q_geo: torch.Tensor | None = None,
        q_coords: torch.Tensor | None = None,
        has_geo: torch.Tensor | None = None,
        padding_mask: torch.Tensor | None = None,
        v_asr: torch.Tensor | None = None,
        v_ocr: torch.Tensor | None = None,
        v_audio: torch.Tensor | None = None,
        asr_lex: torch.Tensor | None = None,
        ocr_lex: torch.Tensor | None = None,
        q_osm: torch.Tensor | None = None,
        q_audio: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        bsz, seq_len, _ = v_clip.shape
        device = v_clip.device

        v_clip_n = F.normalize(v_clip, dim=-1)
        q_clip_n = F.normalize(q_clip, dim=-1)
        s_sem = (v_clip_n * q_clip_n.unsqueeze(1)).sum(dim=-1)
        z_sem, c_sem, max_sem, _ = masked_video_curve_stats(s_sem, padding_mask)

        if v_asr is None:
            v_asr = torch.zeros_like(v_clip)
        if v_ocr is None:
            v_ocr = torch.zeros_like(v_clip)
        if asr_lex is None:
            asr_lex = torch.zeros(bsz, seq_len, device=device)
        if ocr_lex is None:
            ocr_lex = torch.zeros(bsz, seq_len, device=device)

        s_asr = _safe_cosine(v_asr, q_clip) if self.use_lang else torch.zeros_like(s_sem)
        s_ocr = _safe_cosine(v_ocr, q_clip) if self.use_lang else torch.zeros_like(s_sem)
        if not self.use_lang:
            asr_lex = torch.zeros_like(s_sem)
            ocr_lex = torch.zeros_like(s_sem)

        if self.training and self.use_lang and self.cfg.modality_dropout > 0.0:
            keep = (torch.rand(bsz, 1, device=device) >= self.cfg.modality_dropout).float()
            v_asr = v_asr * keep.unsqueeze(-1)
            v_ocr = v_ocr * keep.unsqueeze(-1)
            s_asr = s_asr * keep
            s_ocr = s_ocr * keep
            asr_lex = asr_lex * keep
            ocr_lex = ocr_lex * keep

        z_asr, _, max_asr, _ = masked_video_curve_stats(s_asr, padding_mask)
        z_ocr, _, max_ocr, _ = masked_video_curve_stats(s_ocr, padding_mask)

        hv = self.vid_proj(v_clip_n)
        hq = self.txt_proj(q_clip_n)

        if self.use_lang:
            v_asr_n = v_asr / v_asr.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            v_ocr_n = v_ocr / v_ocr.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            curves = torch.stack(
                [s_sem, z_sem, c_sem, max_sem, s_asr, z_asr, asr_lex, s_ocr, z_ocr, ocr_lex],
                dim=-1,
            )
            hv = hv + 0.5 * self.asr_proj(v_asr_n) + 0.5 * self.ocr_proj(v_ocr_n) + self.curve_proj(curves)
        else:
            curves = torch.stack([s_sem, z_sem, c_sem, max_sem], dim=-1)
            hv = hv + self.curve_proj(curves)

        pos_ids = torch.arange(seq_len, device=device).clamp(max=self.cfg.max_frames - 1)
        hv = hv + self.pos_emb(pos_ids).unsqueeze(0) + self.type_emb.weight[0].view(1, 1, -1)
        hq_tok = (hq + self.type_emb.weight[1].view(1, -1)).unsqueeze(1)  # [B, 1, d]

        # Joint [V; Q] self-attention (core UniVTG multimodal fusion)
        seq_in = torch.cat([hv, hq_tok], dim=1)  # [B, T+1, d]
        if padding_mask is not None:
            q_valid = torch.zeros(bsz, 1, dtype=torch.bool, device=device)
            joint_pad = torch.cat([padding_mask, q_valid], dim=1)
        else:
            joint_pad = None
        enc = self.encoder(seq_in, src_key_padding_mask=joint_pad)
        h_vid = enc[:, :seq_len, :]
        h_q = enc[:, seq_len, :]

        # Cross-modal saliency + learned foreground head
        sim_ctx = (F.normalize(h_vid, dim=-1) * F.normalize(h_q, dim=-1).unsqueeze(1)).sum(dim=-1)
        frame_logits = self.fg_head(h_vid).squeeze(-1) + self.sem_scale * sim_ctx + self.sem_bias
        boundary_preds = F.softplus(self.boundary_head(h_vid)).clamp(max=1.0)

        valid_f = torch.ones_like(s_sem) if padding_mask is None else (~padding_mask).float()
        denom = valid_f.sum(dim=-1).clamp_min(1.0)
        mean_sem = (s_sem * valid_f).sum(dim=-1) / denom
        max_asr_lex = (asr_lex * valid_f).max(dim=-1).values
        max_ocr_lex = (ocr_lex * valid_f).max(dim=-1).values
        has_asr_any = (max_asr[:, 0] > 1e-4).float()
        has_ocr_any = (max_ocr[:, 0] > 1e-4).float()
        pooled_vid = (h_vid * valid_f.unsqueeze(-1)).sum(dim=1) / denom.unsqueeze(-1)
        pres_scalar = torch.stack(
            [
                (max_sem[:, 0] - 0.25) * 10.0,
                (mean_sem - 0.20) * 10.0,
                (max_sem[:, 0] - mean_sem - 0.05) * 10.0,
                ((max_asr[:, 0] - 0.75) * 10.0) * has_asr_any,
                max_asr_lex * 2.0,
                ((max_ocr[:, 0] - 0.80) * 10.0) * has_ocr_any,
                max_ocr_lex * 2.0,
            ],
            dim=-1,
        )
        presence_logit = self.presence_head(torch.cat([pooled_vid * h_q, pres_scalar], dim=-1)).squeeze(-1)
        logits = frame_logits - 0.35 * F.softplus(-presence_logit).unsqueeze(1)

        return {
            "logits": logits,
            "boundary_preds": boundary_preds,
            "s_sem": s_sem,
            "s_geo": torch.zeros_like(s_sem),
            "alpha": torch.zeros_like(s_sem),
            "pred_geo": torch.zeros_like(q_clip),
            "intent_logit": torch.zeros(bsz, device=device),
            "presence_logit": presence_logit,
        }


class MomentDETRBaseline(nn.Module):
    """Moment-DETR (NeurIPS 2021) encoder-decoder with K learned moment queries."""

    def __init__(self, cfg: TVGBaselineConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.mode = cfg.mode
        d = cfg.d_model

        self.vid_proj = nn.Sequential(nn.Dropout(cfg.dropout), nn.Linear(cfg.clip_dim, d), nn.LayerNorm(d), nn.GELU())
        self.txt_proj = nn.Sequential(nn.Dropout(cfg.dropout), nn.Linear(cfg.clip_dim, d), nn.LayerNorm(d), nn.GELU())
        self.asr_proj = nn.Sequential(nn.Dropout(cfg.dropout), nn.Linear(cfg.clip_dim, d), nn.LayerNorm(d), nn.GELU())
        self.ocr_proj = nn.Sequential(nn.Dropout(cfg.dropout), nn.Linear(cfg.clip_dim, d), nn.LayerNorm(d), nn.GELU())
        self.curve_proj = nn.Sequential(nn.Linear(10, d), nn.LayerNorm(d), nn.GELU())

        self.type_emb = nn.Embedding(2, d)
        self.pos_emb = nn.Embedding(cfg.max_frames, d)
        self.encoder = SDPATemporalEncoder(
            num_layers=cfg.n_layers,
            d_model=d,
            n_heads=cfg.n_heads,
            ffn_dim=cfg.ffn_dim,
            dropout=cfg.dropout,
        )

        # Learned moment queries + standard TransformerDecoder
        self.moment_queries = nn.Embedding(cfg.num_moment_queries, d)
        dec_layer = nn.TransformerDecoderLayer(
            d_model=d,
            nhead=cfg.n_heads,
            dim_feedforward=cfg.ffn_dim,
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=cfg.dec_layers)
        self.span_head = nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, d),
            nn.GELU(),
            nn.Linear(d, 2),  # (center, width) in (0, 1)
        )
        self.cls_head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1))
        # Auxiliary frame saliency head (Moment-DETR highlight / saliency head -> also gives tAP)
        self.saliency_head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1))
        self.presence_head = nn.Sequential(
            nn.Linear(d + 7, 64),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(64, 1),
        )
        nn.init.constant_(self.presence_head[-1].bias, 0.5)

    def count_trainable_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(
        self,
        v_clip: torch.Tensor,
        v_geo: torch.Tensor,
        q_clip: torch.Tensor,
        q_geo: torch.Tensor | None = None,
        q_coords: torch.Tensor | None = None,
        has_geo: torch.Tensor | None = None,
        padding_mask: torch.Tensor | None = None,
        v_asr: torch.Tensor | None = None,
        v_ocr: torch.Tensor | None = None,
        v_audio: torch.Tensor | None = None,
        asr_lex: torch.Tensor | None = None,
        ocr_lex: torch.Tensor | None = None,
        q_osm: torch.Tensor | None = None,
        q_audio: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        bsz, seq_len, _ = v_clip.shape
        device = v_clip.device

        v_clip_n = F.normalize(v_clip, dim=-1)
        q_clip_n = F.normalize(q_clip, dim=-1)
        s_sem = (v_clip_n * q_clip_n.unsqueeze(1)).sum(dim=-1)
        z_sem, c_sem, max_sem, _ = masked_video_curve_stats(s_sem, padding_mask)

        if v_asr is None:
            v_asr = torch.zeros_like(v_clip)
        if v_ocr is None:
            v_ocr = torch.zeros_like(v_clip)
        if asr_lex is None:
            asr_lex = torch.zeros(bsz, seq_len, device=device)
        if ocr_lex is None:
            ocr_lex = torch.zeros(bsz, seq_len, device=device)

        s_asr = _safe_cosine(v_asr, q_clip)
        s_ocr = _safe_cosine(v_ocr, q_clip)
        if self.training and self.cfg.modality_dropout > 0.0:
            keep = (torch.rand(bsz, 1, device=device) >= self.cfg.modality_dropout).float()
            v_asr = v_asr * keep.unsqueeze(-1)
            v_ocr = v_ocr * keep.unsqueeze(-1)
            s_asr = s_asr * keep
            s_ocr = s_ocr * keep
            asr_lex = asr_lex * keep
            ocr_lex = ocr_lex * keep

        z_asr, _, max_asr, _ = masked_video_curve_stats(s_asr, padding_mask)
        z_ocr, _, max_ocr, _ = masked_video_curve_stats(s_ocr, padding_mask)

        v_asr_n = v_asr / v_asr.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        v_ocr_n = v_ocr / v_ocr.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        curves = torch.stack(
            [s_sem, z_sem, c_sem, max_sem, s_asr, z_asr, asr_lex, s_ocr, z_ocr, ocr_lex],
            dim=-1,
        )
        hv = self.vid_proj(v_clip_n) + 0.5 * self.asr_proj(v_asr_n) + 0.5 * self.ocr_proj(v_ocr_n) + self.curve_proj(curves)
        hq = self.txt_proj(q_clip_n)

        pos_ids = torch.arange(seq_len, device=device).clamp(max=self.cfg.max_frames - 1)
        hv = hv + self.pos_emb(pos_ids).unsqueeze(0) + self.type_emb.weight[0].view(1, 1, -1)
        hq_tok = (hq + self.type_emb.weight[1].view(1, -1)).unsqueeze(1)

        seq_in = torch.cat([hv, hq_tok], dim=1)
        if padding_mask is not None:
            joint_pad = torch.cat([padding_mask, torch.zeros(bsz, 1, dtype=torch.bool, device=device)], dim=1)
        else:
            joint_pad = None
        memory = self.encoder(seq_in, src_key_padding_mask=joint_pad)
        h_vid = memory[:, :seq_len, :]
        h_q = memory[:, seq_len, :]

        # Decode K moment queries attending over joint [V; Q] memory
        tgt = self.moment_queries.weight.unsqueeze(0).expand(bsz, -1, -1)
        dec_out = self.decoder(tgt=tgt, memory=memory, memory_key_padding_mask=joint_pad)
        cw = torch.sigmoid(self.span_head(dec_out))  # [B, K, 2] -> (center, width)
        center, width = cw[..., 0], cw[..., 1].clamp(min=0.01, max=1.0)
        start = (center - 0.5 * width).clamp(0.0, 1.0)
        end = (center + 0.5 * width).clamp(0.0, 1.0)
        moment_spans = torch.stack([start, end], dim=-1)  # [B, K, 2] in [0, 1]
        moment_logits = self.cls_head(dec_out).squeeze(-1)  # [B, K]

        # Auxiliary frame saliency logits
        saliency_logits = self.saliency_head(h_vid).squeeze(-1)

        valid_f = torch.ones_like(s_sem) if padding_mask is None else (~padding_mask).float()
        denom = valid_f.sum(dim=-1).clamp_min(1.0)
        mean_sem = (s_sem * valid_f).sum(dim=-1) / denom
        max_asr_lex = (asr_lex * valid_f).max(dim=-1).values
        max_ocr_lex = (ocr_lex * valid_f).max(dim=-1).values
        has_asr_any = (max_asr[:, 0] > 1e-4).float()
        has_ocr_any = (max_ocr[:, 0] > 1e-4).float()
        pooled_vid = (h_vid * valid_f.unsqueeze(-1)).sum(dim=1) / denom.unsqueeze(-1)
        pres_scalar = torch.stack(
            [
                (max_sem[:, 0] - 0.25) * 10.0,
                (mean_sem - 0.20) * 10.0,
                (max_sem[:, 0] - mean_sem - 0.05) * 10.0,
                ((max_asr[:, 0] - 0.75) * 10.0) * has_asr_any,
                max_asr_lex * 2.0,
                ((max_ocr[:, 0] - 0.80) * 10.0) * has_ocr_any,
                max_ocr_lex * 2.0,
            ],
            dim=-1,
        )
        presence_logit = self.presence_head(torch.cat([pooled_vid * h_q, pres_scalar], dim=-1)).squeeze(-1)
        logits = saliency_logits - 0.35 * F.softplus(-presence_logit).unsqueeze(1)

        return {
            "logits": logits,
            "moment_spans": moment_spans,
            "moment_logits": moment_logits,
            "s_sem": s_sem,
            "s_geo": torch.zeros_like(s_sem),
            "alpha": torch.zeros_like(s_sem),
            "pred_geo": torch.zeros_like(q_clip),
            "intent_logit": torch.zeros(bsz, device=device),
            "presence_logit": presence_logit,
        }


def build_tvg_baseline(cfg: TVGBaselineConfig) -> nn.Module:
    if cfg.mode in ("UniVTG_CLIP", "UniVTG_MM"):
        return UniVTGBaseline(cfg)
    if cfg.mode == "MomentDETR_MM":
        return MomentDETRBaseline(cfg)
    raise ValueError(f"Unknown TVG baseline mode: {cfg.mode}")
