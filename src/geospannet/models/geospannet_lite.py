"""Full GeoSpanNet architecture (backwards-compatible with GeoSpanNetLite).

Combines:
  1. Multi-modal calibrated similarity curves (CLIP visual-semantic, GeoCLIP geographic,
     OSM place-type semantics, ASR speech, Sparse Frame OCR, and CLAP ambient audio).
  2. Valid Multi-Token Cross-Attention over the 3-token query bank [q_clip, q_geo, q_osm]
     (non-degenerate softmax across distinct semantic/geographic/OSM tokens) + low-rank
     query-conditioned visual interaction.
  3. Learned 4-stream reliability gate (Semantic / Geo+OSM / Language / Audio) trained
     with Modality Dropout so the model generalizes to unspoken & no-OCR B-roll.
  4. 2-layer Temporal Transformer with calibrated residual similarity skip + explicit
     video-level Presence Gate (-softplus(-presence_logit)) to suppress absent-query FPR.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from .geo_encoder import MultiScaleFourierLocationEncoder, NeuralTextToGeoEncoder

ModelMode = Literal[
    "B1_asr_ocr",
    "B2_clip",
    "B3_geoclip",
    "B4_fixed",
    "M1_semantic",
    "M2_geo_concat",
    "M3_gated",
    "M3_text2geo",
    "M4_no_geo",
    "M4_multimodal",
    "M4_text2geo",
    "M5_full_audio",
]


@dataclass
class GeoSpanNetConfig:
    mode: ModelMode = "M4_multimodal"
    clip_dim: int = 512
    geo_dim: int = 512
    audio_dim: int = 512
    proj_dim: int = 32
    d_model: int = 96
    n_heads: int = 4
    n_layers: int = 2
    ffn_dim: int = 192
    dropout: float = 0.25
    modality_dropout: float = 0.20
    max_frames: int = 1200
    use_learned_coord_encoder: bool = False
    text2geo_hidden_dim: int = 0
    text2geo_blocks: int = 2
    use_boundary_head: bool = False


def masked_video_curve_stats(
    score: torch.Tensor,
    padding_mask: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute per-video masked z-score, mean-centered curve, max, and std."""
    valid = torch.ones_like(score, dtype=torch.bool) if padding_mask is None else ~padding_mask
    valid_f = valid.float()
    denom = valid_f.sum(dim=-1, keepdim=True).clamp_min(1.0)
    mean = (score * valid_f).sum(dim=-1, keepdim=True) / denom
    centered = (score - mean) * valid_f
    var = ((centered ** 2) * valid_f).sum(dim=-1, keepdim=True) / denom
    std = var.clamp_min(1e-6).sqrt()
    z = (centered / std.clamp_min(1e-2)).clamp(-5.0, 5.0) * valid_f

    masked_for_max = score.masked_fill(~valid, -1e4)
    max_val = masked_for_max.max(dim=-1, keepdim=True).values
    max_val = torch.where(valid.any(dim=-1, keepdim=True), max_val, torch.zeros_like(max_val))
    return z, centered, max_val.expand_as(score), std.expand_as(score)


def _safe_cosine(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Cosine similarity [B, T] between a:[B,T,D] and b:[B,D], returning 0 for zero vectors."""
    a_norm = a.norm(dim=-1, keepdim=True)
    b_norm = b.norm(dim=-1, keepdim=True)
    a_u = a / a_norm.clamp_min(1e-6)
    b_u = b / b_norm.clamp_min(1e-6)
    sim = (a_u * b_u.unsqueeze(1)).sum(dim=-1)
    valid = (a_norm.squeeze(-1) > 1e-5) & (b_norm > 1e-5)
    return sim * valid.float()


class SDPATemporalBlock(nn.Module):
    """Pre-LN Transformer block using fused scaled_dot_product_attention (fast on MPS/CUDA/CPU)."""

    def __init__(self, d_model: int, n_heads: int, ffn_dim: int, dropout: float) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.dropout = dropout
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.drop1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor | None = None) -> torch.Tensor:
        bsz, seq_len, d_model = x.shape
        h = self.norm1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        attn_out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=self.dropout if self.training else 0.0
        )
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, d_model)
        x = x + self.drop1(self.out_proj(attn_out))
        x = x + self.ffn(self.norm2(x))
        return x


class SDPATemporalEncoder(nn.Module):
    def __init__(self, num_layers: int, d_model: int, n_heads: int, ffn_dim: int, dropout: float) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [SDPATemporalBlock(d_model, n_heads, ffn_dim, dropout) for _ in range(num_layers)]
        )

    def forward(self, x: torch.Tensor, src_key_padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        attn_mask = None
        if src_key_padding_mask is not None:
            # Bool mask where True = attend, False = masked out; ensure no all-False row
            valid = ~src_key_padding_mask
            attn_mask = valid.unsqueeze(1).unsqueeze(2)  # [B, 1, 1, T]
        for layer in self.layers:
            x = layer(x, attn_mask=attn_mask)
        return x


class GeoSpanNetLite(nn.Module):
    """Full multimodal GeoSpanNet (keeps GeoSpanNetLite name for compatibility)."""

    def __init__(self, cfg: GeoSpanNetConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.mode = cfg.mode

        t2g_hidden = int(cfg.text2geo_hidden_dim) if int(cfg.text2geo_hidden_dim) > 0 else max(cfg.d_model, 64)
        self.text_to_geo = NeuralTextToGeoEncoder(
            text_dim=cfg.clip_dim,
            geo_dim=cfg.geo_dim,
            hidden_dim=t2g_hidden,
            num_blocks=int(cfg.text2geo_blocks),
        )
        self.coord_encoder = (
            MultiScaleFourierLocationEncoder(out_dim=cfg.geo_dim)
            if cfg.use_learned_coord_encoder
            else None
        )

        # Learnable calibrated similarity skip parameters
        self.sem_z_scale = nn.Parameter(torch.tensor(1.0))
        self.sem_raw_scale = nn.Parameter(torch.tensor(6.0))
        self.geo_z_scale = nn.Parameter(torch.tensor(0.9))
        self.geo_raw_scale = nn.Parameter(torch.tensor(3.5))
        self.osm_z_scale = nn.Parameter(torch.tensor(0.4))
        self.lang_scale = nn.Parameter(torch.tensor(2.0))
        self.lex_scale = nn.Parameter(torch.tensor(3.0))
        self.audio_scale = nn.Parameter(torch.tensor(0.6))
        self.logit_bias = nn.Parameter(torch.tensor(-0.8))
        self.res_scale = nn.Parameter(torch.tensor(0.25))

        # Low-rank projections from frozen embeddings -> proj_dim
        p = cfg.proj_dim
        self.clip_vis_proj = nn.Sequential(nn.Dropout(cfg.dropout), nn.Linear(cfg.clip_dim, p), nn.LayerNorm(p), nn.GELU())
        self.clip_txt_proj = nn.Sequential(nn.Dropout(cfg.dropout), nn.Linear(cfg.clip_dim, p), nn.LayerNorm(p), nn.GELU())
        self.geo_vis_proj = nn.Sequential(nn.Dropout(cfg.dropout), nn.Linear(cfg.geo_dim, p), nn.LayerNorm(p), nn.GELU())
        self.geo_qry_proj = nn.Sequential(nn.Dropout(cfg.dropout), nn.Linear(cfg.geo_dim, p), nn.LayerNorm(p), nn.GELU())
        self.osm_qry_proj = nn.Sequential(nn.Dropout(cfg.dropout), nn.Linear(cfg.clip_dim, p), nn.LayerNorm(p), nn.GELU())

        # Valid Multi-Token Cross-Attention: video frames attend over 3 query tokens [q_clip, q_geo, q_osm]
        self.query_cross_attn = nn.MultiheadAttention(
            embed_dim=p, num_heads=4, dropout=cfg.dropout, batch_first=True
        )
        self.query_cross_norm = nn.LayerNorm(p)

        # Modality stream encoders -> d_model
        self.sem_interact = nn.Sequential(
            nn.Linear(3 * p + 5, cfg.d_model), nn.LayerNorm(cfg.d_model), nn.GELU(), nn.Dropout(cfg.dropout)
        )
        self.geo_interact = nn.Sequential(
            nn.Linear(4 * p + 10, cfg.d_model), nn.LayerNorm(cfg.d_model), nn.GELU(), nn.Dropout(cfg.dropout)
        )
        self.lang_interact = nn.Sequential(
            nn.Linear(12, cfg.d_model), nn.LayerNorm(cfg.d_model), nn.GELU(), nn.Dropout(cfg.dropout)
        )
        self.audio_interact = nn.Sequential(
            nn.Linear(5, cfg.d_model), nn.LayerNorm(cfg.d_model), nn.GELU(), nn.Dropout(cfg.dropout)
        )

        # 4-stream reliability gate (Semantic, Geo+OSM, Language, Audio)
        self.stream_gate = nn.Sequential(
            nn.Linear(2 * cfg.d_model + 22, cfg.d_model),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.d_model, 4),
        )
        with torch.no_grad():
            self.stream_gate[-1].bias.copy_(torch.tensor([0.7, -0.3, 0.2, -0.8]))

        self.concat_fuse = nn.Sequential(
            nn.Linear(2 * cfg.d_model, cfg.d_model), nn.LayerNorm(cfg.d_model), nn.GELU()
        )

        # Video-level presence head (well-scaled semantic + language + audio cues;
        # excludes noisy raw/predicted geo similarities that overfit presence)
        self.presence_head = nn.Sequential(
            nn.Linear(8, 32),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(32, 1),
        )
        nn.init.constant_(self.presence_head[-1].bias, 0.5)

        self.pos_emb = nn.Embedding(cfg.max_frames, cfg.d_model)
        self.temporal_encoder = SDPATemporalEncoder(
            num_layers=cfg.n_layers,
            d_model=cfg.d_model,
            n_heads=cfg.n_heads,
            ffn_dim=cfg.ffn_dim,
            dropout=cfg.dropout,
        )

        self.seg_head = nn.Sequential(
            nn.LayerNorm(cfg.d_model),
            nn.Linear(cfg.d_model, cfg.d_model // 2),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.d_model // 2, 1),
        )
        nn.init.zeros_(self.seg_head[-1].weight)
        nn.init.zeros_(self.seg_head[-1].bias)

        self.boundary_head: nn.Module | None = None
        if cfg.use_boundary_head:
            self.boundary_head = nn.Sequential(
                nn.LayerNorm(cfg.d_model),
                nn.Linear(cfg.d_model, cfg.d_model // 2),
                nn.GELU(),
                nn.Dropout(cfg.dropout),
                nn.Linear(cfg.d_model // 2, 2),
            )
            nn.init.constant_(self.boundary_head[-1].bias, -2.5)

    def count_trainable_params(self) -> int:
        if self.mode in ("B1_asr_ocr", "B2_clip", "B3_geoclip", "B4_fixed"):
            return 0
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def _resolve_geo_query(
        self,
        q_clip: torch.Tensor,
        q_geo: torch.Tensor | None,
        q_coords: torch.Tensor | None,
        has_geo: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        pred_geo, intent_logit = self.text_to_geo(q_clip)
        if self.mode in ("M3_text2geo", "M4_text2geo"):
            return pred_geo, pred_geo, intent_logit
        if q_geo is None:
            if self.coord_encoder is not None and q_coords is not None:
                q_geo = self.coord_encoder(q_coords)
            else:
                q_geo = pred_geo
        q_geo_norm = F.normalize(q_geo, dim=-1) * has_geo.unsqueeze(-1).float()
        return q_geo_norm, pred_geo, intent_logit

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
        has_geo = torch.ones(bsz, device=device) if has_geo is None else has_geo.float()

        q_geo_resolved, pred_geo, intent_logit = self._resolve_geo_query(
            q_clip=q_clip, q_geo=q_geo, q_coords=q_coords, has_geo=has_geo
        )
        if q_osm is None:
            q_osm = torch.zeros_like(q_clip)
        if q_audio is None:
            q_audio = torch.zeros(bsz, self.cfg.audio_dim, device=device)
        if v_asr is None:
            v_asr = torch.zeros_like(v_clip)
        if v_ocr is None:
            v_ocr = torch.zeros_like(v_clip)
        if v_audio is None:
            v_audio = torch.zeros(bsz, seq_len, self.cfg.audio_dim, device=device)
        if asr_lex is None:
            asr_lex = torch.zeros(bsz, seq_len, device=device)
        if ocr_lex is None:
            ocr_lex = torch.zeros(bsz, seq_len, device=device)

        v_clip_n = F.normalize(v_clip, dim=-1)
        q_clip_n = F.normalize(q_clip, dim=-1)
        s_sem = (v_clip_n * q_clip_n.unsqueeze(1)).sum(dim=-1)

        v_geo_n = F.normalize(v_geo, dim=-1)
        s_geo = (v_geo_n * q_geo_resolved.unsqueeze(1)).sum(dim=-1)
        s_osm = _safe_cosine(v_clip, q_osm) * has_geo.unsqueeze(1)

        use_lang_mode = self.mode in ("B1_asr_ocr", "M4_no_geo", "M4_multimodal", "M4_text2geo", "M5_full_audio")
        use_aud_mode = self.mode == "M5_full_audio"
        if use_lang_mode:
            s_asr = _safe_cosine(v_asr, q_clip)
            s_ocr = _safe_cosine(v_ocr, q_clip)
        else:
            s_asr = torch.zeros_like(s_sem)
            s_ocr = torch.zeros_like(s_sem)
            asr_lex = torch.zeros_like(s_sem)
            ocr_lex = torch.zeros_like(s_sem)
        s_audio = _safe_cosine(v_audio, q_audio) if use_aud_mode else torch.zeros_like(s_sem)

        if self.training and self.cfg.modality_dropout > 0.0:
            p_drop = self.cfg.modality_dropout
            # Joint language dropout simulates Unspoken+NoOCR B-roll: half zeroed
            # (missing transcript/OCR), half mismatched across batch (unrelated speech/text).
            keep_lang_joint = (torch.rand(bsz, 1, device=device) >= p_drop).float()
            p_indep = min(0.20, p_drop * 0.5)
            keep_asr = keep_lang_joint * (torch.rand(bsz, 1, device=device) >= p_indep).float()
            keep_ocr = keep_lang_joint * (torch.rand(bsz, 1, device=device) >= p_indep).float()
            keep_aud = (torch.rand(bsz, 1, device=device) >= p_drop).float()
            if bsz > 1:
                use_distractor = ((1.0 - keep_lang_joint) * (torch.rand(bsz, 1, device=device) < 0.5).float()).bool()
                s_asr_shuf = torch.roll(s_asr, shifts=1, dims=0)
                s_ocr_shuf = torch.roll(s_ocr, shifts=1, dims=0)
                s_asr = torch.where(use_distractor, s_asr_shuf, s_asr * keep_asr)
                s_ocr = torch.where(use_distractor, s_ocr_shuf, s_ocr * keep_ocr)
            else:
                s_asr = s_asr * keep_asr
                s_ocr = s_ocr * keep_ocr
            asr_lex = asr_lex * keep_asr
            ocr_lex = ocr_lex * keep_ocr
            s_audio = s_audio * keep_aud

        z_sem, c_sem, max_sem, std_sem = masked_video_curve_stats(s_sem, padding_mask)
        z_geo, c_geo, max_geo, std_geo = masked_video_curve_stats(s_geo, padding_mask)
        z_osm, c_osm, max_osm, std_osm = masked_video_curve_stats(s_osm, padding_mask)
        z_asr, c_asr, max_asr, std_asr = masked_video_curve_stats(s_asr, padding_mask)
        z_ocr, c_ocr, max_ocr, std_ocr = masked_video_curve_stats(s_ocr, padding_mask)
        z_aud, c_aud, max_aud, std_aud = masked_video_curve_stats(s_audio, padding_mask)

        if self.mode not in ("M3_text2geo", "M4_text2geo"):
            gf = has_geo.unsqueeze(1)
            z_geo, c_geo, max_geo, std_geo = z_geo * gf, c_geo * gf, max_geo * gf, std_geo * gf
            z_osm, c_osm, max_osm, std_osm = z_osm * gf, c_osm * gf, max_osm * gf, std_osm * gf

        valid_f = torch.ones_like(s_sem) if padding_mask is None else (~padding_mask).float()
        denom = valid_f.sum(dim=-1).clamp_min(1.0)
        mean_sem = (s_sem * valid_f).sum(dim=-1) / denom
        max_asr_lex = (asr_lex * valid_f).max(dim=-1).values
        max_ocr_lex = (ocr_lex * valid_f).max(dim=-1).values

        use_lang_pres = 1.0 if self.mode in ("B1_asr_ocr", "M4_no_geo", "M4_multimodal", "M4_text2geo", "M5_full_audio") else 0.0
        use_aud_pres = 1.0 if self.mode == "M5_full_audio" else 0.0
        has_asr_any = (max_asr[:, 0] > 1e-4).float()
        has_ocr_any = (max_ocr[:, 0] > 1e-4).float()
        pres_feats = torch.stack(
            [
                (max_sem[:, 0] - 0.25) * 10.0,
                (mean_sem - 0.20) * 10.0,
                (max_sem[:, 0] - mean_sem - 0.05) * 10.0,
                ((max_asr[:, 0] - 0.75) * 10.0) * has_asr_any * use_lang_pres,
                (max_asr_lex * 2.0) * use_lang_pres,
                ((max_ocr[:, 0] - 0.80) * 10.0) * has_ocr_any * use_lang_pres,
                (max_ocr_lex * 2.0) * use_lang_pres,
                (max_aud[:, 0] * 4.0) * use_aud_pres,
            ],
            dim=-1,
        )
        presence_logit = self.presence_head(pres_feats).squeeze(-1)

        # Training-free baselines (0 trained params); use peak frame logit as fair presence score
        def _masked_peak(x: torch.Tensor) -> torch.Tensor:
            if padding_mask is None:
                return x.max(dim=-1).values
            return x.masked_fill(padding_mask, -1e4).max(dim=-1).values

        if self.mode == "B1_asr_ocr":
            lang_score = 4.0 * (asr_lex + ocr_lex) + 0.5 * (z_asr + z_ocr) - 0.8
            return {
                "logits": lang_score,
                "s_sem": s_sem,
                "s_geo": s_geo,
                "alpha": torch.zeros_like(s_sem),
                "pred_geo": pred_geo,
                "intent_logit": intent_logit,
                "presence_logit": _masked_peak(lang_score),
            }
        if self.mode == "B2_clip":
            pres_penalty = torch.clamp(max_sem - 0.25, max=0.0) * 20.0
            logits = z_sem + 6.0 * (s_sem - 0.24) + pres_penalty - 0.5
            return {
                "logits": logits,
                "s_sem": s_sem,
                "s_geo": s_geo,
                "alpha": torch.zeros_like(s_sem),
                "pred_geo": pred_geo,
                "intent_logit": intent_logit,
                "presence_logit": _masked_peak(logits),
            }
        if self.mode == "B3_geoclip":
            pres_penalty = torch.clamp(max_geo - 0.25, max=0.0) * 15.0
            logits = z_geo + 4.0 * (s_geo - 0.24) + pres_penalty - 0.5
            return {
                "logits": logits,
                "s_sem": s_sem,
                "s_geo": s_geo,
                "alpha": torch.ones_like(s_geo),
                "pred_geo": pred_geo,
                "intent_logit": intent_logit,
                "presence_logit": _masked_peak(logits),
            }
        if self.mode == "B4_fixed":
            gate = 0.4 * has_geo.unsqueeze(1)
            sem_base = z_sem + 6.0 * (s_sem - 0.24)
            geo_base = z_geo + 4.0 * (s_geo - 0.24) + 0.4 * z_osm
            pres_penalty = torch.clamp(max_sem - 0.25, max=0.0) * 20.0
            logits = (1.0 - gate) * sem_base + gate * geo_base + pres_penalty - 0.5
            return {
                "logits": logits,
                "s_sem": s_sem,
                "s_geo": s_geo,
                "alpha": gate.expand_as(s_sem),
                "pred_geo": pred_geo,
                "intent_logit": intent_logit,
                "presence_logit": _masked_peak(logits),
            }

        sem_curve = torch.stack([s_sem, z_sem, c_sem, max_sem, std_sem], dim=-1)
        geo_curve = torch.stack([s_geo, z_geo, c_geo, max_geo, std_geo, s_osm, z_osm, c_osm, max_osm, std_osm], dim=-1)
        lang_curve = torch.stack(
            [s_asr, z_asr, max_asr, asr_lex, s_ocr, z_ocr, max_ocr, ocr_lex, c_asr, c_ocr, std_asr, std_ocr],
            dim=-1,
        )
        aud_curve = torch.stack([s_audio, z_aud, c_aud, max_aud, std_aud], dim=-1)

        hv_sem = self.clip_vis_proj(v_clip_n)
        hq_sem = self.clip_txt_proj(q_clip_n)
        h_sem = self.sem_interact(
            torch.cat([hv_sem, hq_sem.unsqueeze(1).expand_as(hv_sem), hv_sem * hq_sem.unsqueeze(1), sem_curve], dim=-1)
        )

        base_sem = self.sem_z_scale * z_sem + self.sem_raw_scale * (s_sem - 0.24)
        base_geo = self.geo_z_scale * z_geo + self.geo_raw_scale * (s_geo - 0.24) + self.osm_z_scale * z_osm
        base_lang = self.lang_scale * (0.5 * z_asr + 0.5 * z_ocr) + self.lex_scale * (asr_lex + ocr_lex)
        base_aud = self.audio_scale * z_aud

        if self.mode == "M1_semantic":
            h_fused = h_sem
            alpha = torch.zeros_like(s_sem)
            base_logit = base_sem + self.logit_bias
        else:
            if self.mode == "M4_no_geo":
                h_geo = torch.zeros_like(h_sem)
                geo_curve_gate = torch.zeros_like(geo_curve[:, :, :5])
                s_osm_gate = torch.zeros_like(s_osm)
            else:
                hv_geo = self.geo_vis_proj(v_geo_n)
                hq_geo = self.geo_qry_proj(q_geo_resolved)
                q_osm_n = q_osm / q_osm.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                hq_osm = self.osm_qry_proj(q_osm_n)
                q_bank = torch.stack([hq_sem, hq_geo, hq_osm], dim=1)  # [B, 3, p]
                cross_ctx, _ = self.query_cross_attn(hv_geo, q_bank, q_bank, need_weights=False)
                cross_ctx = self.query_cross_norm(hv_geo + cross_ctx)
                h_geo = self.geo_interact(
                    torch.cat(
                        [hv_geo, hq_geo.unsqueeze(1).expand_as(hv_geo), hv_geo * hq_geo.unsqueeze(1), cross_ctx, geo_curve],
                        dim=-1,
                    )
                )
                geo_curve_gate = geo_curve[:, :, :5]
                s_osm_gate = s_osm

            if self.mode == "M2_geo_concat":
                h_fused = self.concat_fuse(torch.cat([h_sem, h_geo], dim=-1))
                alpha = 0.5 * has_geo.unsqueeze(1).expand_as(s_sem)
                base_logit = (1.0 - alpha) * base_sem + alpha * base_geo + self.logit_bias
            else:
                h_lang = self.lang_interact(lang_curve)
                h_aud = self.audio_interact(aud_curve)
                intent_prob = (
                    torch.zeros_like(has_geo)
                    if self.mode == "M4_no_geo"
                    else (
                        torch.sigmoid(intent_logit)
                        if self.mode in ("M3_text2geo", "M4_text2geo")
                        else has_geo
                    )
                )

                max_asr_lex_t = max_asr_lex.unsqueeze(1).expand(bsz, seq_len)
                max_ocr_lex_t = max_ocr_lex.unsqueeze(1).expand(bsz, seq_len)
                gate_in = torch.cat(
                    [
                        h_sem,
                        h_geo,
                        sem_curve,
                        geo_curve_gate,
                        torch.stack(
                            [
                                s_osm_gate,
                                s_asr,
                                asr_lex,
                                s_ocr,
                                ocr_lex,
                                s_audio,
                                z_aud,
                                max_asr,
                                max_asr_lex_t,
                                max_ocr,
                                max_ocr_lex_t,
                            ],
                            dim=-1,
                        ),
                        intent_prob.view(bsz, 1, 1).expand(bsz, seq_len, 1),
                    ],
                    dim=-1,
                )
                gate_logits = self.stream_gate(gate_in)

                if self.mode == "M4_no_geo":
                    allow_geo = torch.zeros((bsz, seq_len), dtype=torch.bool, device=device)
                else:
                    allow_geo = (intent_prob.unsqueeze(1) > 0.05).expand(bsz, seq_len)
                allow_lang = torch.full(
                    (bsz, seq_len),
                    self.mode in ("M4_no_geo", "M4_multimodal", "M4_text2geo", "M5_full_audio"),
                    device=device,
                )
                allow_aud = torch.full((bsz, seq_len), self.mode == "M5_full_audio", device=device)
                mask_4 = torch.stack(
                    [torch.ones((bsz, seq_len), dtype=torch.bool, device=device), allow_geo, allow_lang, allow_aud],
                    dim=-1,
                )
                weights = torch.softmax(gate_logits.masked_fill(~mask_4, -1e4), dim=-1)
                w_sem, w_geo, w_lang, w_aud = weights.unbind(dim=-1)
                alpha = w_geo

                h_fused = (
                    w_sem.unsqueeze(-1) * h_sem
                    + w_geo.unsqueeze(-1) * h_geo
                    + w_lang.unsqueeze(-1) * h_lang
                    + w_aud.unsqueeze(-1) * h_aud
                )
                base_logit = (
                    w_sem * base_sem
                    + w_geo * base_geo
                    + w_lang * base_lang
                    + w_aud * base_aud
                    + self.logit_bias
                )

        pos_ids = torch.arange(seq_len, device=device).clamp(max=self.cfg.max_frames - 1)
        x = h_fused + self.pos_emb(pos_ids).unsqueeze(0)
        x = self.temporal_encoder(x, src_key_padding_mask=padding_mask)

        delta_logit = self.seg_head(x).squeeze(-1)
        frame_logits = base_logit + self.res_scale * delta_logit
        # Mild differentiable presence coupling (hard video-level rejection is decoupled via presence_threshold)
        logits = frame_logits - 0.35 * F.softplus(-presence_logit).unsqueeze(1)

        out: dict[str, torch.Tensor] = {
            "logits": logits,
            "s_sem": s_sem,
            "s_geo": s_geo,
            "alpha": alpha,
            "pred_geo": pred_geo,
            "intent_logit": intent_logit,
            "presence_logit": presence_logit,
        }
        if self.boundary_head is not None:
            out["boundary_preds"] = F.softplus(self.boundary_head(x)).clamp(max=1.0)
        return out


GeoSpanNet = GeoSpanNetLite


def focal_bce_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    valid_mask: torch.Tensor,
    alpha: float = 0.75,
    gamma: float = 2.0,
) -> torch.Tensor:
    """Masked binary focal loss for imbalanced temporal location segments."""
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    probs = torch.sigmoid(logits)
    pt = probs * targets + (1.0 - probs) * (1.0 - targets)
    alpha_t = alpha * targets + (1.0 - alpha) * (1.0 - targets)
    focal = alpha_t * ((1.0 - pt) ** gamma) * bce
    valid = valid_mask.float()
    return (focal * valid).sum() / valid.sum().clamp_min(1.0)


def soft_dice_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    valid_mask: torch.Tensor,
    eps: float = 1.0,
) -> torch.Tensor:
    """Per-sample 1D soft Dice loss over positive queries (directly optimizes span overlap)."""
    probs = torch.sigmoid(logits) * valid_mask.float()
    tgt = targets * valid_mask.float()
    pos_sample = tgt.sum(dim=-1) > 0.5
    if not pos_sample.any():
        return torch.zeros((), device=logits.device)
    p = probs[pos_sample]
    t = tgt[pos_sample]
    inter = (p * t).sum(dim=-1)
    denom = p.sum(dim=-1) + t.sum(dim=-1) + eps
    return (1.0 - (2.0 * inter + eps) / denom).mean()


def _targets_to_norm_bounds(
    targets: torch.Tensor,
    valid_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Derive normalized [start, end] in [0, 1] and valid lengths from binary frame targets."""
    bsz, seq_len = targets.shape
    device = targets.device
    lengths = valid_mask.float().sum(dim=-1).clamp_min(1.0)  # [B]
    idx = torch.arange(seq_len, device=device, dtype=torch.float32).unsqueeze(0).expand(bsz, seq_len)
    pos = (targets > 0.5) & valid_mask
    has_pos = pos.any(dim=-1)
    start_idx = torch.where(pos, idx, torch.full_like(idx, float(seq_len))).min(dim=-1).values
    end_idx = torch.where(pos, idx + 1.0, torch.zeros_like(idx)).max(dim=-1).values
    s_norm = (start_idx / lengths).clamp(0.0, 1.0)
    e_norm = (end_idx / lengths).clamp(0.0, 1.0)
    return s_norm, e_norm, has_pos


def boundary_giou_l1_loss(
    boundary_preds: torch.Tensor,
    targets: torch.Tensor,
    valid_mask: torch.Tensor,
    giou_weight: float = 1.0,
    l1_weight: float = 2.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Anchor-free 1D-GIoU + Smooth-L1 loss on per-frame (d_left, d_right) boundary offsets."""
    bsz, seq_len, _ = boundary_preds.shape
    device = boundary_preds.device
    pos_mask = (targets > 0.5) & valid_mask
    if not pos_mask.any():
        z = torch.zeros((), device=device)
        return z, z

    lengths = valid_mask.float().sum(dim=-1, keepdim=True).clamp_min(1.0)  # [B, 1]
    s_gt, e_gt, _ = _targets_to_norm_bounds(targets, valid_mask)  # [B], [B]
    frame_pos = (torch.arange(seq_len, device=device, dtype=torch.float32).unsqueeze(0) + 0.5) / lengths

    gt_l = (frame_pos - s_gt.unsqueeze(1)).clamp(min=0.0)
    gt_r = (e_gt.unsqueeze(1) - frame_pos).clamp(min=0.0)
    pred_l = boundary_preds[..., 0]
    pred_r = boundary_preds[..., 1]

    # Predicted & GT spans at each foreground frame
    pred_s = (frame_pos - pred_l).clamp(0.0, 1.0)
    pred_e = (frame_pos + pred_r).clamp(0.0, 1.0)
    gt_s = s_gt.unsqueeze(1).expand_as(pred_s)
    gt_e = e_gt.unsqueeze(1).expand_as(pred_e)

    inter = (torch.minimum(pred_e, gt_e) - torch.maximum(pred_s, gt_s)).clamp(min=0.0)
    pred_w = (pred_e - pred_s).clamp(min=1e-6)
    gt_w = (gt_e - gt_s).clamp(min=1e-6)
    union = (pred_w + gt_w - inter).clamp(min=1e-6)
    enc_w = (torch.maximum(pred_e, gt_e) - torch.minimum(pred_s, gt_s)).clamp(min=1e-6)
    giou = (inter / union) - ((enc_w - union) / enc_w)
    giou_loss_map = 1.0 - giou
    l1_loss_map = F.smooth_l1_loss(pred_l, gt_l, beta=0.05, reduction="none") + F.smooth_l1_loss(
        pred_r, gt_r, beta=0.05, reduction="none"
    )

    w = pos_mask.float()
    denom = w.sum().clamp_min(1.0)
    loss_giou = (giou_loss_map * w).sum() / denom
    loss_l1 = (l1_loss_map * w).sum() / denom
    return giou_weight * loss_giou, l1_weight * loss_l1


def moment_detr_set_loss(
    moment_spans: torch.Tensor,
    moment_logits: torch.Tensor,
    targets: torch.Tensor,
    valid_mask: torch.Tensor,
    giou_weight: float = 2.0,
    l1_weight: float = 5.0,
    cls_weight: float = 1.0,
) -> torch.Tensor:
    """Moment-DETR optimal 1-to-1 set matching loss (1D-GIoU + L1 + foreground BCE)."""
    bsz, n_q, _ = moment_spans.shape
    device = moment_spans.device
    s_gt, e_gt, has_pos = _targets_to_norm_bounds(targets, valid_mask)

    pred_s = moment_spans[..., 0]
    pred_e = moment_spans[..., 1]
    gt_s = s_gt.unsqueeze(1).expand(bsz, n_q)
    gt_e = e_gt.unsqueeze(1).expand(bsz, n_q)

    inter = (torch.minimum(pred_e, gt_e) - torch.maximum(pred_s, gt_s)).clamp(min=0.0)
    pred_w = (pred_e - pred_s).clamp(min=1e-6)
    gt_w = (gt_e - gt_s).clamp(min=1e-6)
    union = (pred_w + gt_w - inter).clamp(min=1e-6)
    enc_w = (torch.maximum(pred_e, gt_e) - torch.minimum(pred_s, gt_s)).clamp(min=1e-6)
    giou = (inter / union) - ((enc_w - union) / enc_w)
    cost_giou = 1.0 - giou
    cost_l1 = (pred_s - gt_s).abs() + (pred_e - gt_e).abs()
    cost_cls = -torch.sigmoid(moment_logits)

    with torch.no_grad():
        total_cost = giou_weight * cost_giou + l1_weight * cost_l1 + cls_weight * cost_cls
        best_k = total_cost.argmin(dim=-1)  # [B]

    cls_targets = torch.zeros_like(moment_logits)
    batch_idx = torch.arange(bsz, device=device)
    if has_pos.any():
        pos_b = batch_idx[has_pos]
        pos_k = best_k[has_pos]
        cls_targets[pos_b, pos_k] = 1.0
        span_loss = (giou_weight * cost_giou[pos_b, pos_k] + l1_weight * cost_l1[pos_b, pos_k]).mean()
    else:
        span_loss = torch.zeros((), device=device)

    # Downweight unmatched background queries (as in DETR eos_coef=0.25)
    cls_raw = F.binary_cross_entropy_with_logits(moment_logits, cls_targets, reduction="none")
    cls_w = torch.where(cls_targets > 0.5, torch.ones_like(cls_raw), torch.full_like(cls_raw, 0.25))
    cls_loss = (cls_raw * cls_w).sum() / cls_w.sum().clamp_min(1.0)
    return span_loss + cls_weight * cls_loss
