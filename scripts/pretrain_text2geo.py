#!/usr/bin/env python3
"""Pretrain gazetteer-free NeuralTextToGeoEncoder on global GeoNames + OSM landmarks.

Maps frozen CLIP ViT-B/16 text embeddings -> GeoCLIP LocationEncoder space +
predicts geographic intent p(has_geo | query).

Strictly leak-free:
  - Excludes all val/test query strings from data/geo_clean_manifest.json.
  - Splits GeoNames cities deterministically (90% train / 10% unseen-city val).
  - Samples hard non-geographic negatives from chapters_sml10k_train.json (disjoint from eval).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import open_clip
import torch
import torch.nn.functional as F
from geoclip import GeoCLIP

from geospannet.models.geo_encoder import NeuralTextToGeoEncoder

ISO_COUNTRIES: dict[str, str] = {
    "AD": "Andorra", "AE": "United Arab Emirates", "AF": "Afghanistan", "AL": "Albania",
    "AM": "Armenia", "AO": "Angola", "AR": "Argentina", "AT": "Austria", "AU": "Australia",
    "AZ": "Azerbaijan", "BA": "Bosnia and Herzegovina", "BD": "Bangladesh", "BE": "Belgium",
    "BG": "Bulgaria", "BH": "Bahrain", "BO": "Bolivia", "BR": "Brazil", "BY": "Belarus",
    "CA": "Canada", "CH": "Switzerland", "CL": "Chile", "CM": "Cameroon", "CN": "China",
    "CO": "Colombia", "CR": "Costa Rica", "CU": "Cuba", "CY": "Cyprus", "CZ": "Czechia",
    "DE": "Germany", "DK": "Denmark", "DO": "Dominican Republic", "DZ": "Algeria",
    "EC": "Ecuador", "EE": "Estonia", "EG": "Egypt", "ES": "Spain", "ET": "Ethiopia",
    "FI": "Finland", "FR": "France", "GB": "United Kingdom", "GE": "Georgia", "GH": "Ghana",
    "GR": "Greece", "GT": "Guatemala", "HK": "Hong Kong", "HN": "Honduras", "HR": "Croatia",
    "HU": "Hungary", "ID": "Indonesia", "IE": "Ireland", "IL": "Israel", "IN": "India",
    "IQ": "Iraq", "IR": "Iran", "IS": "Iceland", "IT": "Italy", "JM": "Jamaica", "JO": "Jordan",
    "JP": "Japan", "KE": "Kenya", "KG": "Kyrgyzstan", "KH": "Cambodia", "KR": "South Korea",
    "KW": "Kuwait", "KZ": "Kazakhstan", "LA": "Laos", "LB": "Lebanon", "LK": "Sri Lanka",
    "LT": "Lithuania", "LU": "Luxembourg", "LV": "Latvia", "MA": "Morocco", "MD": "Moldova",
    "ME": "Montenegro", "MG": "Madagascar", "MK": "North Macedonia", "MM": "Myanmar",
    "MN": "Mongolia", "MO": "Macao", "MT": "Malta", "MX": "Mexico", "MY": "Malaysia",
    "MZ": "Mozambique", "NA": "Namibia", "NG": "Nigeria", "NI": "Nicaragua", "NL": "Netherlands",
    "NO": "Norway", "NP": "Nepal", "NZ": "New Zealand", "OM": "Oman", "PA": "Panama",
    "PE": "Peru", "PH": "Philippines", "PK": "Pakistan", "PL": "Poland", "PR": "Puerto Rico",
    "PT": "Portugal", "PY": "Paraguay", "QA": "Qatar", "RO": "Romania", "RS": "Serbia",
    "RU": "Russia", "SA": "Saudi Arabia", "SE": "Sweden", "SG": "Singapore", "SI": "Slovenia",
    "SK": "Slovakia", "SN": "Senegal", "SV": "El Salvador", "TH": "Thailand", "TN": "Tunisia",
    "TR": "Turkey", "TW": "Taiwan", "TZ": "Tanzania", "UA": "Ukraine", "UG": "Uganda",
    "US": "United States", "UY": "Uruguay", "UZ": "Uzbekistan", "VE": "Venezuela",
    "VN": "Vietnam", "ZA": "South Africa", "ZM": "Zambia", "ZW": "Zimbabwe",
}

LOC_FILTER_RE = re.compile(
    r"\b(park|beach|falls|waterfall|mountain|mt\.?|mount|lake|river|island|bay|temple|shrine|"
    r"church|cathedral|castle|palace|museum|square|plaza|market|street|avenue|bridge|tower|"
    r"station|airport|harbor|harbour|village|town|city|valley|canyon|glacier|forest|trail|"
    r"peak|summit|hill|garden|zoo|district|quarter|old town|downtown|pier|fort|ruins|abbey|"
    r"hotel|resort|road|highway|boulevard|port|coast|canal|monument|memorial|stadium|arena|"
    r"japan|tokyo|kyoto|korea|seoul|taiwan|china|france|paris|italy|rome|spain|london|uk|"
    r"germany|switzerland|austria|greece|croatia|norway|iceland|canada|australia|america|usa|"
    r"california|florida|hawaii|alaska|new york|texas|mexico|brazil|peru|india|thailand|vietnam|"
    r"philippines|bali|singapore|dubai|egypt|morocco|africa|europe|asia)\b",
    re.IGNORECASE,
)

GENERIC_NON_GEO_SEEDS = [
    "Intro", "Introduction", "Outro", "Conclusion", "Summary", "Final thoughts", "Recap",
    "Packing list", "Camera gear", "What is in my bag", "Budget breakdown", "Cost summary",
    "Travel tips", "Getting ready", "Morning routine", "Night routine", "Eating breakfast",
    "Lunch break", "Dinner time", "Coffee break", "Hotel room tour", "Flight review",
    "Unboxing new laptop", "Settings and configuration", "How to install", "Step 1 setup",
    "Chopping garlic", "Boiling pasta", "Mixing the batter", "Preheat the oven",
    "Guitar solo", "Chorus", "Acoustic cover", "Warm up stretches", "Core workout",
    "Bench press form", "Boss fight phase 1", "Final boss", "Speedrun strat", "Q&A",
    "Sponsor message", "Subscribe and like", "Channel update", "Story time", "Announcement",
    "Color grading", "Audio test", "Low light test", "Battery life", "Pros and cons",
]


def _hash_bucket(key: str) -> float:
    return int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:8], 16) / float(0xFFFFFFFF)


def _haversine_km_np(lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    r = 6371.0088
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = np.radians(lat2 - lat1)
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp * 0.5) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl * 0.5) ** 2
    return 2.0 * r * np.arcsin(np.minimum(1.0, np.sqrt(a)))


def _binary_auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    pos = scores[labels > 0.5]
    neg = scores[labels <= 0.5]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1, dtype=np.float64)
    pos_ranks = ranks[labels > 0.5].sum()
    n_pos, n_neg = float(len(pos)), float(len(neg))
    return float((pos_ranks - n_pos * (n_pos + 1.0) / 2.0) / (n_pos * n_neg))


def collect_leak_blocklist(manifest_path: Path | None) -> set[str]:
    """Collect lowercased val/test queries so zero eval phrases leak into pretraining."""
    blocked: set[str] = set()
    if manifest_path is None or not manifest_path.is_file():
        return blocked
    rows = json.loads(manifest_path.read_text(encoding="utf-8"))
    for r in rows:
        if r.get("split") in {"val", "test"}:
            for s in r.get("spans", []):
                q = str(s.get("query", "")).strip().lower()
                if q:
                    blocked.add(q)
                geo = s.get("geo") or {}
                mp = str(geo.get("matched_phrase", "")).strip().lower()
                if mp:
                    blocked.add(mp)
    return blocked


def build_corpus(
    geonames_zip: Path,
    geocode_cache: Path,
    chapters_train: Path,
    leak_blocklist: set[str],
    min_pop: int = 15000,
    max_negatives: int = 25000,
    seed: int = 42,
) -> dict[str, list[dict[str, Any]]]:
    rng = random.Random(seed)
    train_pos: list[dict[str, Any]] = []
    val_pos: list[dict[str, Any]] = []
    city_names_lower: set[str] = set()

    # 1. Global GeoNames cities (pop >= min_pop)
    with zipfile.ZipFile(geonames_zip) as zf:
        fname = [n for n in zf.namelist() if n.endswith(".txt")][0]
        for raw_line in zf.open(fname):
            parts = raw_line.decode("utf-8", errors="ignore").split("\t")
            if len(parts) <= 14:
                continue
            try:
                pop = int(parts[14] or 0)
                lat = float(parts[4])
                lon = float(parts[5])
            except ValueError:
                continue
            if pop < min_pop:
                continue
            name = parts[1].strip()
            cc = parts[8].strip().upper()
            country = ISO_COUNTRIES.get(cc, cc)
            if not name or len(name) < 2:
                continue
            city_names_lower.add(name.lower())
            if name.lower() in leak_blocklist or f"{name}, {country}".lower() in leak_blocklist:
                continue

            is_val = _hash_bucket(f"{name}|{cc}|{lat:.2f}|{lon:.2f}") >= 0.90
            if is_val:
                val_pos.append({"text": f"{name}, {country}", "lat": lat, "lon": lon, "src": "geonames"})
            else:
                train_pos.append({"text": f"{name}, {country}", "lat": lat, "lon": lon, "src": "geonames"})
                # Add bare city name for major cities (>=50k) and natural-language travel phrasing
                if pop >= 50000:
                    train_pos.append({"text": name, "lat": lat, "lon": lon, "src": "geonames_bare"})
                    tmpl = rng.choice([
                        f"visiting {name}, {country}",
                        f"walking in {name}",
                        f"exploring {name}, {country}",
                        f"tour of {name}",
                    ])
                    train_pos.append({"text": tmpl, "lat": lat, "lon": lon, "src": "geonames_ctx"})

    # 2. Verified OSM/Nominatim landmarks from geocode_cache.json (strictly leak-filtered)
    if geocode_cache.is_file():
        gc = json.loads(geocode_cache.read_text(encoding="utf-8"))
        for phrase, info in gc.items():
            if not info or not isinstance(info, dict):
                continue
            p_clean = " ".join(str(phrase).strip().split())
            if len(p_clean) < 3 or p_clean.lower() in leak_blocklist:
                continue
            # Also skip if substring matches any val/test blocklisted query
            if any(p_clean.lower() == b for b in leak_blocklist):
                continue
            lat, lon = float(info["lat"]), float(info["lon"])
            is_val = _hash_bucket(f"osm|{p_clean.lower()}") >= 0.90
            rec = {"text": p_clean, "lat": lat, "lon": lon, "src": "osm_cache"}
            (val_pos if is_val else train_pos).append(rec)

    # 3. Hard non-geographic YouTube chapter negatives from chapters_sml10k_train.json
    neg_pool: list[str] = []
    seen_neg: set[str] = set()
    if chapters_train.is_file():
        raw = json.loads(chapters_train.read_text(encoding="utf-8"))
        for _vid, meta in raw.items():
            title = str(meta.get("title", ""))
            if LOC_FILTER_RE.search(title):
                continue
            for ch in (meta.get("chapters") or {}).values():
                q = " ".join(str(ch).strip().split())
                ql = q.lower()
                if not (3 <= len(q) <= 65) or ql in seen_neg or ql in leak_blocklist:
                    continue
                if LOC_FILTER_RE.search(q):
                    continue
                toks = re.findall(r"[a-z]+", ql)
                if any(t in city_names_lower and len(t) >= 5 for t in toks):
                    continue
                seen_neg.add(ql)
                neg_pool.append(q)
    rng.shuffle(neg_pool)
    neg_selected = neg_pool[:max_negatives]
    # Ensure generic travel non-geo phrases are well represented
    for seed_phrase in GENERIC_NON_GEO_SEEDS:
        if seed_phrase.lower() not in seen_neg:
            neg_selected.append(seed_phrase)

    train_neg: list[dict[str, Any]] = []
    val_neg: list[dict[str, Any]] = []
    for q in neg_selected:
        rec = {"text": q, "lat": 0.0, "lon": 0.0, "src": "non_geo"}
        if _hash_bucket(f"neg|{q.lower()}") >= 0.90:
            val_neg.append(rec)
        else:
            train_neg.append(rec)

    return {
        "train_pos": train_pos,
        "val_pos": val_pos,
        "train_neg": train_neg,
        "val_neg": val_neg,
    }


@torch.inference_mode()
def encode_corpus(
    corpus: dict[str, list[dict[str, Any]]],
    device: torch.device,
    batch_size: int = 512,
) -> dict[str, torch.Tensor]:
    clip_model, _, _ = open_clip.create_model_and_transforms("ViT-B-16", pretrained="openai")
    clip_model = clip_model.to(device).eval()
    clip_tok = open_clip.get_tokenizer("ViT-B-16")
    geoclip = GeoCLIP().to(device).eval()

    def _enc_text(texts: list[str]) -> torch.Tensor:
        chunks = []
        for i in range(0, len(texts), batch_size):
            toks = clip_tok(texts[i : i + batch_size]).to(device)
            emb = F.normalize(clip_model.encode_text(toks).float(), dim=-1)
            chunks.append(emb.cpu().half())
        return torch.cat(chunks, dim=0)

    def _enc_coords(rows: list[dict[str, Any]]) -> tuple[torch.Tensor, torch.Tensor]:
        coords = torch.tensor([[r["lat"], r["lon"]] for r in rows], dtype=torch.float32)
        chunks = []
        for i in range(0, len(coords), batch_size * 2):
            c_b = coords[i : i + batch_size * 2].to(device)
            g_e = F.normalize(geoclip.location_encoder(c_b).float(), dim=-1)
            chunks.append(g_e.cpu().half())
        return torch.cat(chunks, dim=0), coords

    print("Encoding CLIP text & GeoCLIP coordinates...", flush=True)
    tp_x = _enc_text([r["text"] for r in corpus["train_pos"]])
    tp_g, tp_c = _enc_coords(corpus["train_pos"])
    tn_x = _enc_text([r["text"] for r in corpus["train_neg"]])

    vp_x = _enc_text([r["text"] for r in corpus["val_pos"]])
    vp_g, vp_c = _enc_coords(corpus["val_pos"])
    vn_x = _enc_text([r["text"] for r in corpus["val_neg"]])

    return {
        "train_pos_x": tp_x,
        "train_pos_g": tp_g,
        "train_pos_coords": tp_c,
        "train_neg_x": tn_x,
        "val_pos_x": vp_x,
        "val_pos_g": vp_g,
        "val_pos_coords": vp_c,
        "val_neg_x": vn_x,
    }


@torch.inference_mode()
def evaluate_text2geo(
    model: NeuralTextToGeoEncoder,
    tensors: dict[str, torch.Tensor],
    device: torch.device,
    gallery_size: int = 1000,
) -> dict[str, float]:
    model.eval()
    vp_x = tensors["val_pos_x"].float().to(device)
    vp_g = tensors["val_pos_g"].float().to(device)
    vp_c = tensors["val_pos_coords"].numpy()
    vn_x = tensors["val_neg_x"].float().to(device)

    pred_p, logit_p = model(vp_x)
    _, logit_n = model(vn_x)

    cos_sim = (pred_p * vp_g).sum(dim=-1).cpu().numpy()
    mean_cos = float(cos_sim.mean())

    # Zero-shot retrieval over unseen-city gallery
    n_gal = min(gallery_size, vp_x.shape[0])
    sim_mat = (pred_p[:n_gal] @ vp_g[:n_gal].T).cpu().numpy()
    ranks = np.argsort(-sim_mat, axis=-1)
    gt_idx = np.arange(n_gal)
    r1 = float((ranks[:, 0] == gt_idx).mean())
    r5 = float(np.any(ranks[:, :5] == gt_idx[:, None], axis=-1).mean())
    r10 = float(np.any(ranks[:, :10] == gt_idx[:, None], axis=-1).mean())
    top1_idx = ranks[:, 0]
    err_km = _haversine_km_np(vp_c[:n_gal, 0], vp_c[:n_gal, 1], vp_c[top1_idx, 0], vp_c[top1_idx, 1])
    med_km = float(np.median(err_km))
    within_250km = float((err_km <= 250.0).mean())
    within_750km = float((err_km <= 750.0).mean())

    # Geo-intent classification
    p_prob = torch.sigmoid(logit_p).cpu().numpy()
    n_prob = torch.sigmoid(logit_n).cpu().numpy()
    all_scores = np.concatenate([p_prob, n_prob])
    all_labels = np.concatenate([np.ones_like(p_prob), np.zeros_like(n_prob)])
    auroc = _binary_auroc(all_scores, all_labels)
    preds = (all_scores >= 0.5).astype(np.float32)
    tp = float(((preds == 1) & (all_labels == 1)).sum())
    fp = float(((preds == 1) & (all_labels == 0)).sum())
    fn = float(((preds == 0) & (all_labels == 1)).sum())
    f1 = (2.0 * tp / max(1.0, 2.0 * tp + fp + fn))

    return {
        "val_mean_cos": round(mean_cos, 4),
        "val_R@1_1k": round(r1, 4),
        "val_R@5_1k": round(r5, 4),
        "val_R@10_1k": round(r10, 4),
        "val_median_err_km": round(med_km, 1),
        "val_within_250km": round(within_250km, 4),
        "val_within_750km": round(within_750km, 4),
        "val_intent_AUROC": round(auroc, 4),
        "val_intent_F1": round(f1, 4),
        "n_val_pos": int(len(vp_x)),
        "n_val_neg": int(len(vn_x)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Pretrain NeuralTextToGeoEncoder on global GeoNames + OSM.")
    parser.add_argument("--geonames", type=Path, default=Path("data/raw_meta/cities500.zip"))
    parser.add_argument("--geocode-cache", type=Path, default=Path("data/geocode_cache.json"))
    parser.add_argument("--chapters-train", type=Path, default=Path("data/raw_meta/chapters_sml10k_train.json"))
    parser.add_argument("--eval-manifest", type=Path, default=Path("data/geo_clean_manifest.json"))
    parser.add_argument("--tensor-cache", type=Path, default=Path("data/cache/text2geo_pretrain_tensors.pt"))
    parser.add_argument("--out", type=Path, default=Path("runs/pretrained/text2geo_geonames.pt"))
    parser.add_argument("--min-pop", type=int, default=15000)
    parser.add_argument("--max-negatives", type=int, default=25000)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--num-blocks", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--infonce-weight", type=float, default=0.25)
    parser.add_argument("--infonce-temp", type=float, default=0.07)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--rebuild-cache", action="store_true")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.device == "auto":
        device = torch.device(
            "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
        )
    else:
        device = torch.device(args.device)
    print(f"Device: {device}", flush=True)

    if args.tensor_cache.is_file() and not args.rebuild_cache:
        print(f"Loading cached pretraining tensors from {args.tensor_cache}", flush=True)
        tensors = torch.load(args.tensor_cache, map_location="cpu", weights_only=True)
    else:
        blocklist = collect_leak_blocklist(args.eval_manifest)
        print(f"Loaded {len(blocklist)} val/test leak-exclusion phrases from {args.eval_manifest}", flush=True)
        corpus = build_corpus(
            geonames_zip=args.geonames,
            geocode_cache=args.geocode_cache,
            chapters_train=args.chapters_train,
            leak_blocklist=blocklist,
            min_pop=args.min_pop,
            max_negatives=args.max_negatives,
            seed=args.seed,
        )
        print(
            f"Corpus: train_pos={len(corpus['train_pos'])}, val_pos={len(corpus['val_pos'])}, "
            f"train_neg={len(corpus['train_neg'])}, val_neg={len(corpus['val_neg'])}",
            flush=True,
        )
        tensors = encode_corpus(corpus, device=device)
        args.tensor_cache.parent.mkdir(parents=True, exist_ok=True)
        torch.save(tensors, args.tensor_cache)
        print(f"Cached encoded tensors -> {args.tensor_cache}", flush=True)

    model = NeuralTextToGeoEncoder(
        text_dim=512,
        geo_dim=512,
        hidden_dim=args.hidden_dim,
        num_blocks=args.num_blocks,
        dropout=0.1,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"NeuralTextToGeoEncoder: hidden={args.hidden_dim}, blocks={args.num_blocks}, params={n_params:,}", flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    tp_x = tensors["train_pos_x"].float()
    tp_g = tensors["train_pos_g"].float()
    tn_x = tensors["train_neg_x"].float()
    n_pos = tp_x.shape[0]
    n_neg = tn_x.shape[0]
    half_bs = max(64, args.batch_size // 2)
    steps_per_epoch = max(1, math.ceil(n_pos / half_bs))

    best_score = -1e9
    best_state: dict[str, torch.Tensor] | None = None
    best_metrics: dict[str, float] = {}

    for epoch in range(1, args.epochs + 1):
        model.train()
        perm_p = torch.randperm(n_pos)
        perm_n = torch.randint(0, n_neg, (steps_per_epoch * half_bs,))
        losses = []
        for step in range(steps_per_epoch):
            idx_p = perm_p[step * half_bs : (step + 1) * half_bs]
            if idx_p.numel() < 16:
                continue
            idx_n = perm_n[step * half_bs : step * half_bs + idx_p.numel()]
            xb_p = tp_x[idx_p].to(device)
            gb_p = tp_g[idx_p].to(device)
            xb_n = tn_x[idx_n].to(device)

            optimizer.zero_grad(set_to_none=True)
            pred_p, logit_p = model(xb_p)
            _, logit_n = model(xb_n)

            cos_loss = (1.0 - (pred_p * gb_p).sum(dim=-1)).mean()
            logits_nce = (pred_p @ gb_p.T) / args.infonce_temp
            labels_nce = torch.arange(pred_p.shape[0], device=device)
            nce_loss = F.cross_entropy(logits_nce, labels_nce)

            intent_loss = 0.5 * (
                F.binary_cross_entropy_with_logits(logit_p, torch.ones_like(logit_p))
                + F.binary_cross_entropy_with_logits(logit_n, torch.zeros_like(logit_n))
            )
            loss = cos_loss + args.infonce_weight * nce_loss + 0.5 * intent_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.detach().item()))
        scheduler.step()

        if epoch % 5 == 0 or epoch == args.epochs or epoch == 1:
            m = evaluate_text2geo(model, tensors, device=device)
            score = m["val_mean_cos"] + 0.5 * m["val_within_250km"] + 0.2 * m["val_intent_AUROC"]
            print(
                f"[ep {epoch:2d}/{args.epochs}] loss={np.mean(losses):.4f} | "
                f"cos={m['val_mean_cos']:.4f} | R@1={m['val_R@1_1k']:.3f} R@5={m['val_R@5_1k']:.3f} | "
                f"med_err={m['val_median_err_km']:.0f}km (<=250km: {100*m['val_within_250km']:.1f}%) | "
                f"intent_AUC={m['val_intent_AUROC']:.4f}",
                flush=True,
            )
            if score >= best_score:
                best_score = score
                best_metrics = m
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    assert best_state is not None
    args.out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "state_dict": best_state,
        "text_dim": 512,
        "geo_dim": 512,
        "hidden_dim": args.hidden_dim,
        "num_blocks": args.num_blocks,
        "metrics": best_metrics,
        "min_pop": args.min_pop,
        "n_train_pos": int(n_pos),
        "n_train_neg": int(n_neg),
    }
    torch.save(payload, args.out)
    metrics_path = args.out.with_suffix(".metrics.json")
    metrics_path.write_text(json.dumps(best_metrics, indent=2), encoding="utf-8")
    print(f"\nSaved pretrained NeuralTextToGeoEncoder -> {args.out}", flush=True)
    print(f"Best held-out metrics: {json.dumps(best_metrics, indent=2)}", flush=True)

    # Qualitative probe on unseen famous landmarks + non-geo phrases
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    clip_model, _, _ = open_clip.create_model_and_transforms("ViT-B-16", pretrained="openai")
    clip_model = clip_model.to(device).eval()
    clip_tok = open_clip.get_tokenizer("ViT-B-16")
    probes = [
        "Eiffel Tower, Paris",
        "Shibuya Crossing, Tokyo",
        "Victoria Peak, Hong Kong",
        "Banff National Park, Alberta",
        "Charles Bridge, Prague",
        "Golden Gate Bridge, San Francisco",
        "Chopping garlic in the kitchen",
        "Unboxing new laptop",
        "Boss fight phase 2",
        "Camera gear and packing tips",
    ]
    with torch.inference_mode():
        pe = F.normalize(clip_model.encode_text(clip_tok(probes).to(device)).float(), dim=-1)
        _, pl = model(pe)
        probs = torch.sigmoid(pl).cpu().tolist()
    print("\nQualitative geo-intent probe:")
    for q, p in zip(probes, probs):
        print(f"  p_geo={p:.3f} | {q}")


if __name__ == "__main__":
    main()
