#!/usr/bin/env python3
"""Frozen-feature, positive-only validation probe for residual geo reranking."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import normalize

from geospannet.data.dataset import GeoSpanDataset
from geospannet.eval.metrics import smooth_probabilities, temporal_iou
from geospannet.models.geo_encoder import NeuralTextToGeoEncoder

WEIGHT = .15
INTENT_MIN = .75
TIE_MARGIN = .15
from geospannet.ranker import DURATIONS_S, standardize, proposals
MODES = ('no_geo', 'geo_residual', 'shifted_geo_control', 'proposal_oracle_at_5', 'proposal_oracle_at_10', 'oracle_proposal_only')


def diversify(pool, limit=10):
    ordered=[]
    for p in pool:
        if all(temporal_iou(p[:2], q[:2]) < .5 for q in ordered):
            ordered.append(p)
            if len(ordered) == limit:
                break
    return ordered


def rerank(pool, geo, intent):
    initial = pool[0]
    if intent < INTENT_MIN:
        return initial
    near = [p for p in pool if initial[2]-p[2] <= TIE_MARGIN]
    prefix = np.r_[0.,np.cumsum(geo)]
    return max(near,key=lambda p: p[2]+WEIGHT*np.clip((prefix[p[1]]-prefix[p[0]])/(p[1]-p[0]),-1,1))


def paired(rows, candidate, keep, n=5000):
    groups = defaultdict(list)
    for row in rows:
        if keep(row):
            groups[row['creator']].append(row[candidate]-row['no_geo'])
    if not groups:
        return None
    x = list(groups.values())
    draws = np.random.default_rng(42).integers(len(x),size=(n,len(x)))
    sums, counts = np.asarray([sum(g) for g in x]), np.asarray([len(g) for g in x])
    draws = sums[draws].sum(1)/counts[draws].sum(1)
    return {'delta_mIoU':float(sums.sum()/counts.sum()),'ci95':np.quantile(draws,[.025,.975]).tolist(), 'creator_clusters':len(x)}


def summarize(rows, keep):
    subset = [r for r in rows if keep(r)]
    return {'queries':len(subset),'videos':len({r['vid'] for r in subset}),
            'eligible_by_intent':sum(r['intent']>=INTENT_MIN for r in subset),
            'changed_geo_top1':sum(r['changed'] for r in subset),
            'metrics':{m:{'mIoU':float(np.mean([r[m] for r in subset])),
                          'R1@0.5':float(np.mean([r[m]>=.5 for r in subset]))} for m in MODES} if subset else {},
            'geo_vs_baseline':paired(rows,'geo_residual',keep),'shifted_vs_baseline':paired(rows,'shifted_geo_control',keep)}


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--features',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--dry-run',action='store_true')
    a=p.parse_args()
    raw=a.manifest.read_bytes()
    manifest=json.loads(raw)
    dev={r['video_id']:r for r in manifest if r['split']=='val'}
    if len(dev)!=sum(r['split']=='val' for r in manifest) or any(not r.get('channel_id') for r in dev.values()):
        raise ValueError('Validation IDs or creator keys are not complete and unique per video.')
    other=[r for r in manifest if r['split']!='val']
    if set(dev).intersection(r['video_id'] for r in other) or set(r['channel_id'] for r in dev.values()).intersection(r.get('channel_id') for r in other):
        raise ValueError('Validation overlap with another manifest split.')
    paths=[a.features/f'{v}.pt' for v in sorted(dev) if (a.features/f'{v}.pt').is_file()]
    available=[p.stem for p in paths]
    print(f'Validation only: {len(available)}/{len(dev)} videos available; zero test or train bundles used.',flush=True)
    if a.dry_run:
        return
    torch.set_num_threads(4)
    if not paths:
        raise RuntimeError('No validation video bundles available.')
    dataset=GeoSpanDataset(paths,max_frames=900,absent_ratio=0.,seed=42)
    if set(dataset.videos)!=set(available):
        raise ValueError('Cache contains unexpected video IDs.')
    ckpt=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    encoder=NeuralTextToGeoEncoder(**{k:ckpt[k] for k in ('text_dim','geo_dim','hidden_dim','num_blocks')}).eval()
    encoder.load_state_dict(ckpt['state_dict'],strict=True)
    rows=[]
    matched=defaultdict(set)
    for v in available:
        for s in dev[v]['spans']:
            matched[v].add((str(s['query']),round(s['t_start'],3),round(s['t_end'],3)))
    n_mismatched=n_no_samples=0
    for item in dataset:
        vid=item['video_id']; gt=item['gt_spans']; fps=item['fps']
        if len(gt)!=1 or (item['query_text'],round(gt[0][0],3),round(gt[0][1],3)) not in matched[vid]:
            n_mismatched+=1
            continue
        if not len(item['v_clip']):
            n_no_samples+=1
            continue
        q=normalize(item['q_clip'],dim=0)
        clip=(normalize(item['v_clip'],dim=-1)@q).numpy()
        audio_text=(normalize(item['v_asr'],dim=-1)@q).numpy()
        onscreen=(normalize(item['v_ocr'],dim=-1)@q).numpy()
        def line(semantic, lexical, feats):
            present=feats.norm(dim=-1).numpy()>1e-6
            return np.where(present,.35*np.maximum(0,standardize(semantic))+1.5*lexical.numpy(),0)
        base=smooth_probabilities(standardize(clip)+line(audio_text,item['asr_lex'],item['v_asr'])+line(onscreen,item['ocr_lex'],item['v_ocr']),3)
        pool=proposals(base,fps)
        emb,logit=encoder(q.unsqueeze(0))
        geo=smooth_probabilities(standardize((normalize(item['v_geo'],dim=-1)@emb[0]).numpy()),3)
        intent=float(logit.sigmoid()[0]); no=pool[0]; yes=rerank(pool,geo,intent); shift=rerank(pool,np.roll(geo,max(1,len(geo)//2)),intent)
        def hit(p):
            return max(temporal_iou((p[0]/fps,p[1]/fps),g) for g in gt)
        diverse=diversify(pool)
        rows.append(dict(vid=vid,creator=dev[vid]['channel_id'],query=item['query_text'],gt=gt,intent=intent,
                         geo_labeled=bool(item['has_geo']), no_text=not item['is_spoken'] and not item['has_ocr_match'], changed=no[:2]!=yes[:2],
                         no_geo=hit(no),geo_residual=hit(yes),shifted_geo_control=hit(shift),
                         proposal_oracle_at_5=max(map(hit,diverse[:5])),proposal_oracle_at_10=max(map(hit,diverse)),
                         oracle_proposal_only=max(map(hit,pool))))
    if not rows:
        raise RuntimeError('No usable validation queries.')
    result={'scope':'development_only_weak_chapter_positive_queries_no_test_no_training',
            'manifest_sha256':hashlib.sha256(raw).hexdigest(),'checkpoint_sha256':hashlib.sha256(a.checkpoint.read_bytes()).hexdigest(),
            'videos_available':available,'n_validation_manifest_videos':len(dev),'excluded_query_manifest_mismatches':n_mismatched,
            'excluded_query_empty_cache':n_no_samples,'settings':{'intent_min':INTENT_MIN,'geo_weight':WEIGHT,'tie_margin':TIE_MARGIN,'durations_s':DURATIONS_S},
            'slices':{'all':summarize(rows,lambda r:True),'geo_labeled':summarize(rows,lambda r:r['geo_labeled']),
                      'geo_labeled_no_speech_or_ocr_match':summarize(rows,lambda r:r['geo_labeled'] and r['no_text'])},'rows':rows}
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result['slices'],indent=2))


if __name__=='__main__':
    main()