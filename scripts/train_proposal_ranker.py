#!/usr/bin/env python3
"""Fit matched proposal rerankers on cached training creators, score only validation."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn.functional import normalize
from torch.utils.data import DataLoader
import yaml

from geospannet.data.dataset import GeoSpanDataset, LengthBucketBatchSampler, collate_geospan_batch
from geospannet.eval.metrics import decode_intervals, smooth_probabilities, temporal_iou
from geospannet.models.geo_encoder import NeuralTextToGeoEncoder
from geospannet.models.geospannet_lite import GeoSpanNetConfig, GeoSpanNetLite
from geospannet.train import collect_predictions, tune_thresholds
from probe_geo_rerank import diversify, paired, proposals, standardize

from geospannet.ranker import RIDGE_ALPHA, curve_features, fit_ranker, predict
MODES = ('no_geo', 'ranker_no_geo', 'ranker_geo', 'ranker_geo_shifted', 'm4_no_geo')


def coverage(manifest, directory):
    groups = {s: {} for s in ('train', 'val', 'test')}
    vids = set()
    for r in manifest:
        v, c, split = r['video_id'], r['channel_id'], r['split']
        if v in vids or not c or split not in groups:
            raise ValueError(f'Bad split, duplicate video or missing creator: {v}')
        vids.add(v)
        groups[split][v] = r
    creators = [{r['channel_id'] for r in group.values()} for group in groups.values()]
    if any(x & y for i,x in enumerate(creators) for y in creators[i+1:]):
        raise ValueError('Creator overlap across splits')
    paths = {s:[directory/f'{v}.pt' for v in sorted(groups[s]) if (directory/f'{v}.pt').is_file()] for s in ('train','val')}
    if any(not x for x in paths.values()):
        raise ValueError('Training and validation features are both required')
    return groups, paths


def key(v,q,gt):
    return v, q, tuple((round(float(a),3),round(float(b),3)) for a,b in gt)


def query_features(item, encoder):
    fps=item['fps']; q=normalize(item['q_clip'],dim=0)
    clip=standardize((normalize(item['v_clip'],dim=-1)@q).numpy())
    def text(feats,lexical):
        mask=feats.norm(dim=-1).numpy()>1e-6
        semantic=(normalize(feats,dim=-1)@q).numpy()
        return np.where(mask,.35*np.maximum(0,standardize(semantic))+1.5*lexical.numpy(),0), mask.astype(float)
    asr,asr_mask=text(item['v_asr'],item['asr_lex']); ocr,ocr_mask=text(item['v_ocr'],item['ocr_lex'])
    base=smooth_probabilities(clip+asr+ocr,3)
    pool=proposals(base,fps)
    emb,logit=encoder(q[None]); intent=float(logit.sigmoid()[0]); n=len(base)
    geo=smooth_probabilities(standardize((normalize(item['v_geo'],dim=-1)@emb[0]).numpy()),3)*intent
    shifted=np.roll(geo,max(1,n//2))
    x=[]; g=[]; sh=[]
    for s,e,score in pool:
        x.append([score,np.log1p((e-s)/fps),(e-s)/n,s/n,e/n,
                  float(asr_mask[s:e].mean()),float(ocr_mask[s:e].mean()),
                  *curve_features(clip,s,e),*curve_features(asr,s,e),*curve_features(ocr,s,e),
                  *curve_features(np.minimum(asr,ocr),s,e)])
        g.append(curve_features(geo,s,e)); sh.append(curve_features(shifted,s,e))
    x=np.asarray(x); return pool,x,np.c_[x,g],np.c_[x,sh]


def replay_m4(run, config, val_paths, positive_count):
    metrics=json.loads((run/'metrics.json').read_bytes())
    if metrics['mode']!='M4_no_geo' or len(val_paths)!=metrics['n_videos']['val']:
        raise ValueError('Invalid baseline checkpoint or validation split')
    cfg=yaml.safe_load(config.read_text()); dc,mc,ev=(cfg[k] for k in ('data','model','evaluation'))
    ds=GeoSpanDataset(val_paths,max_frames=dc['max_frames'],absent_ratio=dc['absent_query_ratio'],seed=metrics['seed']+1)
    state=torch.load(run/'best_model.pt',map_location='cpu',weights_only=True); ex=ds[0]
    model=GeoSpanNetLite(GeoSpanNetConfig(mode='M4_no_geo',clip_dim=ex['v_clip'].shape[-1],geo_dim=ex['v_geo'].shape[-1],
        audio_dim=ex['v_audio'].shape[-1],proj_dim=mc['proj_dim'],d_model=mc['d_model'],n_heads=mc['n_heads'],n_layers=mc['n_layers'],
        ffn_dim=mc['ffn_dim'],max_frames=state['pos_emb.weight'].shape[0],dropout=mc['dropout'],modality_dropout=mc['modality_dropout']))
    model.load_state_dict(state,strict=True)
    sampler=LengthBucketBatchSampler(ds.lengths,batch_size=cfg['training']['batch_size'],shuffle=False,seed=metrics['seed']+1)
    probs=collect_predictions(model,DataLoader(ds,batch_sampler=sampler,collate_fn=collate_geospan_batch),torch.device('cpu'))
    thr,pthr,check=tune_thresholds(probs,smooth_kernel=ev['smooth_kernel'],min_span_frames=ev['min_span_frames'],
                                  target_absent_fpr=ev.get('target_absent_fpr',.15))
    kw={'threshold':thr,'smooth_kernel':ev['smooth_kernel'],'min_span_frames':ev['min_span_frames']}
    if len(probs)!=metrics['n_samples']['val'] or check['n_positive']!=positive_count or round(thr,3)!=metrics['tuned_threshold']:
        raise ValueError(f'M4 replay has incompatible validation coverage or localization threshold: {check["mIoU"]}, thresholds {thr}, {pthr}')
    replay_delta=check['mIoU']-metrics['val_metrics']['mIoU']
    print(f'M4 gated replay vs historical validation: {check["mIoU"]:.6f} (delta {replay_delta:+.6f}); compare ungated only.',flush=True)
    rows={}
    for r in probs:
        if r['is_absent']:
            continue
        k=key(r['video_id'],r['query_text'],r['gt_spans'])
        if k in rows:
            raise ValueError('Duplicate validation checkpoint query key')
        ps=decode_intervals(np.asarray(r['probs'],dtype=np.float32),r['fps'],threshold=kw['threshold'],
                           smooth_kernel=kw['smooth_kernel'],min_span_frames=kw['min_span_frames'])
        rows[k]=max(temporal_iou(ps[0][:2],g) for g in r['gt_spans']) if ps else 0.
    return rows, {'saved_val_mIoU':metrics['val_metrics']['mIoU'],'replay_val_mIoU':check['mIoU'],
                  'sha256':hashlib.sha256((run/'best_model.pt').read_bytes()).hexdigest(),
                  'paired_comparison_disables_presence_gate':True}


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for opt in ('manifest','features','geo-checkpoint','m4-run','m4-config','out'):
        p.add_argument('--'+opt,type=Path,required=True)
    p.add_argument('--dry-run',action='store_true')
    a=p.parse_args(); start=time.monotonic(); torch.set_num_threads(4)
    manifest=a.manifest.read_bytes(); groups,paths=coverage(json.loads(manifest),a.features)
    info={s:{'cached_videos':len(pp),'manifest_videos':len(groups[s]),'creators':len({groups[s][x.stem]['channel_id'] for x in pp})} for s,pp in paths.items()}
    print(json.dumps(info),flush=True)
    if a.dry_run:
        return
    ckpt=torch.load(a.geo_checkpoint,map_location='cpu',weights_only=True)
    encoder=NeuralTextToGeoEncoder(**{k:ckpt[k] for k in ('text_dim','geo_dim','hidden_dim','num_blocks')}).eval(); encoder.load_state_dict(ckpt['state_dict'],strict=True)
    train_x=[]; train_g=[]; train_y=[]; models={}; val_rows=[]
    for split in ('train','val'):
        dataset=GeoSpanDataset(paths[split],absent_ratio=0.,seed=42)
        if set(dataset.videos)!={x.stem for x in paths[split]}:
            raise ValueError('Cache video keys differ from manifest')
        allowed={key(v,sp['query'],[(sp['t_start'],sp['t_end'])]) for v,r in groups[split].items() for sp in r['spans'] if v in dataset.videos}
        seen=set(); skipped=0; proposals_n=0
        for item in dataset:
            vid=item['video_id']; k=key(vid,item['query_text'],item['gt_spans']); fps=item['fps']
            if k not in allowed or not len(item['v_clip']):
                skipped+=1; continue
            if k in seen:
                raise ValueError(f'Duplicate cached query: {k}')
            seen.add(k)
            pool,x,g,shift=query_features(item,encoder); proposals_n+=len(pool)
            y=np.asarray([max(temporal_iou((s/fps,e/fps),target) for target in item['gt_spans']) for s,e,_ in pool])
            if split=='train':
                train_x.append(x); train_g.append(g); train_y.append(y); continue
            a0=predict(models['ranker_no_geo'],x); ag=predict(models['ranker_geo'],g); ash=predict(models['ranker_geo'],shift)
            prefer=[(s,e,float(z)) for (s,e,_),z in zip(pool,ag,strict=True)]; top=diversify(sorted(prefer,key=lambda q:-q[2])); lookup={p[:2]:v for p,v in zip(pool,y,strict=True)}
            val_rows.append({'vid':vid,'creator':groups[split][vid]['channel_id'],'query':item['query_text'],'gt':item['gt_spans'],
                'geo_labeled':bool(item['has_geo']),'no_text':not item['is_spoken'] and not item['has_ocr_match'],
                'no_geo':float(y[0]),'ranker_no_geo':float(y[a0.argmax()]),'ranker_geo':float(y[ag.argmax()]),
                'ranker_geo_shifted':float(y[ash.argmax()]),'ranker_geo_oracle_at_10':float(max(lookup[q[:2]] for q in top))})
        info[split].update(queries=len(seen),skipped_cache_queries=skipped,uncached_manifest_queries=len(allowed-seen),proposals=proposals_n)
        if split=='train':
            models={'ranker_no_geo':fit_ranker(train_x,train_y),'ranker_geo':fit_ranker(train_g,train_y)}
    baseline,base_meta=replay_m4(a.m4_run,a.m4_config,paths['val'],len(val_rows))
    if set(baseline)!={key(r['vid'],r['query'],r['gt']) for r in val_rows}:
        raise ValueError('Baseline/ranker validation query mismatch')
    for r in val_rows:
        r['m4_no_geo']=baseline[key(r['vid'],r['query'],r['gt'])]
    slices={}
    for label, fn in {'all':lambda r:True,'geo_labeled':lambda r:r['geo_labeled'],
                      'geo_labeled_no_speech_or_ocr_match':lambda r:r['geo_labeled'] and r['no_text']}.items():
        subset=[r for r in val_rows if fn(r)]; remap=[dict(r,no_geo=r['ranker_no_geo']) for r in subset]; vs_m4=[dict(r,no_geo=r['m4_no_geo']) for r in subset]
        slices[label]={'queries':len(subset),'metrics':{m:{'mIoU':float(np.mean([r[m] for r in subset])),
                            'R1@0.5':float(np.mean([r[m]>=.5 for r in subset]))} for m in (*MODES,'ranker_geo_oracle_at_10')} if subset else {},
            'ranker_no_geo_vs_heuristic':paired(subset,'ranker_no_geo',lambda r:True),
            'ranker_no_geo_vs_m4':paired(vs_m4,'ranker_no_geo',lambda r:True),
            'geo_vs_ranker_no_geo':paired(remap,'ranker_geo',lambda r:True),'geo_vs_m4':paired(vs_m4,'ranker_geo',lambda r:True),
            'geo_vs_shifted':paired([dict(r,no_geo=r['ranker_geo_shifted']) for r in subset],'ranker_geo',lambda r:True),
            'geo_shifted_vs_ranker_no_geo':paired(remap,'ranker_geo_shifted',lambda r:True)}
    result={'scope':'development_only_weak_chapter_positive_queries_no_test','ridge_alpha':RIDGE_ALPHA,
        'manifest_sha256':hashlib.sha256(manifest).hexdigest(),'geo_checkpoint_sha256':hashlib.sha256(a.geo_checkpoint.read_bytes()).hexdigest(),
        'baseline':base_meta,'coverage':info,'slices':slices,'rows':val_rows,'elapsed_s':time.monotonic()-start}
    a.out.parent.mkdir(parents=True,exist_ok=True); a.out.write_text(json.dumps(result,indent=2)+'\n')
    weights={k:{x:y.tolist() if isinstance(y,np.ndarray) else y for x,y in v.items()} for k,v in models.items()}
    a.out.with_suffix('.weights.json').write_text(json.dumps(weights,indent=2)+'\n')
    print(json.dumps(slices,indent=2))


if __name__=='__main__':
    main()