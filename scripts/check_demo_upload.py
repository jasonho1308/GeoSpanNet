"""Opt-in end-to-end check against a running local demo, not a model benchmark.

pixi run --as-is python scripts/check_demo_upload.py clip.mp4 'place' 'other query' --google
Only --google sends the first prompt to Google Images. Use --photo twice to test local references.
"""
import argparse
import base64
from pathlib import Path

import requests


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mp4', type=Path)
    p.add_argument('query')
    p.add_argument('second_query')
    p.add_argument('--google', action='store_true')
    p.add_argument('--photo', type=Path, action='append', default=[])
    p.add_argument('--port', type=int, default=7860)
    args = p.parse_args()
    base = f'http://127.0.0.1:{args.port}'
    http = requests.Session()
    http.trust_env = False

    def post(path, **kwargs):
        resp = http.post(base + '/api/' + path, timeout=300, **kwargs)
        if not resp.ok:
            raise RuntimeError(resp.text[:300])
        return resp.json()

    with args.mp4.open('rb') as clip:
        v = post('upload', data=clip, params={'filename': args.mp4.name},
                 headers={'Content-Type': 'video/mp4'})['video']
        clip.seek(0)
        expected = clip.read(128)
    assert v['is_uploaded'] and not v['queries'] and v['duration'] > 0
    resp = http.get(base + v['video_url'], headers={'Range': 'bytes=0-127'}, timeout=10)
    assert resp.status_code == 206 and resp.content == expected
    print(v['video_id'], v['duration'], 'seconds,', v['num_frames'], 'frames, range playback OK')

    def search(query, ids=(), source="none"):
        body = dict(video_id=v['video_id'], query=query, reference_ids=list(ids),
                    models=['georef/GeoRef-Contrastive', 'georef/Ranker-no_geo'])
        result = post('query', json=body)
        assert result['matched_gt'] is None and result['video_id'] == v['video_id']
        geo, baseline = result['results']
        assert geo['reference_count'] == len(ids) and baseline['reference_count'] == 0
        assert geo['reference_source'] == source
        assert len(geo['times']) > 0 and all(0 <= s['t_start'] < s['t_end'] <= v['duration'] for s in geo['spans'])
        print(query, geo['reference_source'], len(ids), geo['spans'][:1])
        return geo, baseline

    text, baseline = search(args.query)
    if args.photo:
        if len(args.photo) > 8 or any(p.stat().st_size > 8 * 1024 * 1024 for p in args.photo) or sum(p.stat().st_size for p in args.photo) > 16 * 1024 * 1024:
            p.error('Choose up to eight photos, at most 8 MB each and 16 MB total.')
        photos = [base64.b64encode(p.read_bytes()).decode('ascii') for p in args.photo]
        images = post('references', json={'query': args.query, 'photos': photos})['images']
        assert len(images) == len(args.photo)
        selected, control = search(args.query, [im['id'] for im in images], 'local_photos')
        assert baseline == control and selected['alpha'] != text['alpha']
        print('Local photo weighting active; baseline unchanged')
    if args.google:
        images = post('images', json={'query': args.query})['images']
        assert len(images) >= 2, 'Not enough live Google thumbnails for multi-select'
        selected, control = search(args.query, [im['id'] for im in images[:2]], 'google_images')
        assert baseline == control and selected['alpha'] != text['alpha']
        print('GeoRef photo weighting active; baseline unchanged')
    search(args.second_query)


if __name__ == '__main__':
    main()
