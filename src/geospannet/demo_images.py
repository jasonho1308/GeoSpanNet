"""Query-bound thumbnails from local photos or optional Google Images."""
from __future__ import annotations

import base64
import binascii
from collections import OrderedDict
import io
import json
from pathlib import Path
import secrets
import shutil
import subprocess
import threading
import time
from urllib.parse import urlencode

from PIL import Image, ImageOps

# The CLI runs a fixed script. The only variable is a JSON-quoted Google URL.
# Read the browser's loaded bytes so there is no second round of thumbnail requests.
_SCRIPT = r'''
const task = await createTaskSpace("GeoSpanNet refs " + crypto.randomUUID());
const p = task.page("p1");
try {
  await p.goto(SEARCH_URL);
  await p.waitForFunction(() => Array.from(document.images).filter(i =>
    i.closest('[data-docid]') && i.naturalWidth >= 100).length >= 5,
    undefined, {timeout: 5000}).catch(() => {});
  const page = await p.evaluate(() => {
    if (location.hostname !== 'www.google.com' || location.pathname !== '/search' ||
        document.querySelector('#captcha-form, iframe[src*="recaptcha"]') ||
        /unusual traffic|not a robot|before you continue to google|too many requests/i.test(document.body.innerText.slice(0,1200))) return null;
    const seen = new Set(), rows = [];
    for (const i of document.images) {
      const id = i.closest('[data-docid]')?.getAttribute('data-docid');
      if (!id || seen.has(id) || i.naturalWidth < 100 || i.naturalHeight < 75 ||
          !/^data:image\/(jpeg|png|webp);base64,/.test(i.currentSrc) && !/^https:\/\/encrypted-tbn\d+\.gstatic\.com\/images\?/.test(i.currentSrc)) continue;
      seen.add(id);
      rows.push({title: i.alt.slice(0,160), url:i.currentSrc});
      if (rows.length === 8) break;
    }
    return rows;
  });
  if (!page) console.log('GEOSPAN:blocked');
  else {
    const {frameTree} = await p.cdp('Page.getFrameTree');
    for (const item of page) {
      if (item.url.startsWith('data:')) {
        if (item.url.length < 1000000) console.log('GEOSPAN:'+JSON.stringify([item.title,item.url.split(',')[1]]));
        continue;
      }
      const r = await p.cdp('Page.getResourceContent', {frameId:frameTree.frame.id, url:item.url}).catch(()=>null);
      if (r?.base64Encoded && r.content.length < 1000000) console.log('GEOSPAN:'+JSON.stringify([item.title,r.content]));
    }
  }
} finally { await task.finish({keep:[]}); }
'''

MAX_REFERENCE_IMAGES = 8
MAX_PHOTO_BYTES = 8 * 1024 * 1024
MAX_PHOTO_TOTAL_BYTES = 16 * 1024 * 1024
MAX_PHOTO_PIXELS = 24_000_000

_cache: OrderedDict[tuple[str, str], tuple[float, list[dict[str, str]]]] = OrderedDict()
_lock = threading.Lock()
_search = threading.Lock()
_next_search = 0.0
_blocked = False


def _key(query: str, max_length: int = 500) -> str:
    if not isinstance(query, str) or not query.strip() or len(query) > max_length:
        raise ValueError(f'Enter a prompt of up to {max_length} characters.')
    return query.strip()


def _lookup(query: str, source: str) -> list[dict[str, str]] | None:
    with _lock:
        cache_key = (query, source)
        entry = _cache.get(cache_key)
        if entry and time.monotonic() < entry[0]:
            _cache.move_to_end(cache_key)
            return entry[1]
        _cache.pop(cache_key, None)
    return None


def _remember(query: str, source: str, rows: list[dict[str, str]]) -> None:
    with _lock:
        cache_key = (query, source)
        _cache[cache_key] = (time.monotonic() + (1200 if rows else 30), rows)
        _cache.move_to_end(cache_key)
        while len(_cache) > 16:
            _cache.popitem(last=False)


def _thumbnail(data: bytes, title: str, source: str, max_pixels: int) -> dict[str, str]:
    # Validate actual file contents and discard metadata in the resulting JPEG.
    try:
        with Image.open(io.BytesIO(data), formats=['JPEG', 'PNG', 'WEBP']) as im:
            if im.width * im.height > max_pixels or getattr(im, 'n_frames', 1) != 1:
                raise ValueError('Choose a still photo within the pixel limit.')
            im.verify()
        with Image.open(io.BytesIO(data), formats=['JPEG', 'PNG', 'WEBP']) as im:
            im.thumbnail((448, 448))
            buf = io.BytesIO()
            ImageOps.exif_transpose(im).convert('RGB').save(buf, 'JPEG', quality=89)
    except (ValueError, OSError, Image.DecompressionBombError, SyntaxError) as exc:
        raise ValueError('Choose a readable, still JPEG, PNG or WebP photo within the pixel limit.') from exc
    return dict(id=secrets.token_urlsafe(18), title=title[:160], source=source,
                thumbnail='data:image/jpeg;base64,' + base64.b64encode(buf.getvalue()).decode('ascii'))


def local_images(query: str, photos: list[str]) -> list[dict[str, str]]:
    key = _key(query)
    if not isinstance(photos, list) or not 1 <= len(photos) <= MAX_REFERENCE_IMAGES:
        raise ValueError('Choose one to eight local photos.')
    rows = []
    total = 0
    for index, encoded in enumerate(photos, 1):
        if not isinstance(encoded, str) or len(encoded) > 4 * ((MAX_PHOTO_BYTES + 2) // 3):
            raise ValueError('Each photo must be at most 8 MB.')
        try:
            data = base64.b64decode(encoded, validate=True)
        except (ValueError, binascii.Error) as exc:
            raise ValueError('Invalid photo data.') from exc
        total += len(data)
        if not data or len(data) > MAX_PHOTO_BYTES or total > MAX_PHOTO_TOTAL_BYTES:
            raise ValueError('Photos must be at most 8 MB each and 16 MB in total.')
        rows.append(_thumbnail(data, f'Local photo {index}', 'local_photos', MAX_PHOTO_PIXELS))
    _remember(key, 'local_photos', rows)
    return rows


def _thumbnails(output: str) -> list[dict[str, str]]:
    global _blocked
    rows = []
    seen = set()
    for line in output.splitlines():
        if not line.startswith('GEOSPAN:'):
            continue
        if line == 'GEOSPAN:blocked':
            _blocked = True
            raise RuntimeError('Google needs verification. Image lookup paused. Local photos and text are available.')
        try:
            title, data = json.loads(line.removeprefix('GEOSPAN:'))
            if not isinstance(title, str) or not isinstance(data, str) or len(data) >= 1_000_000:
                continue
            row = _thumbnail(base64.b64decode(data, validate=True), title or 'Reference photo',
                             'google_images', 4_000_000)
        except (ValueError, binascii.Error, TypeError):
            continue
        if row['thumbnail'] not in seen:
            rows.append(row)
            seen.add(row['thumbnail'])
            if len(rows) == MAX_REFERENCE_IMAGES:
                break
    return rows


def _ego_cli() -> str | None:
    return shutil.which('ego-browser') or shutil.which(str(Path.home() / '.local/bin/ego-browser'))


def google_images_available() -> bool:
    return _ego_cli() is not None and not _blocked


def search_images(query: str) -> list[dict[str, str]]:
    global _next_search
    key = _key(query, 250)
    cached = _lookup(key, 'google_images')
    if cached is not None:
        return cached
    cli = _ego_cli()
    if cli is None:
        raise RuntimeError('Google Images requires ego-browser. Choose local photos or use text search.')
    with _search:
        cached = _lookup(key, 'google_images')
        if cached is not None:
            return cached
        if _blocked:
            raise RuntimeError('Google needs verification. Image lookup paused. Local photos and text are available.')
        time.sleep(max(0.0, _next_search - time.monotonic()))
        _next_search = time.monotonic() + 5.0
        url = 'https://www.google.com/search?' + urlencode(dict(udm=2, safe='active', q=key))
        try:
            proc = subprocess.run([cli, 'nodejs', '-e', _SCRIPT.replace('SEARCH_URL', json.dumps(url))],
                                  capture_output=True, text=True, timeout=50, check=True)
        except (OSError, subprocess.SubprocessError) as exc:
            raise RuntimeError('Could not open Google Images locally. Choose local photos or use text search.') from exc
        rows = _thumbnails(proc.stdout + '\n' + proc.stderr)
        _remember(key, 'google_images', rows)
        return rows


def selected_images(query: str, ids: list[str]) -> tuple[list[Image.Image], str]:
    if not isinstance(ids, list) or len(ids) > MAX_REFERENCE_IMAGES or not all(isinstance(i, str) for i in ids) or len(set(ids)) != len(ids):
        raise ValueError('Choose up to eight distinct photos.')
    if not ids:
        return [], 'none'
    key = _key(query)
    rows = {r['id']: r for source in ('local_photos', 'google_images')
            for r in _lookup(key, source) or []}
    if any(i not in rows for i in ids):
        raise ValueError('These photos expired or belong to a different prompt. Choose them again.')
    sources = {rows[i]['source'] for i in ids}
    photos = [Image.open(io.BytesIO(base64.b64decode(rows[i]['thumbnail'].split(',', 1)[1]))).convert('RGB') for i in ids]
    return photos, sources.pop() if len(sources) == 1 else 'mixed'
