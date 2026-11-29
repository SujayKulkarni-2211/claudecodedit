#!/usr/bin/env python3
"""Stage 1: ingest a zip of photos + videos and analyse everything.

Usage:  python3 -I analyze.py <zip_or_folder> <work_dir>

Outputs in <work_dir>:
  raw/            extracted originals (never modified)
  cache/          resized, orientation-fixed JPGs used for rendering
  vframes/<id>/   1-fps-ish sample frames of each video (for analysis / sheets)
  manifest.json   one record per photo / video
  faces.npz       128-d face encodings + where each face was seen
"""
import sys, os, re, json, zipfile, subprocess, zlib, datetime as dt
from pathlib import Path
from multiprocessing import Pool

import numpy as np
import cv2
from PIL import Image, ImageOps

try:
    import pillow_heif
    pillow_heif.register_heif_opener()
except Exception:
    pass

IMG_EXT = {'.jpg', '.jpeg', '.png', '.heic', '.heif', '.webp'}
VID_EXT = {'.mp4', '.mov', '.m4v', '.3gp', '.mkv', '.avi'}
CACHE_LONG = 2400          # long side of cached render images
ANALYSE_LONG = 1000        # long side used for face detection
VIDEO_MAX_SECONDS = None   # no length limit: long videos are kept, only a short slice is ever used
VIDEO_SKIP_WORDS = ('eyelusion',)   # filename words for videos to leave out entirely
VIDEO_FACES = False        # quick mode: videos are scored on motion/sharpness only
IST = dt.timezone(dt.timedelta(hours=5, minutes=30))


# ---------------------------------------------------------------- ingest
def safe_extract(zip_path, dest):
    dest = Path(dest).resolve()
    with zipfile.ZipFile(zip_path) as z:
        for m in z.infolist():
            name = m.filename
            if m.is_dir() or '__MACOSX' in name or Path(name).name.startswith('.'):
                continue
            target = (dest / name).resolve()
            if not str(target).startswith(str(dest) + os.sep):
                continue                      # zip-slip guard
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(m) as src, open(target, 'wb') as out:
                while True:
                    b = src.read(1 << 20)
                    if not b:
                        break
                    out.write(b)
            # keep the zip's own timestamp as a last-resort capture time
            try:
                t = dt.datetime(*m.date_time).timestamp()
                os.utime(target, (t, t))
            except Exception:
                pass


def list_media(root):
    files = []
    for p in sorted(Path(root).rglob('*')):
        if p.is_file():
            ext = p.suffix.lower()
            if ext in IMG_EXT:
                files.append(('image', p))
            elif ext in VID_EXT:
                files.append(('video', p))
    return files


# ---------------------------------------------------------------- time
FN_PATTERNS = [
    re.compile(r'(20\d{2})(\d{2})(\d{2})[_\-T ]?(\d{2})(\d{2})(\d{2})'),   # IMG_20251123_143012
    re.compile(r'(20\d{2})-(\d{2})-(\d{2})[ _\-at]+(\d{2})[.\-](\d{2})[.\-](\d{2})'),  # 2025-11-23 at 14.30.12
    re.compile(r'(20\d{2})(\d{2})(\d{2})'),                               # IMG-20251123-WA0012 (date only)
]


def time_from_name(name):
    for pat in FN_PATTERNS:
        m = pat.search(name)
        if m:
            g = [int(x) for x in m.groups()]
            try:
                if len(g) == 6:
                    return dt.datetime(*g), 'filename'
                return dt.datetime(g[0], g[1], g[2], 12, 0, 0), 'filename-date'
            except ValueError:
                pass
    return None, None


def sidecar_time(path):
    """Google Photos / Takeout exports keep the capture time in a JSON next to the file."""
    p = Path(path)
    cands = [p.with_name(p.name + '.json'), p.with_name(p.name + '.supplemental-metadata.json')]
    cands += list(p.parent.glob(p.name[:40] + '*.json'))
    for c in cands:
        try:
            if c.is_file():
                j = json.load(open(c))
                ts = int((j.get('photoTakenTime') or {}).get('timestamp') or 0)
                if ts > 0:
                    return dt.datetime.fromtimestamp(ts, IST).replace(tzinfo=None), 'takeout-json'
        except Exception:
            pass
    return None, None


def image_time(img, path):
    try:
        ex = img.getexif()
        sub = ex.get_ifd(0x8769)
        for v in (sub.get(36867), sub.get(36868), ex.get(306)):
            if v:
                return dt.datetime.strptime(str(v).strip()[:19], '%Y:%m:%d %H:%M:%S'), 'exif'
    except Exception:
        pass
    t, src = sidecar_time(path)
    if t:
        return t, src
    t, src = time_from_name(path.name)
    if t:
        return t, src
    return dt.datetime.fromtimestamp(path.stat().st_mtime), 'mtime'


def ffprobe(path):
    out = subprocess.run(['ffprobe', '-v', 'quiet', '-print_format', 'json', '-show_format',
                          '-show_streams', str(path)], capture_output=True, text=True)
    return json.loads(out.stdout or '{}')


def video_time(info, path):
    tags = (info.get('format') or {}).get('tags') or {}
    v = tags.get('com.apple.quicktime.creationdate')
    if v:
        try:
            return dt.datetime.fromisoformat(v.replace('Z', '+00:00')).astimezone(IST).replace(tzinfo=None), 'qt-creationdate'
        except Exception:
            pass
    v = tags.get('creation_time')
    if v:
        try:
            # creation_time is UTC; the trip was in India, so show it in IST
            return dt.datetime.fromisoformat(v.replace('Z', '+00:00')).astimezone(IST).replace(tzinfo=None), 'creation_time'
        except Exception:
            pass
    t, src = sidecar_time(path)
    if t:
        return t, src
    t, src = time_from_name(path.name)
    if t:
        return t, src
    return dt.datetime.fromtimestamp(path.stat().st_mtime), 'mtime'


# ---------------------------------------------------------------- metrics
def sharpness(gray):
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def phash_int(gray):
    small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    d = cv2.dct(small)[:8, :8]
    med = np.median(d[1:].ravel()) if d.size else 0
    bits = (d > med).ravel()
    return int(''.join('1' if b else '0' for b in bits), 2)


def faces_in(rgb):
    """Return list of (box_norm[top,right,bottom,left], encoding128)."""
    import face_recognition
    h, w = rgb.shape[:2]
    locs = face_recognition.face_locations(rgb, number_of_times_to_upsample=1, model='hog')
    if not locs:
        return []
    encs = face_recognition.face_encodings(rgb, locs, num_jitters=1)
    out = []
    for (t, r, b, l), e in zip(locs, encs):
        out.append(([t / h, r / w, b / h, l / w], e.astype(np.float32)))
    return out


def resize_long(arr, long_side):
    h, w = arr.shape[:2]
    s = long_side / max(h, w)
    if s >= 1:
        return arr
    return cv2.resize(arr, (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_AREA)


# ---------------------------------------------------------------- per item
def analyse_image(args):
    idx, path, raw_root, work = args
    iid = f'i{idx:04d}'
    try:
        img = Image.open(path)
        t, tsrc = image_time(img, path)
        img = ImageOps.exif_transpose(img).convert('RGB')
    except Exception as e:
        return {'id': iid, 'kind': 'image', 'src': str(path), 'error': repr(e)}
    rgb = np.asarray(img)
    h, w = rgb.shape[:2]
    cache = resize_long(rgb, CACHE_LONG)
    cpath = Path(work) / 'cache' / f'{iid}.jpg'
    cv2.imwrite(str(cpath), cv2.cvtColor(cache, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
    small = resize_long(rgb, ANALYSE_LONG)
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    g800 = resize_long(gray, 800)
    fcs = faces_in(np.ascontiguousarray(small))
    rel = Path(path).relative_to(raw_root)
    return {
        'id': iid, 'kind': 'image', 'src': str(path), 'rel': str(rel),
        'folder': str(rel.parent) if str(rel.parent) != '.' else '',
        'time': t.isoformat(), 'time_src': tsrc,
        'w': w, 'h': h, 'cache': str(cpath),
        'sharp': sharpness(g800), 'bright': float(gray.mean()),
        'phash': phash_int(gray),
        'faces': [{'box': b} for b, _ in fcs],
        '_encs': [e for _, e in fcs],
    }


def analyse_video(args):
    idx, path, raw_root, work = args
    vid = f'v{idx:04d}'
    info = ffprobe(path)
    rel = Path(path).relative_to(raw_root)
    vs = [s for s in info.get('streams', []) if s.get('codec_type') == 'video']
    if not vs:
        return {'id': vid, 'kind': 'video', 'src': str(path), 'error': 'no video stream'}
    dur = float((info.get('format') or {}).get('duration') or vs[0].get('duration') or 0)
    t, tsrc = video_time(info, path)
    fdir = Path(work) / 'vframes' / f'{vid}_{zlib.crc32(str(path).encode()):08x}'   # unique per source file
    fdir.mkdir(parents=True, exist_ok=True)
    step = 0.5 if dur <= 20 else (1.0 if dur <= 90 else 2.0)   # sparser sampling for long videos
    # ffmpeg auto-rotates, so frames come out upright
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', str(path), '-vf',
                    f"fps=1/{step},scale='if(gt(iw,ih),640,-2)':'if(gt(iw,ih),-2,640)'",
                    '-q:v', '4', str(fdir / '%05d.jpg')], check=False)
    frames = sorted(fdir.glob('*.jpg'))
    samples, encs, prev = [], [], None
    face_every = max(1, int(round(2.0 / step)))     # faces every ~2 s
    for k, fp in enumerate(frames):
        bgr = cv2.imread(str(fp))
        if bgr is None:
            continue
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        g = cv2.resize(gray, (160, int(160 * gray.shape[0] / gray.shape[1])))
        motion = float(np.abs(g.astype(np.float32) - prev).mean()) if prev is not None and prev.shape == g.shape else 0.0
        prev = g.astype(np.float32)
        rec = {'t': round(k * step, 2), 'frame': str(fp), 'sharp': sharpness(gray),
               'bright': float(gray.mean()), 'motion': motion, 'faces': []}
        if VIDEO_FACES and k % face_every == 0:
            fcs = faces_in(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            rec['faces'] = [{'box': b} for b, _ in fcs]
            encs.extend((rec['t'], e) for _, e in fcs)
        samples.append(rec)
    h, w = (cv2.imread(str(frames[0])).shape[:2]) if frames else (0, 0)
    return {
        'id': vid, 'kind': 'video', 'src': str(path), 'rel': str(rel),
        'folder': str(rel.parent) if str(rel.parent) != '.' else '',
        'time': t.isoformat(), 'time_src': tsrc, 'duration': dur,
        'w': w, 'h': h, 'has_audio': any(s.get('codec_type') == 'audio' for s in info.get('streams', [])),
        'samples': samples, '_vencs': encs,
    }


# ---------------------------------------------------------------- main
def main():
    src, work = Path(sys.argv[1]), Path(sys.argv[2])
    for d in ('raw', 'cache', 'vframes'):
        (work / d).mkdir(parents=True, exist_ok=True)
    raw = work / 'raw'
    if src.is_file() and src.suffix.lower() == '.zip':
        if not any(raw.iterdir()):
            print('extracting', src)
            safe_extract(src, raw)
        root = raw
    else:
        root = src
    media = list_media(root)
    imgs = [p for k, p in media if k == 'image']
    vids_all = [p for k, p in media if k == 'video']
    vids, skipped = [], []
    for p in vids_all:
        if any(w in p.name.lower() for w in VIDEO_SKIP_WORDS):
            skipped.append((p.name, 'skip-word')); continue
        d = float((ffprobe(p).get('format') or {}).get('duration') or 0)
        if VIDEO_MAX_SECONDS and d > VIDEO_MAX_SECONDS:
            skipped.append((p.name, f'{d:.0f}s long')); continue
        vids.append(p)
    print(f'found {len(imgs)} images, {len(vids_all)} videos -> analysing {len(vids)} short videos, '
          f'skipping {len(skipped)}')

    # per-item results are saved as they finish, so an interrupted run resumes where it stopped
    done_dir = work / 'done'
    done_dir.mkdir(exist_ok=True)
    import pickle

    def run(fn, jobs, label):
        out, todo = [], []
        for job in jobs:
            f = done_dir / f'{label[0]}{job[0]:04d}.pkl'
            if f.exists():
                out.append(pickle.load(open(f, 'rb')))
            else:
                todo.append(job)
        if out:
            print(f'  {label}: {len(out)} already done, {len(todo)} to go', flush=True)
        if todo:
            with Pool(max(1, os.cpu_count() or 1)) as pool:
                for n, r in enumerate(pool.imap(fn, todo, chunksize=1)):
                    pickle.dump(r, open(done_dir / f"{r['id']}.pkl", 'wb'))
                    out.append(r)
                    if n % 25 == 0 or n + 1 == len(todo):
                        print(f'  {label} {n + 1}/{len(todo)}', flush=True)
        return out

    items = run(analyse_image, [(i, p, root, work) for i, p in enumerate(imgs)], 'images')
    items += run(analyse_video, [(i, p, root, work) for i, p in enumerate(vids)], 'videos')

    # gather face encodings into one array
    E, owner = [], []
    for it in items:
        for fi, e in enumerate(it.pop('_encs', []) or []):
            E.append(e); owner.append((it['id'], -1.0, fi))
        for (t, e) in it.pop('_vencs', []) or []:
            E.append(e); owner.append((it['id'], t, -1))
    np.savez(work / 'faces.npz', enc=np.array(E, dtype=np.float32).reshape(-1, 128),
             owner_id=np.array([o[0] for o in owner]), owner_t=np.array([o[1] for o in owner]),
             owner_face=np.array([o[2] for o in owner]))
    with open(work / 'manifest.json', 'w') as f:
        json.dump({'root': str(root), 'items': items}, f, indent=1, default=str)
    errs = [it for it in items if 'error' in it]
    print(f'done: {len(items)} items, {len(E)} faces, {len(errs)} unreadable')
    for e in errs[:20]:
        print('  unreadable:', e['src'], e['error'])


if __name__ == '__main__':
    main()
