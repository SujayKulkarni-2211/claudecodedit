#!/usr/bin/env python3
"""Stage 2: group faces into people, find duplicates, auto-chapter, pick video
highlight windows, and draw contact sheets for review.

Usage:  python3 -I sheets.py <work_dir>

Writes <work_dir>/review/ :
  summary.json        compact per-item data (what the planner and reviewer need)
  people.jpg          one row per detected person (P01, P02 ...) with face crops
  chapter_XX_N.jpg    contact sheets of every photo / video, chapter by chapter
and <work_dir>/review.zip  (the small file to upload to the chat)
"""
import sys, json, math, zipfile, datetime as dt
from pathlib import Path
from collections import defaultdict, Counter

import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
FONT = str(HERE / 'fonts' / 'Poppins-SemiBold.ttf')
CHAPTER_GAP_HOURS = 3.0       # a gap this long between shots starts a new chapter
DUP_HAMMING = 8               # perceptual-hash distance that counts as "same shot"
DUP_WINDOW_MIN = 10           # ...only if taken within this many minutes


def font(sz):
    try:
        return ImageFont.truetype(FONT, sz)
    except Exception:
        return ImageFont.load_default()


def hamming(a, b):
    return bin(a ^ b).count('1')


# ---------------------------------------------------------------- people
def cluster_people(work, items_by_id):
    import dlib
    z = np.load(work / 'faces.npz', allow_pickle=False)
    enc = z['enc']
    if len(enc) == 0:
        return {}, {}
    labels = dlib.chinese_whispers_clustering([dlib.vector(e.astype(float).tolist()) for e in enc], 0.5)
    labels = np.array(labels)
    counts = Counter(labels.tolist())
    min_size = max(3, int(0.01 * len(enc)))
    keep = [l for l, c in counts.most_common() if c >= min_size]
    rename = {l: f'P{k + 1:02d}' for k, l in enumerate(keep)}
    item_people = defaultdict(set)
    person_faces = defaultdict(list)          # person -> list of (item_id, t, face_idx)
    for i, l in enumerate(labels):
        if l not in rename:
            continue
        p = rename[l]
        oid, ot, of = str(z['owner_id'][i]), float(z['owner_t'][i]), int(z['owner_face'][i])
        item_people[oid].add(p)
        person_faces[p].append((oid, ot, of))
        # remember which person each image face is
        it = items_by_id.get(oid)
        if it is not None and it['kind'] == 'image' and of >= 0 and of < len(it.get('faces', [])):
            it['faces'][of]['person'] = p
        if it is not None and it['kind'] == 'video':
            it.setdefault('_vperson', []).append((ot, p))
    return {k: sorted(v) for k, v in item_people.items()}, person_faces


# ---------------------------------------------------------------- quality
def quality(it):
    if it['kind'] == 'image':
        s = math.log1p(it['sharp'])
        b = it['bright']
        q = (s - 4.5) / 1.5
        if b < 45 or b > 215:
            q -= 0.8
        nf = len(it['faces'])
        q += 0.3 if nf >= 1 else 0
        q += 0.4 if nf >= 4 else 0
        if max(it['w'], it['h']) < 900:
            q -= 0.6
        return round(float(q), 3)
    return 0.0


def video_windows(it, win_s=2.2):
    """Score sliding windows over the samples; return up to 2 best, non-overlapping."""
    S = it.get('samples') or []
    dur = it.get('duration') or 0
    if dur < 1.2 or not S:
        return []
    sharp = np.array([math.log1p(s['sharp']) for s in S])
    sharp = (sharp - sharp.mean()) / (sharp.std() + 1e-6)
    motion = np.array([s['motion'] for s in S])
    bright = np.array([s['bright'] for s in S])
    faces_at = defaultdict(int)
    for s in S:
        faces_at[s['t']] = len(s['faces'])
    ts = np.array([s['t'] for s in S])
    # movement matters most: dancing beats people standing still
    score = 0.5 * sharp + 0.6 * np.minimum(motion, 15) / 4.0 - 1.0 * ((bright < 40) | (bright > 220))
    fscore = np.array([faces_at.get(t, 0) for t in ts], dtype=float)
    # spread face evidence to neighbours (faces were only checked every ~2 s)
    if len(fscore) > 2:
        fscore = np.maximum(fscore, np.convolve(fscore, [1, 1, 1], 'same') / 2)
    score = score + 0.4 * np.minimum(fscore, 5)
    wins = []
    w = min(win_s, max(0.8, dur - 0.2))
    starts = np.arange(0, max(dur - w, 0) + 1e-6, 0.5)
    cand = []
    for st in starts:
        m = (ts >= st - 0.25) & (ts <= st + w)
        if m.any():
            cand.append((float(score[m].mean()), float(st)))
    cand.sort(reverse=True)
    n_max = 2 if dur > 20 else 1
    for sc, st in cand:
        if all(abs(st - o['start']) > w + 1.0 for o in wins):
            wins.append({'start': round(st, 2), 'len': round(w, 2), 'score': round(sc, 3)})
        if len(wins) >= n_max:
            break
    return wins


# ---------------------------------------------------------------- chapters
def auto_chapters(items):
    folders = sorted({it['folder'] for it in items})
    if len(folders) > 1:
        order = sorted(folders, key=lambda f: min(it['time'] for it in items if it['folder'] == f))
        return {it['id']: order.index(it['folder']) for it in items}, order
    srt = sorted(items, key=lambda it: it['time'])
    ch, out, prev = 0, {}, None
    for it in srt:
        t = dt.datetime.fromisoformat(it['time'])
        if prev is not None and (t - prev).total_seconds() > CHAPTER_GAP_HOURS * 3600:
            ch += 1
        out[it['id']] = ch
        prev = t
    names = [f'Chapter {k + 1}' for k in range(ch + 1)]
    return out, names


# ---------------------------------------------------------------- drawing
def thumb_of(it, size):
    if it['kind'] == 'image':
        img = cv2.imread(it['cache'])
    else:
        w = (it.get('windows') or [{'start': 0}])[0]
        S = it.get('samples') or []
        best = min(S, key=lambda s: abs(s['t'] - (w['start'] + 0.5))) if S else None
        img = cv2.imread(best['frame']) if best else None
    if img is None:
        img = np.full((size, size, 3), 40, np.uint8)
    h, w_ = img.shape[:2]
    s = size / max(h, w_)
    img = cv2.resize(img, (max(1, int(w_ * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
    can = np.full((size, size, 3), 25, np.uint8)
    y0, x0 = (size - img.shape[0]) // 2, (size - img.shape[1]) // 2
    can[y0:y0 + img.shape[0], x0:x0 + img.shape[1]] = img
    return Image.fromarray(cv2.cvtColor(can, cv2.COLOR_BGR2RGB))


def sheet(items, path, cols=8, size=230, title=''):
    lab = 44
    rows = math.ceil(len(items) / cols)
    W, H = cols * size, rows * (size + lab) + 60
    im = Image.new('RGB', (W, H), (12, 14, 24))
    d = ImageDraw.Draw(im)
    d.text((12, 12), title, fill=(255, 200, 60), font=font(30))
    f = font(17)
    for k, it in enumerate(items):
        r, c = divmod(k, cols)
        x, y = c * size, 60 + r * (size + lab)
        im.paste(thumb_of(it, size - 6), (x + 3, y + 3))
        t = it['time'][5:16].replace('T', ' ')
        tag = it['id']
        if it['kind'] == 'video':
            tag += f" VID {it.get('duration', 0):.0f}s"
        if it.get('dup_of'):
            tag += ' dup'
        ppl = ','.join(it.get('people', [])[:4])
        d.text((x + 6, y + size - 2), f'{tag}  {t}', fill=(235, 235, 235), font=f)
        d.text((x + 6, y + size + 19), ppl or f"faces:{it.get('n_faces', 0)}", fill=(150, 200, 255), font=font(15))
    im.save(path, quality=82)


def people_sheet(person_faces, items_by_id, path, per_row=10, size=110):
    persons = sorted(person_faces, key=lambda p: int(p[1:]))
    if not persons:
        return
    lab = 120
    W, H = lab + per_row * size, len(persons) * size + 10
    im = Image.new('RGB', (W, H), (12, 14, 24))
    d = ImageDraw.Draw(im)
    for r, p in enumerate(persons):
        y = 5 + r * size
        d.text((8, y + 30), f'{p}\n{len(person_faces[p])} seen', fill=(255, 200, 60), font=font(20))
        shown = 0
        for (oid, ot, of) in person_faces[p]:
            it = items_by_id[oid]
            if it['kind'] != 'image' or of < 0:
                continue
            img = cv2.imread(it['cache'])
            if img is None:
                continue
            t, rr, b, l = it['faces'][of]['box']
            h, w = img.shape[:2]
            cy, cx = (t + b) / 2 * h, (l + rr) / 2 * w
            half = max((b - t) * h, (rr - l) * w) * 0.8
            y0, y1 = int(max(0, cy - half)), int(min(h, cy + half))
            x0, x1 = int(max(0, cx - half)), int(min(w, cx + half))
            crop = img[y0:y1, x0:x1]
            if crop.size == 0:
                continue
            crop = cv2.resize(crop, (size - 4, size - 4), interpolation=cv2.INTER_AREA)
            im.paste(Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)), (lab + shown * size + 2, y + 2))
            shown += 1
            if shown >= per_row:
                break
    im.save(path, quality=85)


# ---------------------------------------------------------------- main
def main():
    work = Path(sys.argv[1])
    man = json.load(open(work / 'manifest.json'))
    items = [it for it in man['items'] if 'error' not in it]
    by_id = {it['id']: it for it in items}

    item_people, person_faces = cluster_people(work, by_id)
    for it in items:
        it['people'] = item_people.get(it['id'], [])
        it['n_faces'] = len(it['faces']) if it['kind'] == 'image' else max([len(s['faces']) for s in it.get('samples', [])] or [0])
        it['q'] = quality(it)
        if it['kind'] == 'video':
            it['windows'] = video_windows(it)
            wp = defaultdict(set)
            for (t, p) in it.pop('_vperson', []):
                for k, w in enumerate(it['windows']):
                    if w['start'] - 1.0 <= t <= w['start'] + w['len'] + 1.0:
                        wp[k].add(p)
            for k, w in enumerate(it['windows']):
                w['people'] = sorted(wp[k])

    # near-duplicates: keep the best of each burst of similar shots
    imgs = sorted([it for it in items if it['kind'] == 'image'], key=lambda it: it['time'])
    for k, a in enumerate(imgs):
        if a.get('dup_of'):
            continue
        ta = dt.datetime.fromisoformat(a['time'])
        for b in imgs[k + 1:k + 15]:
            if b.get('dup_of'):
                continue
            if (dt.datetime.fromisoformat(b['time']) - ta).total_seconds() > DUP_WINDOW_MIN * 60:
                break
            if hamming(a['phash'], b['phash']) <= DUP_HAMMING:
                keep, drop = (a, b) if a['q'] >= b['q'] else (b, a)
                drop['dup_of'] = keep['id']
                if drop is a:
                    break

    chap, names = auto_chapters(items)
    for it in items:
        it['chapter'] = chap[it['id']]

    rev = work / 'review'
    rev.mkdir(exist_ok=True)
    summary = {'chapters': names, 'people': {p: len(v) for p, v in person_faces.items()}, 'items': []}
    for it in sorted(items, key=lambda it: it['time']):
        rec = {k: it.get(k) for k in ('id', 'kind', 'rel', 'folder', 'time', 'time_src', 'w', 'h', 'q',
                                       'n_faces', 'people', 'chapter', 'dup_of', 'duration', 'windows')}
        rec = {k: v for k, v in rec.items() if v not in (None, [], '')}
        summary['items'].append(rec)
    json.dump(summary, open(rev / 'summary.json', 'w'), indent=1)

    # enriched manifest for the renderer
    json.dump(man, open(work / 'manifest.json', 'w'), indent=1, default=str)

    people_sheet(person_faces, by_id, rev / 'people.jpg')
    per_sheet = 48
    for c, name in enumerate(names):
        ch_items = sorted([it for it in items if it['chapter'] == c], key=lambda it: it['time'])
        for s in range(0, len(ch_items), per_sheet):
            part = ch_items[s:s + per_sheet]
            sheet(part, rev / f'chapter_{c + 1:02d}_{s // per_sheet + 1}.jpg',
                  title=f'{name}  ({len(ch_items)} items)  part {s // per_sheet + 1}')

    zpath = work / 'review.zip'
    with zipfile.ZipFile(zpath, 'w', zipfile.ZIP_DEFLATED) as z:
        for f in sorted(rev.iterdir()):
            z.write(f, f.name)
    n_dup = sum(1 for it in items if it.get('dup_of'))
    print(f'{len(items)} items, {len(person_faces)} people, {len(names)} chapters, {n_dup} near-duplicates')
    print(f'review zip: {zpath}  ({zpath.stat().st_size / 1e6:.1f} MB)')


if __name__ == '__main__':
    main()
