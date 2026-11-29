#!/usr/bin/env python3
"""Stage 3: plan the edit on a beat grid and render the montage.

Usage:
  python3 -I render.py <work_dir> <plan.json> <out.mp4> [--preview]

plan.json (every key optional):
{
  "title": "GOODWINSUN", "subtitle": "...", "end_title": "...", "end_sub": "...",
  "format": "9:16" | "16:9" | "4:5" | "1:1",   "height": 1920,  "fps": 30,
  "seconds": 90,            # target length
  "bpm": 120, "first_beat": 0.0,           # tempo grid of the chosen song...
  "audio": "/path/song.mp3", "audio_start": 62.0,   # ...or the song itself (exact beats)
  "density": 1.1,           # photos per beat to aim for (higher = faster montage)
  "clip_share": 0.22,       # share of each chapter given to video clips
  "chapters": [ {"title": "...", "sub": "...", "auto": [0, 1]} | {"title": ..., "ids": [...]} ],
  "captions": {"i0123": "text"},  "hero": ["i0012"], "must": [], "exclude": [],
  "ignore_people": ["P17"],
  "accent": "#FFB800", "dark": "#0B1026", "seed": 7
}
"""
import sys, os, json, math, random, subprocess, zlib, datetime as dt
from pathlib import Path
from collections import defaultdict

import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
F_TITLE = str(HERE / 'fonts' / 'BebasNeue-Regular.ttf')
F_BOLD = str(HERE / 'fonts' / 'Poppins-Bold.ttf')
F_SEMI = str(HERE / 'fonts' / 'Poppins-SemiBold.ttf')
F_XBOLD = str(HERE / 'fonts' / 'Poppins-ExtraBold.ttf')


def hex2bgr(h):
    h = h.lstrip('#')
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return (b, g, r)


def ease(u):
    u = min(1.0, max(0.0, u))
    return u * u * (3 - 2 * u)


def ease_out(u):
    u = min(1.0, max(0.0, u))
    return 1 - (1 - u) ** 3


# ================================================================ beat grid
class Beats:
    def __init__(self, cfg, seconds):
        self.audio = cfg.get('audio')
        if cfg.get('beat_times'):
            self.audio = None
        if self.audio and not os.path.exists(self.audio):
            print(f'note: {self.audio} not found - using the {cfg.get("bpm", 120)} bpm grid instead')
            self.audio = None
        if self.audio:
            import librosa
            st = float(cfg.get('audio_start', 0))
            y, sr = librosa.load(self.audio, sr=22050, offset=st, duration=seconds + 10)
            tempo, bt = librosa.beat.beat_track(y=y, sr=sr, units='time')
            bt = np.asarray(bt, dtype=float)
            if len(bt) < 8:
                raise SystemExit('could not find a steady beat in the audio section')
            period = float(np.median(np.diff(bt)))
            self.bpm = 60.0 / period
            extra = np.arange(1, int((seconds + 10 - bt[-1]) / period) + 2) * period + bt[-1]
            self.t = np.concatenate([bt, extra])
        elif cfg.get('beat_times'):
            # exact beats measured from the song (seconds from the start of the song cut)
            bt = np.asarray(cfg['beat_times'], dtype=float)
            period = float(np.median(np.diff(bt)))
            self.bpm = 60.0 / period
            extra = np.arange(1, int((seconds + 10 - bt[-1]) / period) + 2) * period + bt[-1]
            self.t = np.concatenate([bt, extra])
        else:
            self.bpm = float(cfg.get('bpm', 120))
            fb = float(cfg.get('first_beat', 0.0))
            period = 60.0 / self.bpm
            self.t = fb + np.arange(0, int(seconds / period) + 64) * period
        self.period = 60.0 / self.bpm
        self.count = int(np.searchsorted(self.t, seconds))

    def time(self, x):
        """Time of (fractional) beat index x."""
        i = int(math.floor(x))
        f = x - i
        if i + 1 >= len(self.t):
            return float(self.t[-1] + (x - (len(self.t) - 1)) * self.period)
        if i < 0:
            return float(self.t[0] + x * self.period)
        return float(self.t[i] + f * (self.t[i + 1] - self.t[i]))


# ================================================================ planning
class Planner:
    def __init__(self, man, cfg, beats):
        self.cfg, self.beats = cfg, beats
        self.rng = random.Random(cfg.get('seed', 7))
        ign = set(cfg.get('ignore_people', []))
        excl = set(cfg.get('exclude', []))
        self.items = {}
        excl_dates = tuple(cfg.get('exclude_dates', []))
        for it in man['items']:
            if 'error' in it or it['id'] in excl:
                continue
            if excl_dates and it['time'].startswith(excl_dates):
                continue
            rp = cfg.get('require_people')
            if rp and it['kind'] == 'image' and rp[0] <= it['time'] < rp[1] \
                    and not it.get('people') and not it.get('n_faces') and it['id'] not in cfg.get('must', []):
                continue
            it['people'] = [p for p in it.get('people', []) if p not in ign]
            self.items[it['id']] = it
        for k in ([cfg['flash']['item']] if cfg.get('flash') else []) + \
                 ([cfg['coin']['a'], cfg['coin']['b']] if cfg.get('coin') else []):
            self.items.pop(k, None)
        self.captions = cfg.get('captions', {})
        self.hero = set(cfg.get('hero', [])) | set(self.captions)
        self.must = set(cfg.get('must', [])) | self.hero
        self.exposure = defaultdict(float)
        self.clip_allow = set(cfg['clips']) if cfg.get('clips') else None
        self.clips_left = int(cfg.get('max_clips', 2))

    # ---------- chapters
    def chapters(self):
        spec = self.cfg.get('chapters')
        allit = sorted(self.items.values(), key=lambda it: it['time'])
        if not spec:
            n = max([it.get('chapter', 0) for it in allit] or [0]) + 1
            spec = [{'title': '', 'auto': [c]} for c in range(n)]
        out = []
        for c in spec:
            if 'ids' in c:
                ids = [i for i in c['ids'] if i in self.items]
            elif 'from' in c or 'to' in c:
                lo, hi = c.get('from', ''), c.get('to', '9999')
                ids = [it['id'] for it in allit if lo <= it['time'] < hi]
            else:
                autos = set(c.get('auto', []))
                ids = [it['id'] for it in allit if it.get('chapter', 0) in autos]
            ids.sort(key=lambda i: self.items[i]['time'])
            if ids:
                out.append({'title': c.get('title', ''), 'sub': c.get('sub', ''), 'ids': ids})
        return out

    # ---------- candidates
    def candidates(self, ids):
        imgs, clips = [], []
        for i in ids:
            it = self.items[i]
            if it['kind'] == 'image':
                if it.get('dup_of') and i not in self.must:
                    continue
                imgs.append({'kind': 'image', 'id': i, 'q': it.get('q', 0), 'people': it['people'],
                             'time': it['time'], 'n_faces': it.get('n_faces', 0), 'phash': it.get('phash')})
            else:
                if self.clip_allow is not None and i not in self.clip_allow:
                    continue
                if self.cfg.get('flash') and i == self.cfg['flash'].get('lead_clip'):
                    continue
                if i in {m['item'] for m in self.cfg.get('manual_clips', [])}:
                    continue
                for k, w in enumerate(it.get('windows') or []):
                    clips.append({'kind': 'clip', 'id': i, 'win': k, 'q': w['score'],
                                  'people': [p for p in w.get('people', []) if p not in self.cfg.get('ignore_people', [])],
                                  'time': it['time'], 'start': w['start'], 'len': w['len'],
                                  'n_faces': len(w.get('people', []))})
        return imgs, clips

    def gain(self, c, chosen_times, chosen=()):
        rep = sum(1.0 / (1.0 + self.exposure[p]) for p in c['people'])
        rep /= math.sqrt(max(1, len(c['people'])))
        # people already seen a lot pull a shot down, so the rarely-photographed get their turn
        over = sum(self.exposure[p] for p in c['people']) / max(1, len(c['people']))
        rare = sum(1.0 for p in c['people'] if self.exposure[p] < 3)
        g = c['q'] + 2.2 * rep - 0.06 * over + 1.5 * rare
        t = dt.datetime.fromisoformat(c['time'])
        for ot in chosen_times:
            if abs((t - ot).total_seconds()) < 20:
                g -= 0.6
        # same scene = taken within ~2 min and looks alike: strongly avoid repeats
        if c.get('phash') is not None:
            for oc in chosen:
                if oc.get('phash') is None:
                    continue
                dt_s = abs((t - dt.datetime.fromisoformat(oc['time'])).total_seconds())
                ham = bin(int(c['phash']) ^ int(oc['phash'])).count('1')
                if dt_s < 120 and ham <= 24:
                    g -= 2.5
                elif ham <= 12:
                    g -= 1.5
        if c['id'] in self.must:
            g += 100
        return g

    def select(self, cands, k):
        chosen, times = [], []
        pool = list(cands)
        while pool and len(chosen) < k:
            best = max(pool, key=lambda c: self.gain(c, times, chosen))
            pool.remove(best)
            chosen.append(best)
            times.append(dt.datetime.fromisoformat(best['time']))
            for p in best['people']:
                self.exposure[p] += 1.0
        return chosen

    # ---------- sequencing
    def plan(self):
        cfg, B = self.cfg, self.beats
        total = B.count - (B.count % 4)
        intro, outro = 8, int(self.cfg.get('outro_beats', 12))
        chs = self.chapters()
        body = max(16, total - intro - outro)
        weights = [math.sqrt(len(c['ids'])) for c in chs]
        budgets = [max(12, int(round(body * w / sum(weights) / 4)) * 4) for w in weights]
        while sum(budgets) > body and max(budgets) > 12:
            budgets[budgets.index(max(budgets))] -= 4
        while sum(budgets) < body:
            budgets[budgets.index(min(budgets))] += 4

        density = float(cfg.get('density', 1.1))
        clip_share = float(cfg.get('clip_share', 0.22))
        segs = [{'type': 'intro', 'start': 0, 'len': intro}]
        beat = intro
        for ci, (ch, bud) in enumerate(zip(chs, budgets)):
            imgs, clips = self.candidates(ch['ids'])
            n_clip = min(len(clips), int(clip_share * bud // 4), self.clips_left)
            clips_sel = self.select(clips, n_clip)
            self.clips_left -= len(clips_sel)
            img_beats = bud - 4 * len(clips_sel)
            k_img = min(len(imgs), max(1, int(round(density * img_beats))))
            imgs_sel = self.select(imgs, k_img)
            seq = sorted(imgs_sel + clips_sel, key=lambda c: (c['time'], c.get('start', 0)))
            # opener: the best group shot in the first third, moved to the front
            head = [c for c in seq[:max(1, len(seq) // 3)] if c['kind'] == 'image']
            if head:
                opener = max(head, key=lambda c: (c['n_faces'], c['q']))
                seq.remove(opener)
                seq.insert(0, opener)
            chseg = self.sequence(seq, beat, bud, ch, ci)
            fl = self.cfg.get('flash')
            self.insert_manual_clips(chseg, ci, beat, bud)
            if fl and int(fl.get('chapter', 0)) == ci:
                self.insert_flash(chseg, fl, beat + float(fl.get('at', 0.5)) * bud)
            segs.extend(chseg)
            beat += bud
        segs.append({'type': 'outro', 'start': beat, 'len': outro})
        return segs, chs

    def carve(self, chseg, j, L, newseg):
        """Place newseg (length L beats) so it ends where chseg[j] starts, trimming/removing earlier shots."""
        if len(chseg) < 2:
            return 0
        fs = chseg[j]['start'] if j < len(chseg) else chseg[-1]['start'] + chseg[-1]['len']
        lo = chseg[0]['start'] + chseg[0]['len']           # never eat the chapter opener
        cut = max(lo, fs - L)
        keep = []
        for sg in chseg[1:j]:
            if sg['start'] + sg['len'] <= cut + 1e-6:
                keep.append(sg)
            elif sg['start'] < cut - 0.49:
                sg['len'] = cut - sg['start']
                keep.append(sg)
            elif sg['start'] < cut:
                cut = sg['start']
        newseg = dict(newseg, start=cut, len=fs - cut)
        chseg[1:j] = keep + [newseg]
        return 1 + len(keep)

    def clip_beats(self, src_len, speed):
        return max(2.0, round((src_len / speed) / self.beats.period * 2) / 2)

    def insert_manual_clips(self, chseg, ci, beat0, bud):
        for mc in self.cfg.get('manual_clips', []):
            if int(mc.get('chapter', 0)) != ci or mc['item'] not in self.items:
                continue
            target = beat0 + float(mc.get('at', 0.5)) * bud
            j = next((k for k in range(1, len(chseg)) if chseg[k]['start'] >= target and chseg[k]['type'] != 'flash'),
                     len(chseg))
            L = self.clip_beats(float(mc['src_len']), float(mc.get('speed', 1)))
            self.carve(chseg, j, L, {'type': 'clip', 'item': mc['item'], 'win': 0, 'trans': 'zoom',
                                     'src_start': float(mc['src_start']), 'speed': float(mc.get('speed', 1)),
                                     'chapter_index': ci})

    def insert_flash(self, chseg, fl, target):
        L = float(fl.get('beats', 0.5))
        for j in range(1, len(chseg)):
            prev, cur = chseg[j - 1], chseg[j]
            if cur['start'] >= target and prev['type'] in ('single', 'clip') and prev['len'] >= L + 1:
                prev['len'] -= L
                chseg.insert(j, {'type': 'flash', 'items': [fl['item']], 'text': fl.get('text', ''),
                                 'start': cur['start'] - L, 'len': L, 'trans': 'cut'})
                lead = fl.get('lead_clip')
                if lead and lead in self.items:
                    if 'lead_src_start' in fl:
                        sp = float(fl.get('lead_speed', 1))
                        L = self.clip_beats(float(fl['lead_src_len']), sp)
                        extra = {'src_start': float(fl['lead_src_start']), 'speed': sp}
                    else:
                        L, extra = float(fl.get('lead_beats', 3)), {'realtime': True}
                    self.carve(chseg, j, L, dict({'type': 'clip', 'item': lead, 'win': 0, 'trans': 'zoom'}, **extra))
                return

    def sequence(self, seq, beat0, budget, ch, ci):
        out, b = [], 0.0
        imgs_left = sum(1 for c in seq if c['kind'] == 'image')
        clip_beats_left = 4 * sum(1 for c in seq if c['kind'] == 'clip')
        last = None
        i = 0
        while i < len(seq) and b < budget:
            c = seq[i]
            rem_beats = budget - b
            if c['kind'] == 'clip':
                L = min(4, rem_beats)
                out.append({'type': 'clip', 'item': c['id'], 'win': c['win'], 'start': beat0 + b, 'len': L,
                            'trans': 'fade'})
                b += L; clip_beats_left -= 4; i += 1; last = 'clip'
                continue
            img_beats = max(0.5, rem_beats - clip_beats_left)
            r = imgs_left / img_beats
            first = (len(out) == 0)
            cap = self.captions.get(c['id'])
            if first or ((c['id'] in self.hero) and img_beats >= 4 + 0.5 * (imgs_left - 1)):
                L = min(4, rem_beats)
                seg = {'type': 'single', 'items': [c['id']], 'len': L, 'caption': cap,
                       'trans': 'flash' if first else ('zoom' if last in ('burst', 'quick') else 'fade')}
                if first:
                    seg['chapter'] = {'title': ch['title'], 'sub': ch['sub']}
                    seg['caption'] = None if ch['title'] else cap
                take = 1
            elif r < 0.6:
                L = 4 if (r < 0.35 and self.rng.random() < 0.4) else 2
                seg = {'type': 'single', 'items': [c['id']], 'len': L, 'caption': cap,
                       'trans': 'zoom' if last in ('burst', 'quick') else 'fade'}
                take = 1
            elif r < 1.0:
                quick = self.rng.random() < (r - 0.5) / 0.5
                seg = {'type': 'single', 'items': [c['id']], 'len': 1 if quick else 2, 'caption': None,
                       'trans': 'cut' if quick else ('zoom' if last in ('burst', 'quick') else 'fade')}
                take = 1
            else:
                imgs_ahead = [x for x in seq[i:i + 4] if x['kind'] == 'image']
                choice = self.rng.random()
                n_avail = len(imgs_ahead)
                if r < 1.6 and n_avail >= 3 and last != 'grid' and choice < 0.22:
                    seg = {'type': 'grid', 'items': [x['id'] for x in imgs_ahead[:3]], 'len': 4, 'trans': 'cut'}
                elif n_avail >= 4 and (r >= 1.6 or choice < 0.75) and last != 'burst':
                    seg = {'type': 'burst', 'items': [x['id'] for x in imgs_ahead[:4]], 'len': 2, 'trans': 'cut'}
                else:
                    seg = {'type': 'single', 'items': [c['id']], 'len': 1, 'caption': None, 'trans': 'cut'}
                take = len(seg['items'])
                # consume in order, skipping any clip that sits between images
                picked = set(seg['items'])
                seq = seq[:i] + [x for x in seq[i:] if x['kind'] == 'clip' or x['id'] not in picked]
                seq[i:i] = [{'kind': 'image', 'id': x, 'q': 0, 'people': [], 'time': '', 'n_faces': 0, '_taken': True}
                            for x in seg['items']]
            seg['len'] = min(seg['len'], rem_beats)
            seg['start'] = beat0 + b
            seg['chapter_index'] = ci
            out.append(seg)
            b += seg['len']
            imgs_left -= take
            i += take
            last = seg['type'] if seg['type'] != 'single' else ('quick' if seg['len'] <= 1 else 'single')
        # pad: if the chapter ended early, stretch the slowest shots
        k = len(out) - 1
        while b < budget and out:
            s = out[k % len(out)]
            if s['type'] in ('single', 'clip') and s['len'] < 6:
                add = min(2, budget - b)
                s['len'] += add
                for t in out[(k % len(out)) + 1:]:
                    t['start'] += add
                b += add
            k -= 1
            if k < -4 * len(out):
                out[-1]['len'] += budget - b
                b = budget
        return out


# ================================================================ drawing helpers
class Text:
    """Pre-rendered RGBA text block that can be blended onto frames."""

    def __init__(self, lines, W, cfg, style):
        accent = cfg.get('accent', '#FFB800')
        dark = cfg.get('dark', '#0B1026')
        ar, ag, ab = (int(accent[1:3], 16), int(accent[3:5], 16), int(accent[5:7], 16))
        dr, dg, db = (int(dark[1:3], 16), int(dark[3:5], 16), int(dark[5:7], 16))
        blocks = []
        for txt, kind in lines:
            if not txt:
                continue
            if kind == 'title':
                sz = int(W * style.get('title_scale', 0.17))
                track = int(W * 0.004)
                f = ImageFont.truetype(F_TITLE, sz)
                # shrink long titles until the longest word-wrapped line fits the safe width
                while sz > 20 and max(f.getlength(w) + track * len(w) for w in txt.upper().split()) > W * 0.84:
                    sz = int(sz * 0.92); f = ImageFont.truetype(F_TITLE, sz)
                blocks.append((txt.upper(), f, (255, 255, 255), track, 'wide'))
            elif kind == 'sub':
                f = ImageFont.truetype(F_SEMI, int(W * 0.042))
                blocks.append((txt, f, (ar, ag, ab), 0, ''))
            elif kind == 'whisper':
                f = ImageFont.truetype(F_SEMI, int(W * style.get('whisper_scale', 0.026)))
                blocks.append((txt.lower(), f, (235, 235, 235), int(W * 0.003), ''))
            elif kind == 'caption':
                f = ImageFont.truetype(F_BOLD, int(W * 0.05))
                blocks.append((txt, f, (255, 255, 255), 0, ''))
        self.empty = not blocks
        if self.empty:
            return
        maxw = int(W * 0.84)
        rendered = []
        for txt, f, col, track, kind in blocks:
            for line in self.wrap(txt, f, maxw, track):
                rendered.append((line, f, col, track))
        pad = int(W * 0.035) if style.get('pill') else int(W * 0.02)
        dims = []
        for line, f, col, track in rendered:
            bb = f.getbbox(line)
            dims.append((bb[2] - bb[0] + track * len(line), bb[3] - bb[1], bb))
        lh_gap = int(W * 0.012)
        tw = max(d[0] for d in dims) + 2 * pad
        th = sum(d[1] for d in dims) + lh_gap * (len(dims) - 1) + 2 * pad
        if style.get('bar'):
            th += int(W * 0.02)
        im = Image.new('RGBA', (tw, th), (0, 0, 0, 0))
        d = ImageDraw.Draw(im)
        if style.get('pill'):
            d.rounded_rectangle([0, 0, tw - 1, th - 1], radius=int(W * 0.03), fill=(dr, dg, db, 205))
            d.rounded_rectangle([0, 0, int(W * 0.012), th - 1], radius=int(W * 0.006), fill=(ar, ag, ab, 255))
        y = pad
        for (line, f, col, track), (w, h, bb) in zip(rendered, dims):
            x = (tw - w) // 2 if style.get('center', True) else pad + int(W * 0.015)
            stroke = 0 if style.get('pill') else max(2, int(W * 0.004))
            if track:
                cx = x
                for ch in line:
                    d.text((cx - bb[0], y - bb[1]), ch, font=f, fill=col + (255,),
                           stroke_width=stroke, stroke_fill=(0, 0, 0, 170))
                    cx += f.getbbox(ch)[2] - f.getbbox(ch)[0] + track if ch != ' ' else int(f.size * 0.25) + track
            else:
                d.text((x - bb[0], y - bb[1]), line, font=f, fill=col + (255,),
                       stroke_width=stroke, stroke_fill=(0, 0, 0, 170))
            y += h + lh_gap
        if style.get('bar'):
            bw = int(tw * 0.35)
            d.rectangle([(tw - bw) // 2, th - int(W * 0.012), (tw + bw) // 2, th - 2], fill=(ar, ag, ab, 255))
        a = np.asarray(im).astype(np.float32) / 255.0
        self.rgb = a[:, :, [2, 1, 0]] * 255.0
        self.alpha = a[:, :, 3:4]
        self.h, self.w = a.shape[:2]

    @staticmethod
    def wrap(txt, f, maxw, track=0):
        words, lines, cur = txt.split(), [], ''
        for w in words:
            t = (cur + ' ' + w).strip()
            if f.getlength(t) + track * len(t) <= maxw or not cur:
                cur = t
            else:
                lines.append(cur); cur = w
        if cur:
            lines.append(cur)
        return lines

    def blend(self, frame, cx, cy, a, dy=0):
        if self.empty or a <= 0.01:
            return
        H, W = frame.shape[:2]
        x0 = int(cx - self.w / 2); y0 = int(cy - self.h / 2 + dy)
        xs, ys = max(0, x0), max(0, y0)
        xe, ye = min(W, x0 + self.w), min(H, y0 + self.h)
        if xe <= xs or ye <= ys:
            return
        sub = frame[ys:ye, xs:xe].astype(np.float32)
        al = self.alpha[ys - y0:ye - y0, xs - x0:xe - x0] * a
        rgb = self.rgb[ys - y0:ye - y0, xs - x0:xe - x0]
        frame[ys:ye, xs:xe] = (sub * (1 - al) + rgb * al).astype(np.uint8)


def cover_matrix(iw, ih, W, H, zoom, fx, fy):
    s = max(W / iw, H / ih) * zoom
    cw, chh = W / s, H / s
    cx = min(max(fx * iw, cw / 2), iw - cw / 2)
    cy = min(max(fy * ih, chh / 2), ih - chh / 2)
    return np.float32([[s, 0, W / 2 - s * cx], [0, s, H / 2 - s * cy]])


def warp_cover(img, W, H, zoom, fx, fy):
    ih, iw = img.shape[:2]
    M = cover_matrix(iw, ih, W, H, zoom, fx, fy)
    s = M[0, 0]
    interp = cv2.INTER_AREA if s < 0.6 else cv2.INTER_LINEAR
    if s < 0.6:            # strong downscale: pre-shrink to avoid aliasing
        k = 1.0 / (s * 1.25)
        small = cv2.resize(img, (max(1, int(iw / k)), max(1, int(ih / k))), interpolation=cv2.INTER_AREA)
        return warp_cover(small, W, H, zoom, fx, fy)
    return cv2.warpAffine(img, M, (W, H), flags=interp, borderMode=cv2.BORDER_REFLECT)


def blurred_bg(img, W, H, dark_bgr, dim=0.45):
    small = warp_cover(img, max(8, W // 10), max(8, H // 10), 1.0, 0.5, 0.5)
    small = cv2.GaussianBlur(small, (0, 0), 3)
    bg = cv2.resize(small, (W, H), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    tint = np.array(dark_bgr, np.float32)
    bg = bg * dim + tint * (1 - dim) * 0.6
    return np.clip(bg, 0, 255).astype(np.uint8)


def focus_of(it):
    boxes = it.get('faces') or []
    if not boxes:
        return 0.5, 0.42, None
    xs, ys, ws = [], [], []
    for f in boxes:
        t, r, b, l = f['box']
        a = (r - l) * (b - t)
        xs.append((l + r) / 2); ys.append((t + b) / 2); ws.append(a)
    ws = np.array(ws) + 1e-6
    fx = float(np.average(xs, weights=ws)); fy = float(np.average(ys, weights=ws))
    span = (min(f['box'][3] for f in boxes), max(f['box'][1] for f in boxes))
    return fx, fy, span


# ================================================================ segments
class Seg:
    def __init__(self, spec, R):
        self.spec, self.R = spec, R
        self.t0 = R.beats.time(spec['start']) if spec['start'] > 0 else 0.0
        self.t1 = R.beats.time(spec['start'] + spec['len'])
        self.dur = self.t1 - self.t0
        self.trans = spec.get('trans', 'cut')
        self.ready = False

    def prepare(self):
        self.ready = True

    def release(self):
        self.ready = False

    def overlay_text(self, frame, t):
        pass


class Single(Seg):
    def prepare(self):
        R = self.R
        it = R.all[self.spec['items'][0]]
        self.img = R.load(it['id'])
        ih, iw = self.img.shape[:2]
        fx, fy, span = focus_of(it)
        ar_f, ar_p = R.W / R.H, iw / ih
        ratio = ar_p / ar_f
        self.mode = 'cover'
        if ratio > 1.35 or ratio < 0.74:
            crop_frac = (ar_f / ar_p) if ratio > 1 else (ar_p / ar_f)
            fits_faces = span is not None and (span[1] - span[0]) < crop_frac * 0.85 and ratio > 1
            self.mode = 'cover' if fits_faces else 'fit'
        rng = random.Random(zlib.crc32(self.spec['items'][0].encode()))
        zin = rng.random() < 0.6
        z_a, z_b = 1.0 + rng.uniform(0.0, 0.03), 1.08 + rng.uniform(0.0, 0.06)
        self.z0, self.z1 = (z_a, z_b) if zin else (z_b, z_a)
        pan = 0.03
        self.f0 = (fx + rng.uniform(-pan, pan), fy + rng.uniform(-pan, pan))
        self.f1 = (fx + rng.uniform(-pan, pan), fy + rng.uniform(-pan, pan))
        if self.mode == 'fit':
            W, H = R.W, R.H
            bw = int(W * 0.92) if ratio > 1 else int(H * 0.80 * ar_p)
            bh = int(bw / ar_p)
            if bh > H * 0.80:
                bh = int(H * 0.80); bw = int(bh * ar_p)
            self.box = ((W - bw) // 2, int(H * 0.46 - bh / 2), bw, bh)
            bg = blurred_bg(self.img, W, H, R.dark)
            x, y, bw_, bh_ = self.box
            sh = np.zeros((H, W), np.float32)
            off = int(W * 0.012)
            sh[y + off:y + bh_ + off, x + off:x + bw_ + off] = 1
            sh = cv2.GaussianBlur(sh, (0, 0), W * 0.015)[:, :, None]
            bg = (bg.astype(np.float32) * (1 - 0.55 * sh)).astype(np.uint8)
            brd = max(3, int(W * 0.006))
            cv2.rectangle(bg, (x - brd, y - brd), (x + bw_ + brd - 1, y + bh_ + brd - 1), (245, 245, 245), -1)
            self.bg = bg
        cap = self.spec.get('caption')
        ch = self.spec.get('chapter')
        self.cap_t = Text([(cap, 'caption')], R.W, R.cfg, {'pill': True, 'center': False}) if cap else None
        self.ch_t = None
        if ch and ch.get('title'):
            self.ch_t = Text([(ch['title'], 'title'), (ch.get('sub'), 'sub')], R.W, R.cfg,
                             {'bar': True, 'title_scale': R.title_scale})
        self.ready = True

    def frame(self, t):
        if not self.ready:
            self.prepare()
        R = self.R
        u = ease(t / max(self.dur + 0.25, 0.1))
        z = self.z0 + (self.z1 - self.z0) * u
        if self.trans == 'zoom' and t < 0.35:
            z *= 1 + 0.10 * (1 - t / 0.35) ** 2
        fx = self.f0[0] + (self.f1[0] - self.f0[0]) * u
        fy = self.f0[1] + (self.f1[1] - self.f0[1]) * u
        if self.mode == 'cover':
            out = warp_cover(self.img, R.W, R.H, z, fx, fy)
        else:
            out = self.bg.copy()
            x, y, bw, bh = self.box
            out[y:y + bh, x:x + bw] = warp_cover(self.img, bw, bh, 1 + (z - 1) * 0.6, fx, fy)
        self.overlay(out, t)
        return out

    def overlay(self, out, t):
        R = self.R
        if self.ch_t:
            a_in = ease_out((t - 0.08) / 0.35)
            a_out = 1 - ease((t - (self.dur - 0.45)) / 0.4)
            a = min(a_in, a_out)
            out[:] = (out.astype(np.float32) * (1 - 0.35 * a)).astype(np.uint8)
            self.ch_t.blend(out, R.W / 2, R.H * 0.40, a, dy=(1 - a_in) * R.W * 0.05)
        if self.cap_t:
            a_in = ease_out((t - 0.2) / 0.3)
            a_out = 1 - ease((t - (self.dur - 0.3)) / 0.25)
            a = min(a_in, a_out)
            self.cap_t.blend(out, R.W / 2, R.H * R.cap_y, a, dy=(1 - a_in) * R.W * 0.04)


class Burst(Seg):
    """Several photos, one per half-beat, hard cuts."""

    def prepare(self):
        self.subs = []
        n = len(self.spec['items'])
        for k, iid in enumerate(self.spec['items']):
            s = {'start': self.spec['start'] + k * self.spec['len'] / n, 'len': self.spec['len'] / n,
                 'items': [iid], 'trans': 'cut'}
            ss = Single(s, self.R)
            ss.prepare()
            self.subs.append(ss)
        self.ready = True

    def frame(self, t):
        if not self.ready:
            self.prepare()
        T = self.t0 + t
        k = 0
        while k + 1 < len(self.subs) and T >= self.subs[k + 1].t0:
            k += 1
        s = self.subs[k]
        return s.frame(T - s.t0)

    def release(self):
        self.subs = []
        self.ready = False


class Grid(Seg):
    def prepare(self):
        R = self.R
        W, H = R.W, R.H
        ids = self.spec['items']
        n = len(ids)
        m, g = int(W * 0.04), int(W * 0.015)
        self.cells = []
        if H >= W:      # stack vertically
            ch = (H - 2 * int(H * 0.08) - (n - 1) * g) // n
            y = int(H * 0.08)
            for k in range(n):
                self.cells.append((m, y, W - 2 * m, ch)); y += ch + g
        else:
            cw = (W - 2 * m - (n - 1) * g) // n
            x = m
            for k in range(n):
                self.cells.append((x, int(H * 0.08), cw, H - 2 * int(H * 0.08))); x += cw + g
        first = R.load(ids[0])
        self.bg = blurred_bg(first, W, H, R.dark, dim=0.3)
        self.imgs = []
        for iid in ids:
            it = R.all[iid]
            fx, fy, _ = focus_of(it)
            self.imgs.append((R.load(iid), fx, fy))
        self.ready = True

    def frame(self, t):
        if not self.ready:
            self.prepare()
        R = self.R
        out = self.bg.copy()
        step = R.beats.period * 0.5
        for k, ((x, y, w, h), (img, fx, fy)) in enumerate(zip(self.cells, self.imgs)):
            a = ease_out((t - k * step) / (step * 0.9))
            if a <= 0:
                continue
            z = 1.03 + 0.05 * ease(t / max(self.dur, 0.1))
            cell = warp_cover(img, w, h, z, fx, fy)
            dx = int((1 - a) * W_dir(k) * w * 0.25)
            xs, xe = max(0, x + dx), min(R.W, x + dx + w)
            if xe <= xs:
                continue
            src = cell[:, xs - (x + dx):xe - (x + dx)]
            region = out[y:y + h, xs:xe]
            out[y:y + h, xs:xe] = (region * (1 - a) + src * a).astype(np.uint8)
        return out


def W_dir(k):
    return -1 if k % 2 == 0 else 1


class Clip(Seg):
    def prepare(self):
        R = self.R
        it = R.all[self.spec['item']]
        w = it['windows'][self.spec['win']]
        avail = min(w['len'] + 0.6, max(0.3, (it.get('duration') or w['len']) - w['start']))
        speed = min(1.0, avail / max(self.dur + 0.3, 0.1))
        need = (self.dur + 0.3) * speed
        self.src_start = w['start']
        if 'src_start' in self.spec:
            speed = float(self.spec.get('speed', 1.0))
            need = (self.dur + 0.3) * speed
            self.src_start = max(0.0, min(float(self.spec['src_start']), (it.get('duration') or need) - need))
            w = dict(w, start=self.src_start)
        elif self.spec.get('audio') or self.spec.get('realtime'):
            # real-time (no slow-mo) so picture and sound stay in sync; slide the window back if needed
            speed, need = 1.0, self.dur + 0.3
            self.src_start = max(0.0, min(w['start'], (it.get('duration') or need) - need))
            w = dict(w, start=self.src_start)
        cdir = R.work / 'clips'
        cdir.mkdir(exist_ok=True)
        cp = cdir / f"{it['id']}_{self.spec['win']}_{int(self.dur * 1000)}{'_rt' if self.spec.get('realtime') else ''}{'_s%d_%d' % (int(self.src_start * 100), int(speed * 100)) if 'src_start' in self.spec else ''}.mp4"
        if not cp.exists():
            vf = f"setpts=PTS/{speed:.4f},fps={R.fps},scale='if(gt(iw,ih),1920,-2)':'if(gt(iw,ih),-2,1920)'"
            subprocess.run(['ffmpeg', '-v', 'error', '-y', '-ss', f"{w['start']:.3f}", '-i', it['src'],
                            '-t', f'{need:.3f}', '-vf', vf, '-an', '-c:v', 'libx264', '-preset', 'veryfast',
                            '-crf', '18', str(cp)], check=True)
        self.cap = cv2.VideoCapture(str(cp))
        self.n_read, self.last = 0, None
        ok, fr = self.cap.read()
        if not ok:
            raise RuntimeError(f'cannot read clip {cp}')
        self.last = fr; self.n_read = 1
        ih, iw = fr.shape[:2]
        ratio = (iw / ih) / (R.W / R.H)
        self.mode = 'cover' if 0.74 <= ratio <= 1.35 else 'fit'
        if self.mode == 'fit':
            ar_p = iw / ih
            bw = int(R.W * 0.92) if ratio > 1 else int(R.H * 0.8 * ar_p)
            bh = int(bw / ar_p)
            if bh > R.H * 0.8:
                bh = int(R.H * 0.8); bw = int(bh * ar_p)
            self.box = ((R.W - bw) // 2, int(R.H * 0.46 - bh / 2), bw, bh)
        self.ready = True

    def get(self, idx):
        while self.n_read <= idx:
            ok, fr = self.cap.read()
            if not ok:
                break
            self.last = fr; self.n_read += 1
        return self.last

    def frame(self, t):
        if not self.ready:
            self.prepare()
        R = self.R
        fr = self.get(int(t * R.fps))
        z = 1.0 + 0.04 * ease(t / max(self.dur, 0.1))
        if self.mode == 'cover':
            return warp_cover(fr, R.W, R.H, z, 0.5, 0.45)
        out = blurred_bg(fr, R.W, R.H, R.dark)
        x, y, bw, bh = self.box
        out[y:y + bh, x:x + bw] = warp_cover(fr, bw, bh, z, 0.5, 0.5)
        return out

    def release(self):
        if getattr(self, 'cap', None) is not None:
            self.cap.release()
        self.cap = None
        self.ready = False


class Intro(Seg):
    def prepare(self):
        R = self.R
        self.img = R.load(R.hero_id) if R.hero_id else None
        self.fx, self.fy, _ = focus_of(R.all[R.hero_id]) if R.hero_id else (0.5, 0.5, None)
        self.title = Text([(R.cfg.get('title', 'GOODWINSUN'), 'title')], R.W, R.cfg,
                          {'bar': True, 'title_scale': R.title_scale * 1.15})
        self.sub = Text([(R.cfg.get('subtitle', ''), 'sub')], R.W, R.cfg, {})
        self.ready = True

    def frame(self, t):
        if not self.ready:
            self.prepare()
        R = self.R
        p = R.beats.period
        if self.img is not None:
            out = warp_cover(self.img, R.W, R.H, 1.18 - 0.12 * ease(t / (self.dur + 0.5)), self.fx, self.fy)
        else:
            out = np.full((R.H, R.W, 3), R.dark, np.uint8)
        dim = 0.75 - 0.25 * ease((t - self.dur + 2 * p) / (2 * p))
        out = (out.astype(np.float32) * (1 - dim) + np.array(R.dark, np.float32) * dim).astype(np.uint8)
        a1 = ease_out((t - 1 * p) / (1.2 * p))
        self.title.blend(out, R.W / 2, R.H * 0.44, a1, dy=(1 - a1) * R.W * 0.06)
        a2 = ease_out((t - 3 * p) / (1.2 * p))
        self.sub.blend(out, R.W / 2, R.H * 0.44 + self.title.h * 0.75 if not self.title.empty else R.H * 0.5, a2)
        return out


class Outro(Seg):
    def prepare(self):
        R = self.R
        ids = R.mosaic_ids
        n = max(1, len(ids))
        ar = R.W / R.H
        cols = max(2, int(round(math.sqrt(n * ar))))
        rows = int(math.ceil(n / cols))
        tile = 200
        Wm, Hm = cols * tile, rows * tile
        mos = np.zeros((Hm, Wm, 3), np.uint8)
        order = list(ids)
        random.Random(3).shuffle(order)
        if R.hero_id in order:
            order.remove(R.hero_id)
            centre = (rows // 2) * cols + cols // 2
            order.insert(min(centre, len(order)), R.hero_id)
        for k, iid in enumerate(order):
            r, c = divmod(k, cols)
            it = R.all[iid]
            img = R.load(iid) if it['kind'] == 'image' else R.video_thumb(iid)
            if img is None:
                continue
            fx, fy, _ = focus_of(it) if it['kind'] == 'image' else (0.5, 0.45, None)
            mos[r * tile:(r + 1) * tile, c * tile:(c + 1) * tile] = cv2.copyMakeBorder(
                warp_cover(img, tile - 4, tile - 4, 1.0, fx, fy), 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=R.dark)
        # mip levels so the big zoom-out never aliases
        self.levels = [mos]
        while max(self.levels[-1].shape[:2]) > max(R.W, R.H):
            m = self.levels[-1]
            self.levels.append(cv2.resize(m, (m.shape[1] // 2, m.shape[0] // 2), interpolation=cv2.INTER_AREA))
        self.Wm, self.Hm = Wm, Hm
        k = order.index(R.hero_id) if R.hero_id in order else (len(order) // 2)
        r, c = divmod(k, cols)
        self.c_start = ((c + 0.5) * tile, (r + 0.5) * tile)
        self.c_end = (Wm / 2, Hm / 2)
        # camera: visible width (in wall pixels) goes from ~2.5 tiles to the whole wall
        self.vw_start = 2.5 * tile
        self.vw_end = max(Wm, Hm * R.W / R.H) * 1.04
        self.end_t = Text([(R.cfg.get('end_title', 'ONE TEAM'), 'title'), (R.cfg.get('end_sub', ''), 'sub')],
                          R.W, R.cfg, {'bar': True, 'title_scale': R.title_scale})
        self.count_t = Text([(f'{len(ids)} moments', 'sub')], R.W, R.cfg, {})
        self.ready = True

    def wall_frame(self, t, zoom_beats=7):
        R = self.R
        p = R.beats.period
        u = ease(t / (zoom_beats * p))
        vw = math.exp(math.log(self.vw_start) + (math.log(self.vw_end) - math.log(self.vw_start)) * u)
        cx = self.c_start[0] + (self.c_end[0] - self.c_start[0]) * u
        cy = self.c_start[1] + (self.c_end[1] - self.c_start[1]) * u
        s = R.W / vw                                   # wall px -> frame px
        lvl = 0
        while lvl + 1 < len(self.levels) and s * (2 ** (lvl + 1)) <= 1.0:
            lvl += 1
        m = self.levels[lvl]
        f = 2 ** lvl
        sl = s * f
        M = np.float32([[sl, 0, R.W / 2 - sl * cx / f], [0, sl, R.H / 2 - sl * cy / f]])
        out = cv2.warpAffine(m, M, (R.W, R.H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                             borderValue=R.dark)
        return out

    def frame(self, t):
        if not self.ready:
            self.prepare()
        R = self.R
        p = R.beats.period
        out = self.wall_frame(t)
        a = ease((t - 7 * p) / (1.5 * p))
        out = (out.astype(np.float32) * (1 - 0.62 * a) + np.array(R.dark, np.float32) * 0.62 * a).astype(np.uint8)
        self.end_t.blend(out, R.W / 2, R.H * 0.44, a, dy=(1 - a) * R.W * 0.05)
        a2 = ease((t - 8.5 * p) / (1.5 * p))
        self.count_t.blend(out, R.W / 2, R.H * 0.44 + self.end_t.h * 0.7, a2)
        return out


class Flash(Seg):
    """A blink-and-you-miss-it shot on the beat drop: hard white pop, punch zoom, big text."""

    def prepare(self):
        R = self.R
        iid = self.spec['items'][0]
        self.img = R.load(iid)
        self.fx, self.fy, _ = focus_of(R.all[iid])
        self.txt = Text([(self.spec.get('text', ''), 'title')], R.W, R.cfg, {'title_scale': R.title_scale * 0.8})
        self.ready = True

    def frame(self, t):
        if not self.ready:
            self.prepare()
        R = self.R
        z = 1.25 - 0.2 * ease_out(t / max(self.dur, 0.05))
        out = warp_cover(self.img, R.W, R.H, z, self.fx, self.fy)
        self.txt.blend(out, R.W / 2, R.H * 0.70, 1.0)
        if t < 0.06:
            out = cv2.addWeighted(out, 0.3, np.full_like(out, 255), 0.7, 0)
        return out


def coin_face(img_bgr, D, accent_bgr, focus=(0.5, 0.45), logo=None, dark_bgr=(38, 16, 11), word='GOODWINSUN',
              fit='cover', zoom=1.0):
    """Round coin face (RGBA float32, 0..1) with a gold rim.
    fit='cover' fills the circle; fit='contain' keeps the whole photo (blurred fill behind)
    so a wide group shot isn't chopped. zoom > 1 pushes in, focus picks the centre."""
    if img_bgr is not None and fit == 'contain':
        bgc = blurred_bg(img_bgr, D, D, dark_bgr, dim=0.55).astype(np.float32)
        ih, iw = img_bgr.shape[:2]
        s = D / max(ih, iw) * zoom
        M = np.float32([[s, 0, D / 2 - s * focus[0] * iw], [0, s, D / 2 - s * focus[1] * ih]])
        fg = cv2.warpAffine(img_bgr, M, (D, D), flags=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
        m = cv2.warpAffine(np.ones((ih, iw), np.float32), M, (D, D), flags=cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        m = np.minimum(m, cv2.GaussianBlur(m, (0, 0), D * 0.025) * 1.0)[:, :, None]   # soft edges
        face = (bgc * (1 - m) + fg.astype(np.float32) * m) / 255.0
    elif img_bgr is not None:
        face = warp_cover(img_bgr, D, D, zoom, focus[0], focus[1]).astype(np.float32) / 255.0
    else:
        face = np.zeros((D, D, 3), np.float32)
        face[:] = np.array(dark_bgr, np.float32) / 255.0
        if logo is not None:
            if logo.shape[2] == 4:          # trim transparent margins so the mark fills the coin
                ys, xs = np.where(logo[:, :, 3] > 20)
                if len(xs):
                    logo = logo[max(0, ys.min() - 4):ys.max() + 5, max(0, xs.min() - 4):xs.max() + 5]
            lh, lw = logo.shape[:2]
            s = 0.66 * D / max(lh, lw)
            lg = cv2.resize(logo, (max(1, int(lw * s)), max(1, int(lh * s))), interpolation=cv2.INTER_AREA)
            y0, x0 = (D - lg.shape[0]) // 2, (D - lg.shape[1]) // 2
            if lg.shape[2] == 4:
                a = lg[:, :, 3:4].astype(np.float32) / 255.0
                face[y0:y0 + lg.shape[0], x0:x0 + lg.shape[1]] = face[y0:y0 + lg.shape[0], x0:x0 + lg.shape[1]] * (1 - a) + lg[:, :, :3].astype(np.float32) / 255.0 * a
            else:
                face[y0:y0 + lg.shape[0], x0:x0 + lg.shape[1]] = lg[:, :, :3].astype(np.float32) / 255.0
        else:
            im = Image.new('RGB', (D, D), tuple(int(c) for c in dark_bgr[::-1]))
            d = ImageDraw.Draw(im)
            f = ImageFont.truetype(F_TITLE, int(D * 0.17))
            bb = f.getbbox(word)
            col = tuple(int(c) for c in accent_bgr[::-1])
            d.text(((D - (bb[2] - bb[0])) / 2 - bb[0], (D - (bb[3] - bb[1])) / 2 - bb[1]), word, font=f, fill=col)
            r = int(D * 0.09)
            d.ellipse([D / 2 - r, D * 0.24 - r, D / 2 + r, D * 0.24 + r], fill=col)   # a little sun
            face = cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR).astype(np.float32) / 255.0
    yy, xx = np.mgrid[0:D, 0:D].astype(np.float32)
    rr = np.sqrt((xx - D / 2 + 0.5) ** 2 + (yy - D / 2 + 0.5) ** 2)
    R0 = D / 2 - 1
    alpha = np.clip(R0 - rr + 0.5, 0, 1)
    rim_w = D * 0.045
    rim = np.clip((rr - (R0 - rim_w)) + 0.5, 0, 1) * alpha
    gold = np.array(accent_bgr, np.float32) / 255.0
    shade = 0.75 + 0.25 * np.cos((xx - yy) / D * 3.0)[:, :, None]
    face = face * (1 - rim[:, :, None]) + gold * shade * rim[:, :, None]
    inner = np.clip(1 - np.abs(rr - (R0 - rim_w)) / 1.5, 0, 1)[:, :, None] * 0.5
    face = face * (1 - inner)
    return np.dstack([face, alpha])


def face_rgb(img_bgr, D, focus, dark_bgr, fit='cover', zoom=1.0):
    """Square photo face (RGB float 0..1), same framing rules as coin_face."""
    if fit == 'contain':
        bgc = blurred_bg(img_bgr, D, D, dark_bgr, dim=0.55).astype(np.float32)
        ih, iw = img_bgr.shape[:2]
        s = D / max(ih, iw) * zoom
        M = np.float32([[s, 0, D / 2 - s * focus[0] * iw], [0, s, D / 2 - s * focus[1] * ih]])
        fg = cv2.warpAffine(img_bgr, M, (D, D), flags=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
        m = cv2.warpAffine(np.ones((ih, iw), np.float32), M, (D, D), flags=cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        m = np.minimum(m, cv2.GaussianBlur(m, (0, 0), D * 0.025) * 1.0)[:, :, None]   # soft edges
        return (bgc * (1 - m) + fg.astype(np.float32) * m) / 255.0
    return warp_cover(img_bgr, D, D, zoom, focus[0], focus[1]).astype(np.float32) / 255.0


def round_face(raw, r_frac, rim_a, accent_bgr):
    """Square -> rounded square -> circle. r_frac 0 = square, 1 = full circle."""
    D = raw.shape[0]
    h = D / 2 - 1
    r = max(0.0, min(1.0, r_frac)) * h
    yy, xx = np.mgrid[0:D, 0:D].astype(np.float32)
    qx = np.abs(xx - D / 2 + 0.5) - (h - r)
    qy = np.abs(yy - D / 2 + 0.5) - (h - r)
    dist = np.sqrt(np.maximum(qx, 0) ** 2 + np.maximum(qy, 0) ** 2) + np.minimum(np.maximum(qx, qy), 0) - r
    alpha = np.clip(0.5 - dist, 0, 1)
    rim_w = D * 0.045
    rim = np.clip(dist + rim_w + 0.5, 0, 1) * alpha * rim_a
    gold = np.array(accent_bgr, np.float32) / 255.0
    face = raw * (1 - rim[:, :, None]) + gold * rim[:, :, None]
    return np.dstack([face, alpha])


class CoinOutro(Seg):
    """Photo wall zooms out, then a coin flips between two sides (faster and faster)
    and finally lands on the logo."""

    def prepare(self):
        R = self.R
        self.wall = Outro(self.spec, R)
        self.wall.prepare()
        c = R.cfg['coin']
        D = int(R.W * 0.96)          # faces built big so push-ins stay sharp
        self.D = D
        self.base = 0.66 / 0.96
        acc = hex2bgr(R.cfg.get('accent', '#FFB800'))
        sides = []
        for key in ('a', 'b'):
            iid = c[key]
            fx, fy, _ = focus_of(R.all[iid])
            foc = tuple(c.get(key + '_focus', (fx, fy)))
            sides.append(coin_face(R.load(iid), D, acc, foc, dark_bgr=R.dark,
                                   fit=c.get(key + '_fit', 'cover'), zoom=float(c.get(key + '_zoom', 1.0))))
            if key == 'a':
                self.raw_a = face_rgb(R.load(iid), D, foc, R.dark, c.get('a_fit', 'cover'), float(c.get('a_zoom', 1.0)))
        self.sides = sides
        logo = None
        lp = R.cfg.get('logo')
        if lp and os.path.exists(lp):
            logo = cv2.imread(lp, cv2.IMREAD_UNCHANGED)
            if logo is not None and logo.ndim == 2:
                logo = cv2.cvtColor(logo, cv2.COLOR_GRAY2BGR)
        self.logo_face = coin_face(None, D, acc, logo=logo, dark_bgr=R.dark,
                                   word=R.cfg.get('logo_word', 'GOODWINSUN'))
        wk = 'whisper' if c.get('whisper', True) else 'sub'
        self.lab = [Text([(c.get('a_label', 'achievement'), wk)], R.W, R.cfg, {}),
                    Text([(c.get('b_label', 'togetherness'), wk)], R.W, R.cfg, {})]
        self.top = Text([(c.get('top', 'two sides of the same coin'), wk)], R.W, R.cfg, {})
        self.wa = float(c.get('whisper_alpha', 0.42)) if wk == 'whisper' else 1.0
        self.bottom = Text([(c.get('bottom', ''), 'sub')], R.W, R.cfg, {})
        p = R.beats.period
        self.acc = acc
        self.t_wall = float(c.get('wall_beats', 8)) * p
        self.t_flip = float(c.get('flip_beats', 6)) * p        # the fast spinning part
        self.n_half = int(c.get('half_turns', 12))
        # choreography (seconds from the start of the coin part)
        self.k_square = 1.5 * p      # achievement square pops in
        self.k_round = 1.5 * p       # square rounds into a coin
        self.k_hold = 1.0 * p
        self.k_turn = 1.0 * p        # one slow flip to togetherness
        self.k_hold2 = 1.0 * p
        self.k_pre = self.k_square + self.k_round + self.k_hold + self.k_turn + self.k_hold2
        self.ready = True

    def paste(self, out, face, cx, cy, sx, sy):
        D = self.D
        w, h = max(2, int(D * sx)), max(2, int(D * sy))
        f = cv2.resize(face, (w, h), interpolation=cv2.INTER_AREA)
        x0, y0 = int(cx - w / 2), int(cy - h / 2)
        H, W = out.shape[:2]
        xs, ys, xe, ye = max(0, x0), max(0, y0), min(W, x0 + w), min(H, y0 + h)
        if xe <= xs or ye <= ys:
            return
        sub = f[ys - y0:ye - y0, xs - x0:xe - x0]
        a = sub[:, :, 3:4]
        reg = out[ys:ye, xs:xe].astype(np.float32) / 255.0
        out[ys:ye, xs:xe] = ((reg * (1 - a) + sub[:, :, :3] * a) * 255).astype(np.uint8)

    def frame(self, t):
        if not self.ready:
            self.prepare()
        R = self.R
        p = R.beats.period
        out = self.wall.wall_frame(t, zoom_beats=self.t_wall / p)
        dim = ease((t - self.t_wall + p) / p) * 0.62
        out = (out.astype(np.float32) * (1 - dim) + np.array(R.dark, np.float32) * dim).astype(np.uint8)
        tc = t - self.t_wall
        if tc < 0:
            return out
        cx, cy = R.W / 2, R.H * 0.45
        b = self.base
        # soft shadow
        sh = np.zeros(out.shape[:2], np.float32)
        cv2.ellipse(sh, (int(cx), int(cy + self.D * b * 0.62)), (int(self.D * b * 0.38), int(self.D * b * 0.06)), 0, 0, 360, 1, -1)
        sh = cv2.GaussianBlur(sh, (0, 0), self.D * 0.03)[:, :, None]
        out[:] = (out.astype(np.float32) * (1 - 0.6 * sh)).astype(np.uint8)
        big = 1.14
        # 1) square achievement photo pops in
        if tc < self.k_square + self.k_round:
            a_in = ease_out(tc / self.k_square)
            rf = ease((tc - self.k_square) / self.k_round)
            k = b * big * (0.75 + 0.25 * a_in)
            face = round_face(self.raw_a, rf, rf, self.acc)
            face[:, :, 3] *= a_in
            self.paste(out, face, cx, cy, k, k)
            self.lab[0].blend(out, cx, cy + self.D * k * 0.56, self.wa * ease((tc - self.k_square * 0.6) / self.k_square))
            return out
        t2 = tc - self.k_square - self.k_round
        # 2) hold the coin, then one slow flip to togetherness, hold
        if t2 < self.k_hold + self.k_turn + self.k_hold2:
            ut = ease((t2 - self.k_hold) / self.k_turn)
            theta = math.pi * ut
            c = math.cos(theta)
            side = 0 if theta < math.pi / 2 else 1
            sc = b * (big if side == 0 else 1.0)
            self.paste(out, self.sides[side], cx, cy, max(0.02, abs(c)) * sc, sc)
            la = max(0.0, (abs(c) - 0.5) * 2)
            self.lab[side].blend(out, cx, cy + self.D * sc * 0.56, self.wa * la)
            self.top.blend(out, cx, cy - self.D * b * 0.62, self.wa * ease((t2 - self.k_hold - self.k_turn) / (0.6 * p)))
            return out
        # 3) faster and faster, with a couple of lunges at the camera
        t3 = t2 - self.k_hold - self.k_turn - self.k_hold2
        if t3 < self.t_flip:
            u = t3 / self.t_flip
            theta = math.pi * (1 + self.n_half * (u ** 1.8))
            c = math.cos(theta)
            side = int(math.floor(theta / math.pi + 0.5)) % 2
            push = 1 + 0.28 * math.exp(-((u - 0.25) / 0.08) ** 2) + 0.24 * math.exp(-((u - 0.6) / 0.07) ** 2)
            k = b * push * (big if side == 0 else 1.0)
            self.paste(out, self.sides[side], cx, cy, max(0.02, abs(c)) * k, k)
            calm = 1 - min(1, (push - 1) * 4)
            self.lab[side].blend(out, cx, cy + self.D * k * 0.56, self.wa * max(0.0, (abs(c) - 0.5) * 2) * calm * (1 - ease((u - 0.6) / 0.2)))
            self.top.blend(out, cx, cy - self.D * b * 0.62, self.wa * calm * (1 - ease((u - 0.7) / 0.2)))
            return out
        tl = t3 - self.t_flip
        # 4) landed: logo side, pop + flash
        turn = min(1.0, tl / (0.5 * p))
        c = abs(math.cos(math.pi * 0.5 * (1 - turn)))
        pop = 1 + 0.12 * math.exp(-tl / (0.35 * p)) * math.sin(tl / p * 9)
        self.paste(out, self.logo_face, cx, cy, max(0.02, c) * pop * b * 1.1, pop * b * 1.1)
        self.bottom.blend(out, cx, cy + self.D * b * 0.68, ease((tl - 0.5 * p) / p))
        if tl < 0.12:
            out = cv2.addWeighted(out, 1 - (1 - tl / 0.12) * 0.8, np.full_like(out, 255), (1 - tl / 0.12) * 0.8, 0)
        return out


# ================================================================ renderer
class Renderer:
    def __init__(self, work, cfg, preview=False):
        self.work, self.cfg = Path(work), cfg
        man = json.load(open(self.work / 'manifest.json'))
        fmt = cfg.get('format', '9:16')
        a, b = [int(x) for x in fmt.split(':')]
        H = int(cfg.get('height', 1920 if a < b else 1080))
        W = int(round(H * a / b / 2) * 2)
        if preview:
            W, H = W // 2 // 2 * 2, H // 2 // 2 * 2
        self.W, self.H = W, H
        self.fps = int(cfg.get('fps', 30))
        self.dark = hex2bgr(cfg.get('dark', '#0B1026'))
        self.title_scale = 0.17 if H >= W else 0.11
        self.cap_y = 0.68 if H >= W else 0.82
        seconds = float(cfg.get('seconds', 90))
        self.beats = Beats(cfg, seconds)
        self.planner = Planner(man, cfg, self.beats)
        self.items = self.planner.items
        self.all = {it['id']: it for it in man['items'] if 'error' not in it}
        self.segs_spec, self.chs = self.planner.plan()
        used = [i for s in self.segs_spec for i in s.get('items', [])]
        imgs_used = [i for i in used if i in self.items and self.items[i]['kind'] == 'image']
        cand = imgs_used or [i for i, it in self.items.items() if it['kind'] == 'image']
        self.hero_id = max(cand, key=lambda i: (self.items[i].get('n_faces', 0), self.items[i].get('q', 0))) if cand else None
        self.mosaic_ids = [i for i, it in sorted(self.items.items(), key=lambda kv: kv[1]['time'])
                           if it['kind'] == 'image' or it.get('windows')]
        self._cache = {}

    def load(self, iid):
        if iid in self._cache:
            return self._cache[iid]
        img = cv2.imread(self.all[iid]['cache'])
        if len(self._cache) > 40:
            self._cache.pop(next(iter(self._cache)))
        self._cache[iid] = img
        return img

    def video_thumb(self, iid):
        it = self.items[iid]
        w = (it.get('windows') or [{'start': 0}])[0]
        S = it.get('samples') or []
        if not S:
            return None
        best = min(S, key=lambda s: abs(s['t'] - (w['start'] + 0.5)))
        return cv2.imread(best['frame'])

    def build(self):
        kinds = {'intro': Intro, 'outro': CoinOutro if self.cfg.get('coin') else Outro, 'single': Single,
                 'burst': Burst, 'grid': Grid, 'clip': Clip, 'flash': Flash}
        return [kinds[s['type']](s, self) for s in self.segs_spec]

    def report(self, segs):
        screen = defaultdict(float)
        appear = defaultdict(int)
        for s in segs:
            sp = s.spec
            ids = sp.get('items') or ([sp['item']] if 'item' in sp else [])
            if not ids:
                continue
            per = s.dur / len(ids)
            for i in ids:
                it = self.all[i]
                ppl = it.get('people', []) if it['kind'] == 'image' else \
                    it['windows'][sp['win']].get('people', [])
                for p in ppl:
                    screen[p] += per if sp['type'] != 'grid' else s.dur
                    appear[p] += 1
        rep = {p: {'appearances': appear[p], 'seconds': round(screen[p], 1)}
               for p in sorted(screen, key=lambda p: -screen[p])}
        return rep

    def run(self, out_path, part='all'):
        segs = self.build()
        total = segs[-1].t1
        n = int(round(total * self.fps))
        n0 = int(round(segs[-1].t0 * self.fps))      # first frame of the ending
        f_lo, f_hi = {'all': (0, n), 'body': (0, n0), 'outro': (n0, n)}[part]
        out_path = Path(out_path)
        cmd = ['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{self.W}x{self.H}',
               '-r', str(self.fps), '-i', '-', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '18',
               '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(out_path)]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        k = 0
        TF = 0.18
        try:
            from tqdm import tqdm
            rng = tqdm(range(f_lo, f_hi), desc='rendering', mininterval=2)
        except Exception:
            rng = range(f_lo, f_hi)
        for f in rng:
            t = f / self.fps
            while k + 1 < len(segs) and t >= segs[k + 1].t0 - 1e-9:
                if k - 1 >= 0 and segs[k - 1].ready:
                    segs[k - 1].release()
                k += 1
            s = segs[k]
            lt = t - s.t0
            fr = s.frame(lt)
            if k > 0 and lt < TF and s.trans in ('fade', 'zoom'):
                prev = segs[k - 1].frame(t - segs[k - 1].t0)
                a = ease(lt / TF)
                fr = cv2.addWeighted(prev, 1 - a, fr, a, 0)
            elif s.trans == 'flash' and lt < 0.3:
                w = (1 - lt / 0.3) * 0.85
                fr = cv2.addWeighted(fr, 1 - w, np.full_like(fr, 255), w, 0)
            proc.stdin.write(np.ascontiguousarray(fr).tobytes())
        proc.stdin.close()
        proc.wait()
        aud = [] if part == 'outro' else [s for s in segs if s.spec.get('type') == 'clip' and s.spec.get('audio') and hasattr(s, 'src_start')]
        aud = aud or [s for s in segs if s.spec.get('type') == 'clip' and s.spec.get('audio')]
        if aud:
            s = aud[0]
            it = self.all[s.spec['item']]
            st = getattr(s, 'src_start', None)
            if st is None:
                w = it['windows'][s.spec['win']]
                st = max(0.0, min(w['start'], (it.get('duration') or s.dur) - s.dur - 0.3))
            d = s.dur
            tmp = out_path.with_name(out_path.stem + '_silent.mp4')
            os.replace(out_path, tmp)
            fl = (f"[1:a]afade=t=in:d=0.06,afade=t=out:st={max(0, d - 0.08):.3f}:d=0.08,"
                  f"adelay={int(s.t0 * 1000)}:all=1,apad[a]")
            r = subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', str(tmp), '-ss', f'{st:.3f}', '-t', f'{d:.3f}',
                                '-i', it['src'], '-filter_complex', fl, '-map', '0:v', '-map', '[a]', '-c:v', 'copy',
                                '-c:a', 'aac', '-b:a', '192k', '-shortest', '-movflags', '+faststart', str(out_path)])
            if r.returncode != 0 or not out_path.exists():
                os.replace(tmp, out_path)
                print('note: could not attach the dance audio; video kept silent')
            else:
                print(f"dance audio kept: {it['id']} at {s.t0:.2f}s for {d:.2f}s (silent elsewhere)")
        report = self.report(segs)
        meta = {'seconds': round(total, 2), 'bpm': round(self.beats.bpm, 2), 'size': [self.W, self.H],
                'segments': len(segs), 'shown_items': len({i for s in self.segs_spec for i in s.get('items', [])} |
                                                          {s['item'] for s in self.segs_spec if 'item' in s}),
                'mosaic_items': len(self.mosaic_ids), 'people_screen_time': report,
                'plan': self.segs_spec}
        json.dump(meta, open(out_path.with_suffix('.plan.json'), 'w'), indent=1)
        if self.cfg.get('audio'):
            st = float(self.cfg.get('audio_start', 0))
            mus = out_path.with_name(out_path.stem + '_with_music.mp4')
            subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', str(out_path), '-ss', f'{st:.3f}', '-t', f'{total:.3f}',
                            '-i', self.cfg['audio'], '-map', '0:v', '-map', '1:a', '-c:v', 'copy', '-c:a', 'aac',
                            '-b:a', '192k', '-af', f'afade=t=in:d=0.3,afade=t=out:st={max(0, total - 2.5):.2f}:d=2.5',
                            '-shortest', str(mus)], check=False)
        return meta


def main():
    work, plan_path, out = sys.argv[1], sys.argv[2], sys.argv[3]
    preview = '--preview' in sys.argv
    part = 'all'
    for a in sys.argv:
        if a.startswith('--part='):
            part = a.split('=', 1)[1]
    cfg = json.load(open(plan_path)) if os.path.exists(plan_path) else {}
    R = Renderer(work, cfg, preview=preview)
    meta = R.run(out, part=part)
    print(f"rendered {meta['seconds']}s at {meta['bpm']} bpm, {meta['size'][0]}x{meta['size'][1]}, "
          f"{meta['shown_items']} items on screen, {meta['mosaic_items']} in the closing wall")
    print('screen time per person:')
    for p, v in meta['people_screen_time'].items():
        print(f"  {p}: {v['seconds']}s across {v['appearances']} shots")


if __name__ == '__main__':
    main()
