#!/usr/bin/env python3
"""Experiments for the paper, run on the real library (no generated data).

usage: python3 exp.py WORK PLAN BODY_PLAN_JSON VIDEO ILAHI_AUDIO MEDIA_DIR OUT_JSON
  WORK            analysis folder (manifest.json with faces, people, phash, q)
  PLAN            the plan used for the published reel (plan_galipata_faint.json)
  BODY_PLAN_JSON  the plan the renderer actually executed (body_galipata.plan.json)
  VIDEO           a rendered reel (GoodWinSun_galipata_clean.mp4)
  ILAHI_AUDIO     the Ilahi cut, used as a negative control for beat alignment
  MEDIA_DIR       the unzipped library (only file names are counted)
"""
import sys, json, math, random, subprocess, datetime as dt
from collections import defaultdict, Counter
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import render as RD

WORK, PLAN, BODY, VIDEO, ILAHI, MEDIA, OUT = sys.argv[1:8]
WORK = Path(WORK)
CFG = json.load(open(PLAN))
FPS = 30


def load_man():
    return json.load(open(WORK / 'manifest.json'))


def gini(x):
    x = np.asarray(x, float)
    if x.sum() == 0:
        return 0.0
    d = np.abs(x[:, None] - x[None, :]).sum()
    return float(d / (2 * len(x) ** 2 * x.mean()))


def ptime(s):
    return dt.datetime.fromisoformat(s)


# ------------------------------------------------------------------ attention model
def vis_frac(it, W=1080, H=1920):
    """Share of the photo that stays visible when it is cover-cropped to the 9:16 frame."""
    w, h = it.get('w') or 1, it.get('h') or 1
    ar_img, ar_frm = w / h, W / H
    return min(1.0, ar_frm / ar_img) if ar_img > ar_frm else min(1.0, ar_img / ar_frm)


def face_share(it, p):
    """Fraction of the displayed frame covered by person p's face(s) in image item it."""
    a = 0.0
    for f in it.get('faces', []):
        if f.get('person') == p:
            t, r, b, l = f['box']
            a += max(0.0, (b - t)) * max(0.0, (r - l))
    return a / max(vis_frac(it), 1e-6)


LAYOUT = {'single': 1.0, 'burst': 1.0, 'flash': 1.0, 'grid': 1.0 / 3.0}


# ------------------------------------------------------------------ selection rules
class RulePlanner(RD.Planner):
    def __init__(self, man, cfg, beats, rule, seed=0):
        super().__init__(man, cfg, beats)
        self.rule, self.rrng = rule, random.Random(seed)
        self.budget = defaultdict(float)
        self.people_all = sorted({p for it in self.items.values() for p in it.get('people', [])})

    def util(self, c, p):
        return face_share(self.items[c['id']], p)

    def bump(self, cs):
        for c in cs:
            for p in c['people']:
                self.exposure[p] += 1.0

    def select(self, cands, k):
        if not cands or cands[0]['kind'] != 'image' or self.rule == 'shipped':
            return super().select(cands, k)
        must = [c for c in cands if c['id'] in self.must][:k]
        pool = [c for c in cands if c['id'] not in self.must]
        self.bump(must)
        need = k - len(must)
        if self.rule == 'topq':
            pick = sorted(pool, key=lambda c: -c['q'])[:need]
            self.bump(pick)
        elif self.rule == 'random':
            pick = self.rrng.sample(pool, min(need, len(pool)))
            self.bump(pick)
        elif self.rule == 'uniform':
            s = sorted(pool, key=lambda c: c['time'])
            n = len(s)
            idx = sorted({min(n - 1, int((j + 0.5) * n / max(need, 1))) for j in range(need)}) if n else []
            pick = [s[i] for i in idx]
            self.bump(pick)
        elif self.rule in ('av', 'pav'):
            pick = self.greedy(pool, need)
        elif self.rule == 'mes':
            pick = self.mes(pool, need, k)
        else:
            raise ValueError(self.rule)
        return must + pick

    def score(self, c):
        if self.rule == 'av':
            s = float(len(c['people']))
        else:   # pav, also the completion step of mes
            s = sum(1.0 / (1.0 + self.exposure[p]) for p in c['people'])
        return s + 1e-3 * c['q']          # quality only breaks ties

    def greedy(self, pool, need):
        pick = []
        while pool and len(pick) < need:
            best = max(pool, key=self.score)
            pool.remove(best)
            pick.append(best)
            self.bump([best])
        return pick

    def mes(self, pool, need, k):
        """Method of Equal Shares, unit cost per shot, utility = displayed face share."""
        ppl = self.people_all
        if not ppl:
            return self.greedy(pool, need)
        for p in ppl:
            self.budget[p] += k / len(ppl)
        pick = []
        while len(pick) < need:
            best, brho = None, float('inf')
            for c in pool:
                U = {p: self.util(c, p) for p in c['people']}
                U = {p: u for p, u in U.items() if u > 0}
                if not U or sum(self.budget[p] for p in U) < 1 - 1e-9:
                    continue
                order = sorted(U, key=lambda p: self.budget[p] / U[p])
                paid, ru, rho = 0.0, sum(U.values()), None
                for p in order:
                    r = (1 - paid) / ru
                    if r * U[p] <= self.budget[p] + 1e-12:
                        rho = r
                        break
                    paid += self.budget[p]
                    ru -= U[p]
                if rho is None:
                    continue
                if rho < brho - 1e-12 or (best is not None and abs(rho - brho) <= 1e-12 and c['q'] > best['q']):
                    best, brho = c, rho
            if best is None:
                break
            for p in best['people']:
                u = self.util(best, p)
                if u > 0:
                    self.budget[p] -= min(self.budget[p], brho * u)
            pool.remove(best)
            pick.append(best)
            self.bump([best])
        self.mes_bought = getattr(self, 'mes_bought', 0) + len(pick)
        # completion: remaining seats by sequential PAV (standard practice for Equal Shares)
        pick += self.greedy(pool, need - len(pick))
        return pick


# ------------------------------------------------------------------ metrics on a planned layout
def evaluate(pl, segs, beats, people):
    seats, pres, att = Counter(), defaultdict(float), defaultdict(float)
    shown, per_seat_att = [], []
    for s in segs:
        if s['type'] not in LAYOUT:
            continue
        ids = s.get('items') or ([s['item']] if 'item' in s else [])
        dur = beats.time(s['start'] + s['len']) - beats.time(s['start'])
        for i in ids:
            it = pl.items.get(i) or pl_all[i]
            if it['kind'] != 'image':
                continue
            shown.append(it)
            d_i = dur if s['type'] == 'grid' else dur / len(ids)
            for p in set(it.get('people', [])):
                if p not in people:
                    continue
                seats[p] += 1
                pres[p] += d_i
                a = d_i * LAYOUT[s['type']] * face_share(it, p)
                att[p] += a
                per_seat_att.append(a)
    S = [seats[p] for p in people]
    P = [pres[p] for p in people]
    A = [att[p] for p in people]
    # PAV score of the shown set
    pav = sum(sum(1.0 / j for j in range(1, seats[p] + 1)) for p in people)
    # variety: same-scene pairs (<2 min apart and pHash <= 24) and strict near-duplicates (<=8 within 10 min)
    same, strict = 0, 0
    sh = sorted(shown, key=lambda it: it['time'])
    for a_i in range(len(sh)):
        ta = ptime(sh[a_i]['time'])
        for b_i in range(a_i + 1, len(sh)):
            dts = (ptime(sh[b_i]['time']) - ta).total_seconds()
            if dts > 600:
                break
            ham = bin(int(sh[a_i]['phash']) ^ int(sh[b_i]['phash'])).count('1')
            if dts < 120 and ham <= 24:
                same += 1
            if ham <= 8:
                strict += 1
    psa = np.array(per_seat_att) if per_seat_att else np.zeros(1)
    return {
        'seats': dict(zip(people, S)), 'presence_s': dict(zip(people, [round(v, 2) for v in P])),
        'attention': dict(zip(people, [round(v, 5) for v in A])),
        'gini_seats': round(gini(S), 4), 'gini_presence': round(gini(P), 4), 'gini_attention': round(gini(A), 4),
        'min_seats': int(min(S)) if S else 0, 'pav_score': round(pav, 3),
        'n_images_shown': len(shown), 'mean_q': round(float(np.mean([it.get('q', 0) for it in shown])), 4),
        'same_scene_pairs': same, 'strict_dup_pairs': strict,
        'seat_attention_p90_p10': round(float(np.percentile(psa, 90) / max(np.percentile(psa, 10), 1e-12)), 2),
        'seat_attention_max_min': round(float(psa.max() / max(psa[psa > 0].min(), 1e-12)), 1) if (psa > 0).any() else None,
    }


def run_rule(rule, seed=0):
    man = load_man()
    beats = RD.Beats(CFG, float(CFG.get('seconds', 90)))
    pl = RulePlanner(man, CFG, beats, rule, seed)
    segs, _ = pl.plan()
    return pl, segs, beats


# ------------------------------------------------------------------ main
res = {'generated': dt.datetime.now().isoformat(timespec='seconds')}
man0 = load_man()
items0 = [it for it in man0['items'] if 'error' not in it]
pl_all = {it['id']: it for it in items0}

# dataset description
imgs = [it for it in items0 if it['kind'] == 'image']
vids = [it for it in items0 if it['kind'] == 'video']
people = sorted({p for it in items0 for p in it.get('people', [])})
media = [f for f in Path(MEDIA).rglob('*') if f.is_file()] if Path(MEDIA).exists() else []
vext = {'.mp4', '.mov', '.m4v', '.3gp', '.avi', '.mkv', '.webm'}
res['dataset'] = {
    'manifest_items': len(items0), 'images': len(imgs), 'videos': len(vids),
    'errors': sum(1 for it in man0['items'] if 'error' in it),
    'media_files': len(media),
    'media_videos': sum(1 for f in media if f.suffix.lower() in vext),
    'media_videos_eyelusion': sum(1 for f in media if f.suffix.lower() in vext and 'eyelusion' in f.name.lower()),
    'time_src': dict(Counter(it.get('time_src', '?') for it in items0)),
    'images_with_faces': sum(1 for it in imgs if it.get('faces')),
    'faces_detected': sum(len(it.get('faces', [])) for it in imgs),
    'faces_assigned': sum(1 for it in imgs for f in it.get('faces', []) if f.get('person')),
    'people': people,
    'images_per_person': {p: sum(1 for it in imgs if p in it.get('people', [])) for p in people},
    'near_duplicates': sum(1 for it in imgs if it.get('dup_of')),
    'video_seconds': round(sum(float(it.get('duration') or 0) for it in vids), 1),
    'first_time': min(it['time'] for it in items0), 'last_time': max(it['time'] for it in items0),
}
co = [[sum(1 for it in imgs if a in it.get('people', []) and b in it.get('people', [])) for b in people] for a in people]
res['dataset']['coappearance'] = co
res['dataset']['people_per_image'] = dict(Counter(len(it.get('people', [])) for it in imgs))
print('dataset', {k: v for k, v in res['dataset'].items() if k != 'coappearance'})

# availability after the plan's own filters
pl_ship, segs_ship, beats = run_rule('shipped')
res['candidates_per_person'] = {p: sum(1 for it in pl_ship.items.values() if it['kind'] == 'image' and p in it.get('people', []))
                                for p in people}

# selection rules
rules = {}
for rule in ['shipped', 'pav', 'av', 'mes', 'topq', 'uniform']:
    pl, segs, b = run_rule(rule)
    rules[rule] = evaluate(pl, segs, b, people)
    if rule == 'mes':
        rules[rule]['mes_bought'] = getattr(pl, 'mes_bought', None)
    print(rule, {k: rules[rule][k] for k in ('gini_seats', 'gini_attention', 'min_seats', 'mean_q', 'same_scene_pairs')})
rnd = [evaluate(*run_rule('random', s), people) for s in range(10)]
agg = {}
for key in ('gini_seats', 'gini_presence', 'gini_attention', 'min_seats', 'pav_score', 'mean_q', 'same_scene_pairs',
            'strict_dup_pairs', 'n_images_shown', 'seat_attention_p90_p10'):
    v = np.array([r[key] for r in rnd], float)
    agg[key] = {'mean': round(float(v.mean()), 4), 'std': round(float(v.std(ddof=1)), 4)}
agg['seats_mean'] = {p: round(float(np.mean([r['seats'][p] for r in rnd])), 2) for p in people}
agg['attention_mean'] = {p: round(float(np.mean([r['attention'][p] for r in rnd])), 5) for p in people}
rules['random'] = agg
res['rules'] = rules

# the executed plan (what is actually in the published reel)
if Path(BODY).exists():
    body = json.load(open(BODY))
    segs_exec = body['plan']
    res['executed_source'] = 'renderer plan file'
else:
    # the renderer runs exactly this planner on this manifest, so its plan is regenerated here
    segs_exec = segs_ship
    res['executed_source'] = 'regenerated by the shipped planner'
res['executed'] = evaluate(pl_ship, segs_exec, beats, people)
_end = segs_exec[-1]
_mos = [i for i, it in sorted(pl_ship.items.items(), key=lambda kv: kv[1]['time'])
        if it['kind'] == 'image' or it.get('windows')]
res['executed_meta'] = {'seconds': round(beats.time(_end['start'] + _end['len']), 3), 'bpm': round(beats.bpm, 3),
                        'segments': len(segs_exec),
                        'shown_items': len({i for x in segs_exec for i in x.get('items', [])} |
                                           {x['item'] for x in segs_exec if 'item' in x}),
                        'mosaic_items': len(_mos),
                        'plan_ids_present': {i: (i in pl_all) for i in ['i0279', 'v0015', 'v0027', 'v0000', 'v0008', 'v0030', 'i0021', 'i0370']},
                        'clips': [(x.get('item') or x.get('items'), x['start'], x['len']) for x in segs_exec
                                  if x['type'] in ('clip', 'flash')]}
body = {'seconds': res['executed_meta']['seconds']}
res['executed_types'] = dict(Counter(x['type'] for x in segs_exec))

# description length: intent -> score -> pixels
plan_wo_bt = {k: v for k, v in CFG.items() if k != 'beat_times'}
vid_bytes = Path(VIDEO).stat().st_size if Path(VIDEO).exists() else None
n_frames = int(round(body['seconds'] * FPS))
res['description_length'] = {
    'plan_bytes_without_beats': len(json.dumps(plan_wo_bt, separators=(',', ':')).encode()),
    'beat_times_bytes': len(json.dumps(CFG.get('beat_times', []), separators=(',', ':')).encode()),
    'score_bytes': len(json.dumps(segs_exec, separators=(',', ':')).encode()),
    'frames': n_frames, 'raw_pixel_bytes': n_frames * 1080 * 1920 * 3, 'encoded_video_bytes': vid_bytes,
}

# ------------------------------------------------------------------ beat alignment of the rendered cuts
def half_grid(bt, period, t_end):
    bt = np.asarray(bt, float)
    mids = (bt[:-1] + bt[1:]) / 2
    g = np.sort(np.concatenate([bt, mids]))
    ext = np.arange(1, int((t_end - bt[-1]) / (period / 2)) + 3) * (period / 2) + bt[-1]
    pre = bt[0] - np.arange(1, int(bt[0] / (period / 2)) + 2) * (period / 2)
    return np.sort(np.concatenate([pre[pre >= -period], g, ext]))


def offsets(times, grid):
    idx = np.searchsorted(grid, times)
    lo = grid[np.clip(idx - 1, 0, len(grid) - 1)]
    hi = grid[np.clip(idx, 0, len(grid) - 1)]
    return np.where(np.abs(times - lo) <= np.abs(hi - times), times - lo, times - hi)


def hit_rate(times, grid, win):
    return float(np.mean(np.abs(offsets(times, grid)) <= win))


def perm_test(times, grid, win, half_period, n=10000, seed=1):
    obs = hit_rate(times, grid, win)
    rng = np.random.default_rng(seed)
    ge = 0
    for _ in range(n):
        if hit_rate(times + rng.uniform(0, half_period), grid, win) >= obs:
            ge += 1
    return obs, (ge + 1) / (n + 1)


sync = {}
if Path(VIDEO).exists():
    W_, H_ = 96, 170
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', VIDEO, '-vf', f'fps={FPS},scale={W_}:{H_},format=gray',
                          '-f', 'rawvideo', '-pix_fmt', 'gray', '-'], capture_output=True, check=True).stdout
    fr = np.frombuffer(raw, np.uint8).reshape(-1, H_, W_).astype(np.float32)
    d = np.abs(np.diff(fr, axis=0)).mean(axis=(1, 2))           # d[j] = change from frame j to j+1
    t_intro = beats.time(8)
    t_outro = beats.time([s for s in segs_exec if s['type'] == 'outro'][0]['start'])
    cuts = []
    for j in range(len(d)):
        f = j + 1
        t = f / FPS
        if not (t_intro + 0.1 < t < t_outro - 0.1):
            continue
        nb = d[max(0, j - 15): j + 16]
        thr = max(8.0, 3.0 * float(np.median(nb)))
        if d[j] >= thr and d[j] >= d[max(0, j - 2): j + 3].max():
            cuts.append(t)
    cuts = np.array(cuts)
    # planned boundaries with their transition type
    planned = []
    for s in segs_exec:
        if s['type'] in ('intro', 'outro'):
            continue
        if s['type'] == 'burst':
            n = len(s['items'])
            for k in range(n):
                planned.append((beats.time(s['start'] + k * s['len'] / n), 'cut' if k else s.get('trans', 'cut')))
        else:
            planned.append((beats.time(s['start']), s.get('trans', 'cut')))
    pt = np.array([p[0] for p in planned])
    hard = np.array([p[0] for p in planned if p[1] in ('cut', 'flash')])
    win = 1.0 / FPS + 1e-6
    det_near_planned = offsets(cuts, np.sort(pt)) if len(cuts) else np.array([])
    recall_hard = float(np.mean([np.min(np.abs(cuts - h)) <= win for h in hard])) if len(cuts) and len(hard) else None

    gal_bt = CFG['beat_times']
    gal_T = float(np.median(np.diff(gal_bt)))
    import librosa
    y, sr = librosa.load(ILAHI, sr=22050)
    il_tempo, il_bt = librosa.beat.beat_track(y=y, sr=sr, units='time')
    il_T = float(np.median(np.diff(il_bt)))
    il_dur = len(y) / sr
    g_gal = half_grid(gal_bt, gal_T, 130)
    g_il = half_grid(il_bt, il_T, 130)
    both = cuts[cuts < il_dur - 1.0]
    o_gal, p_gal = perm_test(both, g_gal, win, gal_T / 2)
    o_il, p_il = perm_test(both, g_il, win, il_T / 2)
    o_gal_all, p_gal_all = perm_test(cuts, g_gal, win, gal_T / 2)
    sync = {
        'frames': int(fr.shape[0]), 'detected_cuts': int(len(cuts)), 'planned_boundaries': int(len(pt)),
        'planned_hard_cuts': int(len(hard)), 'transitions': dict(Counter(p[1] for p in planned)),
        'recall_hard_within_1frame': recall_hard,
        'detected_to_planned_ms': {'median_abs': round(float(np.median(np.abs(det_near_planned))) * 1000, 2) if len(det_near_planned) else None,
                                   'within_1frame': round(float(np.mean(np.abs(det_near_planned) <= win)), 4) if len(det_near_planned) else None},
        'gaalipata': {'bpm': round(60 / gal_T, 3), 'half_period_ms': round(gal_T / 2 * 1000, 1),
                      'hit_rate': round(o_gal, 4), 'p': p_gal, 'chance': round(2 * win / (gal_T / 2), 4),
                      'hit_rate_full_reel': round(o_gal_all, 4), 'p_full_reel': p_gal_all,
                      'offsets_ms': [round(float(x) * 1000, 1) for x in offsets(both, g_gal)]},
        'ilahi': {'bpm': round(60 / il_T, 3), 'half_period_ms': round(il_T / 2 * 1000, 1), 'duration_s': round(il_dur, 2),
                  'hit_rate': round(o_il, 4), 'p': p_il, 'chance': round(2 * win / (il_T / 2), 4),
                  'offsets_ms': [round(float(x) * 1000, 1) for x in offsets(both, g_il)]},
        'cuts_compared': int(len(both)), 'window_ms': round(win * 1000, 2),
        'diff_signal_summary': {'median': round(float(np.median(d)), 3), 'p99': round(float(np.percentile(d, 99)), 3)},
    }
    print('sync', {k: v for k, v in sync.items() if k not in ('gaalipata', 'ilahi')},
          sync['gaalipata']['hit_rate'], sync['gaalipata']['p'], sync['ilahi']['hit_rate'], sync['ilahi']['p'])
res['sync'] = sync

json.dump(res, open(OUT, 'w'), indent=1, default=str)
print('wrote', OUT)
