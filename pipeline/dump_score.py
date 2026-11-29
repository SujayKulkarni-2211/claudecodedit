#!/usr/bin/env python3
"""Export the executed score (the planner's output for the published plan) with beat-map times. No new edit."""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import render as RD

work, plan, out = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
cfg = json.load(open(plan))
man = json.load(open(work / 'manifest.json'))
beats = RD.Beats(cfg, float(cfg.get('seconds', 90)))
pl = RD.Planner(man, cfg, beats)
segs, chs = pl.plan()
rows = []
for s in segs:
    r = {k: v for k, v in s.items() if k in ('type', 'start', 'len', 'trans', 'items', 'item', 'speed', 'src_start', 'text')}
    r['t0'] = round(beats.time(s['start']), 4)
    r['t1'] = round(beats.time(s['start'] + s['len']), 4)
    rows.append(r)
json.dump({'period': beats.period, 'bpm': beats.bpm, 'beat_times': [round(float(x), 4) for x in beats.t],
           'chapters': [{'title': c['title'], 'n_items': len(c['ids'])} for c in chs], 'score': rows},
          open(out, 'w'), indent=1)
print('score events', len(rows), '->', out)
