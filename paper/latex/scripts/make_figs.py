#!/usr/bin/env python3
"""Figures drawn only from measured artefacts:
paper_results.json (rebuilt analysis + reel measurement), paper_score.json (executed score),
paper_summary.json (per-item analysis summary)."""
import json, sys, datetime as dt
from collections import Counter
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

R = json.load(open(sys.argv[1]))
SC = json.load(open(sys.argv[2]))
SUM = json.load(open(sys.argv[3]))
OUT = sys.argv[4]
plt.rcParams.update({'font.family': 'serif', 'font.size': 8, 'axes.titlesize': 8, 'axes.labelsize': 8,
                     'legend.fontsize': 6.5, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
                     'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42})
GREY, ACC, LIGHT = '#8c8c8c', '#1f5fa8', '#c9d7ea'
D = R['dataset']

# ---------------- Fig. dataset: composition + capture timeline
fig, ax = plt.subplots(1, 2, figsize=(3.5, 1.75), gridspec_kw={'width_ratios': [1.1, 1.4]})
labels = ['photos', 'videos\nkept', 'videos\nskipped', 'near-\ndup.']
vals = [D['images'], D['videos'], D['media_videos_eyelusion'], D['near_duplicates']]
cols = [ACC, ACC, GREY, GREY]
ax[0].bar(range(4), vals, color=cols, width=0.55)
for i, v in enumerate(vals):
    ax[0].text(i, v + 6, str(v), ha='center', va='bottom', fontsize=6.5)
ax[0].set_xticks(range(4), labels, fontsize=5)
ax[0].tick_params(axis='x', length=0)
ax[0].set_ylabel('items')
ax[0].set_ylim(0, max(vals) * 1.18)
ax[0].set_title('(a) archive', loc='left')
times = []
for it in SUM['items']:
    t = dt.datetime.fromisoformat(it['time'])
    if t.date() == dt.date(2026, 10, 8):
        times.append(t.hour + t.minute / 60)
times = np.array(times)
bins = np.arange(np.floor(times.min() * 4) / 4, np.ceil(times.max() * 4) / 4 + 0.25, 0.25)
ax[1].hist(times, bins=bins, color=ACC)
ax[1].axvline(16, color='black', ls='--', lw=0.7)
ax[1].text(15.95, ax[1].get_ylim()[1] * 0.92, 'snow park ', ha='right', fontsize=6)
ax[1].text(16.05, ax[1].get_ylim()[1] * 0.92, ' museum', ha='left', fontsize=6)
ax[1].set_xlabel('hour of day, 8 Oct 2026')
ax[1].set_ylabel('items per 15 min')
ax[1].set_title('(b) capture times', loc='left')
fig.tight_layout(pad=0.3)
fig.savefig(f'{OUT}/fig_dataset.pdf')
plt.close(fig)

# ---------------- Fig. score as a piano roll over beats
rows = [r for r in SC['score']]
lanes = ['intro', 'single', 'burst', 'grid', 'clip', 'flash', 'outro']
names = {'intro': 'title', 'single': 'single photo', 'burst': 'half-beat burst', 'grid': 'grid',
         'clip': 'video clip', 'flash': 'flash', 'outro': 'finale'}
fig, ax = plt.subplots(figsize=(7.16, 1.5))
for r in rows:
    if r['type'] not in lanes:
        continue
    y = len(lanes) - 1 - lanes.index(r['type'])
    col = ACC if r['type'] in ('clip', 'flash') else GREY
    if r['type'] == 'flash':
        ax.plot(r['start'] + r['len'] / 2, y, marker='D', ms=4, color=ACC)
        ax.annotate('SADHU MODE flash', (r['start'], y), xytext=(4, -1), textcoords='offset points', fontsize=5.5, va='center')
        continue
    ax.barh(y, r['len'], left=r['start'], height=0.62, color=col, edgecolor='white', lw=0.3)
end = max(r['start'] + r['len'] for r in rows)
for b in range(0, int(end) + 1, 16):
    ax.axvline(b, color='#dddddd', lw=0.4, zorder=0)
ax.set_yticks(range(len(lanes)), [names[l] for l in reversed(lanes)], fontsize=6.5)
ax.set_xlim(0, end)
ax.set_xlabel('beat index $\\kappa$ (grid lines every 16 beats)')
ax.spines['left'].set_visible(False)
ax.tick_params(axis='y', length=0)
fig.tight_layout(pad=0.3)
fig.savefig(f'{OUT}/fig_score.pdf')
plt.close(fig)

# ---------------- Fig. metrical structure: boundary levels + event lengths
def level(k):
    if abs(k - round(k)) > 1e-6:
        return 'off-beat\n(half beat)'
    k = int(round(k))
    if k % 4 == 0:
        return '4-beat\ngroup'
    if k % 2 == 0:
        return '2-beat\ngroup'
    return 'beat'
bounds = []
for r in rows:
    if r['type'] in ('intro', 'outro'):
        continue
    if r['type'] == 'burst':
        n = len(r.get('items') or [1])
        bounds += [r['start'] + i * r['len'] / n for i in range(n)]
    else:
        bounds.append(r['start'])
order = ['4-beat\ngroup', '2-beat\ngroup', 'beat', 'off-beat\n(half beat)']
cnt = Counter(level(b) for b in bounds)
lens = Counter()
for r in rows:
    if r['type'] in ('intro', 'outro'):
        continue
    if r['type'] == 'burst':
        n = len(r.get('items') or [1])
        lens[r['len'] / n] += n
    else:
        lens[r['len']] += 1
fig, ax = plt.subplots(1, 2, figsize=(3.5, 1.7))
v = [cnt[o] for o in order]
share = np.array(v) / sum(v) * 100
expected = np.array([1 / 8, 1 / 8, 2 / 8, 4 / 8]) * 100   # share of half-beat slots at each strongest level
ax[0].bar(range(4), share, color=[ACC, ACC, ACC, GREY], width=0.6, label='cuts in the reel')
ax[0].plot(range(4), expected, 'k_', ms=14, mew=1.2, label='uniform over slots')
for i, s_ in enumerate(share):
    ax[0].text(i, s_ + 1.5, f'{s_:.0f}%', ha='center', fontsize=6)
ax[0].set_xticks(range(4), order, fontsize=5.6)
ax[0].set_ylabel('share of boundaries (%)')
ax[0].set_ylim(0, 68)
ax[0].legend(frameon=False, loc='upper left', fontsize=5.4)
ax[0].set_title('(a) metrical level of cuts', loc='left')
ks = sorted(lens)
ax[1].bar(range(len(ks)), [lens[k] for k in ks], color=ACC, width=0.6)
ax[1].set_xticks(range(len(ks)), [f'{k:g}' for k in ks], fontsize=6.5)
ax[1].set_xlabel('event length (beats)')
ax[1].set_ylabel('events')
ax[1].set_title('(b) shot lengths', loc='left')
fig.tight_layout(pad=0.3)
fig.savefig(f'{OUT}/fig_meter.pdf')
plt.close(fig)

# ---------------- Fig. sync vs perception band
S = R['sync']
fig, ax = plt.subplots(1, 2, figsize=(3.5, 1.75), sharey=True)
for k, (key, lab, col) in enumerate([('gaalipata', 'Gaalipata (timed)', ACC), ('ilahi', 'Ilahi (control)', GREY)]):
    o = np.array(S[key]['offsets_ms'])
    hp = S[key]['half_period_ms'] / 2
    ax[k].axvspan(-125, 45, color=LIGHT, lw=0, zorder=0)
    ax[k].axvspan(0, 1000 / 30, color=ACC, alpha=0.18, lw=0, zorder=0)
    bins = np.arange(-hp, hp + 1e-9, 1000 / 30 / 2)
    ax[k].hist(o, bins=bins, color=col, zorder=2)
    ax[k].set_xlim(-130, 130)
    ax[k].axvline(45, color='black', lw=0.6, ls=':')
    ax[k].text(47, ax[k].get_ylim()[1] * 0.9 if k else 55, '+45 ms', fontsize=5.5)
    ax[k].set_title(lab, loc='left')
    ax[k].set_xlabel('sound-leads offset (ms)')
ax[0].set_ylabel('detected cuts')
handles = [Patch(color=LIGHT, label='ITU-R BT.1359 detectability band'),
           Patch(color=ACC, alpha=0.18, label='predicted $[0, 1/f)$')]
fig.legend(handles=handles, loc='upper center', ncol=2, frameon=False, fontsize=6, bbox_to_anchor=(0.5, 1.02))
fig.tight_layout(pad=0.3, rect=(0, 0, 1, 0.88))
fig.savefig(f'{OUT}/fig_sync.pdf')
plt.close(fig)

json.dump({'boundary_levels': {o.replace('\n', ' '): cnt[o] for o in order}, 'n_boundaries': len(bounds),
           'event_lengths': {f'{k:g}': lens[k] for k in ks},
           'n_items_on_day': int(len(times))}, open(f'{OUT}/fig_stats.json', 'w'), indent=1)
print('figures written')
