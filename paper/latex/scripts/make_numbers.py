#!/usr/bin/env python3
"""Write numbers.tex: every number quoted in the paper, computed from the result files."""
import json, numpy as np
from scipy import stats

R = json.load(open('data/paper_results.json'))
L = json.load(open('data/local_results.json'))
F = json.load(open('figs/fig_stats.json'))
O = json.load(open('data/onset_phase.json'))
D, S, DL, EM = R['dataset'], R['sync'], R['description_length'], R['executed_meta']
T = float(np.median(np.diff(json.load(open('/home/claude/montage/plan_galipata_faint.json'))['beat_times'])))
fps = 30
win = 1000 / fps


def fmt_int(n):
    return f'{int(n):,}'.replace(',', '{,}')


def sync_stats(key):
    o = np.array(S[key]['offsets_ms'])
    n = len(o)
    hits = int(np.sum(np.abs(o) <= win + 1e-6))
    p = stats.binomtest(hits, n, S[key]['chance'], alternative='greater').pvalue
    return dict(n=n, hits=hits, rate=hits / n * 100, chance=S[key]['chance'] * 100, p=p,
                pred=np.mean((o >= -1e-6) & (o < win)) * 100, itu=np.mean((o <= 45) & (o >= -125)) * 100,
                median=float(np.median(o)), neg=np.mean(o < 0) * 100)


def sci(p):
    if p >= 0.01:
        return f'{p:.2f}'
    e = int(np.floor(np.log10(p)))
    return f'{p / 10 ** e:.1f}\\times10^{{{e}}}'


g, il = sync_stats('gaalipata'), sync_stats('ilahi')
lv = F['boundary_levels']
nb = F['n_boundaries']
obs = np.array([lv['4-beat group'], lv['2-beat group'], lv['beat'], lv['off-beat (half beat)']])
chi = stats.chisquare(obs, nb * np.array([1 / 8, 1 / 8, 2 / 8, 4 / 8]))
on_x, on_y = np.array(O['shift_ms']), np.array(O['onset'])
rt = L['retiming'][0]
types = R['executed_types']

N = {
    'NMediaFiles': fmt_int(D['media_files']), 'NImg': fmt_int(D['media_files'] - D['media_videos']),
    'NVid': fmt_int(D['media_videos']), 'NVidEye': fmt_int(D['media_videos_eyelusion']),
    'NItems': fmt_int(D['manifest_items']), 'NVidKept': fmt_int(D['videos']),
    'VideoMinutes': f"{D['video_seconds'] / 60:.1f}",
    'NExif': fmt_int(D['time_src'].get('exif', 0)), 'NMtime': fmt_int(D['time_src'].get('mtime', 0)),
    'NCreation': fmt_int(D['time_src'].get('creation_time', 0)), 'NOnDay': fmt_int(F['n_items_on_day']),
    'NFaces': fmt_int(D['faces_detected']), 'NImgFaces': fmt_int(D['images_with_faces']),
    'NFacesAssigned': fmt_int(D['faces_assigned']), 'NPeople': str(len(D['people'])), 'NDup': fmt_int(D['near_duplicates']),
    'PlanBytes': fmt_int(DL['plan_bytes_without_beats']), 'BeatBytes': fmt_int(DL['beat_times_bytes']),
    'IntentBytes': fmt_int(DL['plan_bytes_without_beats'] + DL['beat_times_bytes']),
    'ScoreKB': f"{(DL['plan_bytes_without_beats'] + DL['beat_times_bytes']) / 1000:.1f}",
    'ExecScoreBytes': fmt_int(DL['score_bytes']), 'RawBytes': fmt_int(DL['raw_pixel_bytes']),
    'RawGB': f"{DL['raw_pixel_bytes'] / 1e9:.1f}", 'EncMB': f"{DL['encoded_video_bytes'] / 1e6:.1f}",
    'RatioRaw': f"{DL['raw_pixel_bytes'] / (DL['plan_bytes_without_beats'] + DL['beat_times_bytes']) / 1e6:.1f}",
    'RatioEnc': fmt_int(round(DL['encoded_video_bytes'] / (DL['plan_bytes_without_beats'] + DL['beat_times_bytes']))),
    'NFrames': fmt_int(DL['frames']),
    'ReelSeconds': f"{EM['seconds']:.1f}", 'NShownExec': str(EM['shown_items']), 'NMosaic': str(EM['mosaic_items']),
    'NEvents': str(EM['segments']), 'NSingles': str(types.get('single', 0)), 'NBursts': str(types.get('burst', 0)),
    'NGrids': str(types.get('grid', 0)), 'NClips': str(types.get('clip', 0)),
    'PeriodMs': f'{T * 1000:.0f}', 'BPM': f'{60 / T:.1f}', 'HalfMs': f'{T / 2 * 1000:.1f}', 'QuarterMs': f'{T / 4 * 1000:.1f}',
    'NBeats': str(L['beats']),
    'OnsetPeakMs': f"{on_x[np.argmax(on_y)]:+.1f}", 'OnsetRatio': f"{on_y.max() / on_y.mean():.1f}",
    'NCuts': str(g['n']), 'NPlannedB': str(S['planned_boundaries']), 'NHard': str(S['planned_hard_cuts']),
    'NHardFound': str(round(S['recall_hard_within_1frame'] * S['planned_hard_cuts'])),
    'HardRecall': f"{S['recall_hard_within_1frame'] * 100:.1f}",
    'NSoft': str(S['transitions'].get('fade', 0) + S['transitions'].get('zoom', 0)),
    'GHits': str(g['hits']), 'GRate': f"{g['rate']:.1f}", 'GChance': f"{g['chance']:.1f}", 'GP': sci(g['p']),
    'GPred': f"{g['pred']:.1f}", 'GITU': f"{g['itu']:.1f}", 'GMedian': f"{g['median']:.1f}", 'GNeg': f"{g['neg']:.1f}",
    'IHits': str(il['hits']), 'IRate': f"{il['rate']:.1f}", 'IChance': f"{il['chance']:.1f}", 'IP': sci(il['p']),
    'IPred': f"{il['pred']:.1f}", 'IITU': f"{il['itu']:.1f}", 'IMedian': f"{il['median']:.1f}", 'IBPM': f"{S['ilahi']['bpm']:.1f}",
    'IDur': f"{S['ilahi']['duration_s']:.1f}",
    'LvFour': str(lv['4-beat group']), 'LvTwo': str(lv['2-beat group']), 'LvBeat': str(lv['beat']), 'LvOff': str(lv['off-beat (half beat)']),
    'LvFourPct': f"{lv['4-beat group'] / nb * 100:.1f}", 'LvTwoPct': f"{lv['2-beat group'] / nb * 100:.1f}",
    'LvBeatPct': f"{lv['beat'] / nb * 100:.1f}", 'LvOffPct': f"{lv['off-beat (half beat)'] / nb * 100:.1f}",
    'OnBeatPct': f"{obs[:3].sum() / nb * 100:.1f}", 'NBound': str(nb),
    'ChiSq': f'{chi.statistic:.1f}', 'ChiP': sci(chi.pvalue),
    'LenHalf': str(F['event_lengths'].get('0.5', 0)), 'LenOne': str(F['event_lengths'].get('1', 0)),
    'LenTwo': str(F['event_lengths'].get('2', 0)), 'LenFour': str(F['event_lengths'].get('4', 0)),
    'LenClip': str(F['event_lengths'].get('11.5', 0)),
    'RtNat': f"{rt['natural_beats']:.2f}", 'RtErrMs': f"{rt['err_beats'] * T * 1000:.1f}", 'RtUsed': f"{rt['src_used_frac'] * 100:.1f}",
}
B = json.load(open('data/build_timeline.json'))
_m = lambda t: int(t[:2]) * 60 + int(t[3:])
_first = _m(B['code_versions']['v1'])
N.update({
    'CodeVersions': str(len(B['code_versions'])), 'CodeSpanMin': str(_m(B['code_versions']['v11']) - _first),
    'FirstReelMin': str(_m(B['videos'][0][1]) - _first),
    'PublishedMin': str(_m('09:22') - _first), 'AllReelsMin': str(_m(B['videos'][-1][1]) - _first),
    'VideosWritten': str(len(B['videos'])),
    'PlanFiles': str(sum(3 if k.endswith('x3') else 1 for k in B['plans'])),
    'CoreLines': fmt_int(sum(B['core_lines'].values())), 'CoreDefs': str(sum(B['core_top_level_defs'].values())),
    'LinesAnalyze': str(B['core_lines']['analyze.py']), 'LinesSheets': str(B['core_lines']['sheets.py']),
    'LinesRender': fmt_int(B['core_lines']['render.py']),
})
ex = R['executed']; cp = R['candidates_per_person']
_st = sum(ex['seats'].values()); _ct = sum(cp.values())
N.update({
    'SeatTop': str(ex['seats']['P01']), 'SeatSecond': str(ex['seats']['P02']),
    'CandTop': str(cp['P01']), 'CandSecond': str(cp['P02']),
    'CandRatioPct': f"{(cp['P01'] / cp['P02'] - 1) * 100:.0f}",
    'AttRatio': f"{ex['attention']['P01'] / ex['attention']['P02']:.2f}",
    'PresTop': f"{ex['presence_s']['P01']:.1f}", 'PresSecond': f"{ex['presence_s']['P02']:.1f}",
    'SeatAttSpread': f"{ex['seat_attention_p90_p10']:.0f}",
    'GiniSeats': f"{ex['gini_seats']:.2f}", 'GiniAtt': f"{ex['gini_attention']:.2f}",
    'MinSeats': str(ex['min_seats']), 'SeatTotal': str(_st),
    'TopCandShare': f"{cp['P01'] / _ct * 100:.1f}", 'TopSeatShare': f"{ex['seats']['P01'] / _st * 100:.1f}",
    'SecondCandShare': f"{cp['P02'] / _ct * 100:.1f}", 'SecondSeatShare': f"{ex['seats']['P02'] / _st * 100:.1f}",
})
with open('numbers.tex', 'w') as f:
    for k, v in N.items():
        f.write(f'\\newcommand{{\\{k}}}{{{v}}}\n')
json.dump(N, open('data/numbers.json', 'w'), indent=1)
print(len(N), 'macros'); print({k: N[k] for k in ('GRate', 'GP', 'IRate', 'IP', 'ChiSq', 'ChiP', 'RatioRaw', 'RtErrMs', 'OnsetRatio', 'HardRecall')})
