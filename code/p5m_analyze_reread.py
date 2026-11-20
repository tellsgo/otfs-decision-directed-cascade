"""Summary of p5m_reread.json against the receivers of Table II on the same frames (results/v22/p5_r3_w14.json,
p5_r3_std2.json), with paired user-cluster bootstrap intervals (2000 resamples, ratio of linear means, dB).

  python p5m_analyze_reread.py RERE.json OUT.json
"""
import json
import math
import os
import sys

import numpy as np

V21 = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results', 'v22')
rr = json.load(open(sys.argv[1])); w = json.load(open(f'{V21}/p5_r3_w14.json')); st = json.load(open(f'{V21}/p5_r3_std2.json'))
db = lambda x: 10 * math.log10(x)


def boot(a, b, users, B=2000, seed=0):
    a, b, u = np.asarray(a), np.asarray(b), np.asarray(users)
    uu = np.unique(u); idx = {x: np.where(u == x)[0] for x in uu}; rng = np.random.default_rng(seed); out = []
    for _ in range(B):
        sel = np.concatenate([idx[x] for x in rng.choice(uu, len(uu))])
        out.append(10 * np.log10(a[sel].mean() / b[sel].mean()))
    return [float(np.quantile(out, .025)), float(np.quantile(out, .975))]


res = {}
for key, o in rr.items():
    assert o['users'] == w[key]['users'] == st[key]['users'], key
    u = o['users']; rec = {}
    E = dict(C=o['C'], R2=o['R2'], R3=o['R3'], Cref=w[key]['C'], Cp1=w[key]['C_stack2'], Cp2=w[key]['C_stack3'], S2=st[key]['S2'], S3=st[key]['S3'])
    for n, x in E.items():
        rec[n] = dict(nmse=db(np.mean(x['err_frames'])), ber=sum(x['biterr_frames']) / (o['nbits'] * len(x['biterr_frames'])), biterr=sum(x['biterr_frames']))
    rec['frame_max_abs_db_C'] = float(np.max(np.abs(10 * np.log10(np.array(E['C']['err_frames']) / np.array(E['Cref']['err_frames'])))))
    for a, b in (('S3', 'R3'), ('S3', 'R2'), ('R3', 'Cp1'), ('R2', 'Cp1'), ('R3', 'C'), ('R2', 'C'), ('R3', 'R2'), ('S2', 'R2')):
        rec[f'{a}_minus_{b}'] = rec[a]['nmse'] - rec[b]['nmse']
        rec[f'{a}_minus_{b}_ci'] = boot(E[a]['err_frames'], E[b]['err_frames'], u)
    res[key] = rec
json.dump(res, open(sys.argv[2], 'w'), indent=1)
f = lambda r, n: f"{r[n]['nmse']:7.2f}"
print('key                    C     Cref    C+1    C+2     R2     R3     S2     S3 | S3-R3 [ci]  R3-C+1  R3-C  R3-R2 | BER R3 S3 | maxframeC')
for k, r in res.items():
    print(f"{k:19s}", *[f(r, n) for n in ('C', 'Cref', 'Cp1', 'Cp2', 'R2', 'R3', 'S2', 'S3')],
          f"| {r['S3_minus_R3']:.2f} {np.round(r['S3_minus_R3_ci'], 2).tolist()} {r['R3_minus_Cp1']:.2f} {r['R3_minus_C']:.2f} {r['R3_minus_R2']:.2f}",
          f"| {r['R3']['ber']:.2e} {r['S3']['ber']:.2e} | {r['frame_max_abs_db_C']:.3f}")
