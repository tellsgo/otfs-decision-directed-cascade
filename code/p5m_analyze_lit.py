"""Summary of p5m_lit.json against the proposed cascade on the same frames (results/v22/p5_r3_std2.json), with paired
user-cluster bootstrap intervals of the NMSE difference (2000 resamples, ratio of linear means, as in the paper).

  python p5m_analyze_lit.py LIT.json OUT.json
"""
import json
import math
import os
import sys

import numpy as np

V21 = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results', 'v22')
lit = json.load(open(sys.argv[1])); std = json.load(open(f'{V21}/p5_r3_std2.json'))
db = lambda x: 10 * math.log10(x)


def boot(a, b, users, B=2000, seed=0):
    """dB of mean(a)/mean(b), 95% interval over user resamples."""
    a, b, u = np.asarray(a), np.asarray(b), np.asarray(users)
    uu = np.unique(u); idx = {x: np.where(u == x)[0] for x in uu}; rng = np.random.default_rng(seed); out = []
    for _ in range(B):
        sel = np.concatenate([idx[x] for x in rng.choice(uu, len(uu))])
        out.append(10 * np.log10(a[sel].mean() / b[sel].mean()))
    return [float(np.quantile(out, .025)), float(np.quantile(out, .975))]


res = {}
for key, o in lit.items():
    ref = std[key]; assert ref['users'] == o['users'], key
    r = res[key] = {}
    for nm, x in o.items():
        if isinstance(x, dict):
            r[nm] = dict(nmse=db(np.mean(x['err_frames'])), ber=sum(x['biterr_frames']) / (o['nbits'] * len(x['biterr_frames'])))
    for s in (1, 2, 3):
        r[f'S{s}'] = dict(nmse=db(np.mean(ref[f'S{s}']['err_frames'])),
                          ber=sum(ref[f'S{s}']['biterr_frames']) / (ref['nbits'] * len(ref[f'S{s}']['biterr_frames'])))
    best = min((nm for nm in r if nm.startswith('Lit')), key=lambda nm: r[nm]['nmse'])
    r['best_lit'] = best
    r['S3_minus_bestlit'] = r['S3']['nmse'] - r[best]['nmse']
    r['S3_minus_bestlit_ci'] = boot(ref['S3']['err_frames'], o[best]['err_frames'], o['users'])
json.dump(res, open(sys.argv[2], 'w'), indent=1)
for key, r in res.items():
    print(f"{key:18s}", ' '.join(f"{nm}={r[nm]['nmse']:.2f}" for nm in ('LitN_c3_S1', 'LitW_c0_S2', 'LitW_c3_S2', 'LitW_c3_S3', 'S3')),
          f"best={r['best_lit']} S3-best={r['S3_minus_bestlit']:.2f} {np.round(r['S3_minus_bestlit_ci'], 2).tolist()}",
          f"BER LitW_c3_S3={r['LitW_c3_S3']['ber']:.2e} S3={r['S3']['ber']:.2e}")
