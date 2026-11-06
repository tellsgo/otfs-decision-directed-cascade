"""Table V and Sec. V-F: the iterative embedded-pilot read-out with data cancellation of the literature
(reference [li2024splitpilot] of the paper, with the three-sigma threshold of reference [raviteja2019embedded]), on the
frames of Table II (CPU).  Stage 1 reads the |kappa| <= 7 window, Hhat = window / sqrt(Ep), bins below c*sigma/sqrt(Ep) set to zero.
Stage s >= 2 detects with the previous estimate, cancels the decided data and re-reads the window
(Lit-N: |kappa| <= 7, the published rule; Lit-W: |kappa| <= 14, the window of the proposed cascade).

  python p5m_lit.py OUT.json [NB]
"""
import json
import math
import os
import sys

import torch

from p5m_common import (DEV, SNRS, SPEEDS, Link, frame_errors, frames, get_layout, nmse_db, wide_link)
from otfs5.baselines import threshold_estimator
from otfs5.twostage import decide, stage2_input

OUT = sys.argv[1]; NB = int(sys.argv[2]) if len(sys.argv) > 2 else 8
link = Link(layout=get_layout('std'), data_tx=(0,)); link2 = wide_link(link, 14)
VARIANTS = {f'Lit{w}_c{c:g}': (w, c) for w in ('N', 'W') for c in (0.0, 3.0)}


def readout(lk, Y, snr_db, c):
    Hls = lk.ls(Y)
    return threshold_estimator(lk, Hls, snr_db, c=c) if c > 0 else Hls


res = {}
with torch.no_grad():
    for split in ('test', 'unseen'):
        for snr in SNRS:
            for v in SPEEDS:
                key = f'{split}_snr{snr:g}_v{v:g}'; o = res[key] = {'users': []}
                for name in VARIANTS:
                    for s in (1, 2, 3):
                        o[f'{name}_S{s}'] = dict(err_frames=[], biterr_frames=[])
                for b in range(NB):
                    d = frames(split, snr, v, b, link); o['users'] += d['idx'].tolist()
                    for name, (w, c) in VARIANTS.items():
                        lk = link if w == 'N' else link2
                        H = readout(link, d['Y'], d['snr_db'], c)
                        for s in (1, 2, 3):
                            if s > 1:
                                D = decide(link, d['Y'], H, d['guard'], d['snr_db'])
                                Hls = stage2_input(link, lk, d['Y'], H, D)
                                H = threshold_estimator(lk, Hls, d['snr_db'], c=c) if c > 0 else Hls
                            o[f'{name}_S{s}']['err_frames'] += nmse_db(H, d['H'])[1].tolist()
                            o[f'{name}_S{s}']['biterr_frames'] += frame_errors(link, d, H).tolist()
                o['nbits'] = int((~d['guard']).sum()) * 2
                print(key, {k: round(10 * math.log10(sum(x['err_frames']) / len(x['err_frames'])), 2)
                            for k, x in o.items() if isinstance(x, dict)}, flush=True)
                json.dump(res, open(OUT + '.tmp', 'w')); os.replace(OUT + '.tmp', OUT)
print('LIT DONE', flush=True)
