"""Table VI and Sec. V-G: residual structure after the linear anchor of every cascade stage, with the test in
residual_test/residual_test.py (CPU).

For stage s the input x is the window vector the stage-s anchor reads (stage 1: the |kappa| <= 7 windows of the raw
frame, stages 2 and 3: the |kappa| <= 14 windows after cancellation), r = H - A_s is the residual of its anchor, and
the tier-3 prediction is the correction of the trained stage network, p = f_s(A_s) = H_s - A_s.
Training residuals: NTR frames of the training users at the fixed speed and SNR (fresh generator), held-out
residuals: the frames of Table II (batches 0..NTE/64-1).

  P5M_SNRS=20 python p5m_resid.py SPEED OUTDIR [NTR] [NTE]
"""
import json
import os
import sys

import torch

from p5m_common import (DEV, LMMSE_ROOT, ROOT, RUNS, SNRS, AnchorBank, Link, PathBank, Scenario, StageAnchors,
                        TRAIN_CITIES, PATHS, decide, frames, get_layout, load_net, nmse_db, regress, stage2_input,
                        wide_link, window_vectors)

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'residual_test'))
from residual_test import analyze  # noqa: E402

V = float(sys.argv[1]); OUTD = sys.argv[2]; NTR = int(sys.argv[3]) if len(sys.argv) > 3 else 1024
NTE = int(sys.argv[4]) if len(sys.argv) > 4 else 512
SNR = SNRS[0]; os.makedirs(OUTD, exist_ok=True)
link = Link(layout=get_layout('std'), data_tx=(0,)); link2 = wide_link(link, 14)
a1 = AnchorBank(link, 'std', speed_range=(30.0, 800.0), snrs=SNRS, device=DEV, root=LMMSE_ROOT)
nets = [load_net(f'{RUNS}/reg_std_ss_v800/best.pt', dev=DEV)] + [load_net(f'{RUNS}/cas{k}_std_ss_v800/best.pt', dev=DEV) for k in (2, 3)]
ancs = [None] + [StageAnchors(f'{RUNS}/cas{k}_std_ss_v800', None, link2, device=DEV) for k in (2, 3)]
tr = Scenario(PathBank(PATHS, TRAIN_CITIES, 'train', device=DEV), link, (30.0, 800.0))


@torch.no_grad()
def run(d):
    """Per stage: (window vector x, residual r = H - A, network correction p = H_s - A)."""
    out = []
    Hin = d['Hls']; lk = link
    for s in range(3):
        if s == 0:
            A = a1(Hin, d['snr_db'])
        else:
            D = decide(link, d['Y'], H, d['guard'], d['snr_db'])
            Hin = stage2_input(link, link2, d['Y'], H, D); lk = link2
            A = ancs[s](Hin, d['snr_db'])
        n, sc, _ = nets[s]; H = regress(n, A, d['snr_db'], sc)
        out.append((window_vectors(lk, Hin).flatten(1), (d['H'] - A).flatten(1), (H - A).flatten(1)))
    return out


def collect(batches, keep_p):
    acc = [([], [], []) for _ in range(3)]
    for d in batches:
        for s, trip in enumerate(run(d)):
            for lst, t in zip(acc[s], trip if keep_p else trip[:2]):
                lst.append(t.to(torch.complex64))
    return [tuple(torch.cat(x) if x else None for x in a) for a in acc]


g = torch.Generator(device=DEV); g.manual_seed(20261104)
TR = collect((tr.draw(64, g, speed=V, snr=SNR) for _ in range(NTR // 64)), False)
TE = collect((frames('test', SNR, V, b, link) for b in range(NTE // 64)), True)
summary = {}
for s in range(3):
    (x_tr, r_tr, _), (x_te, r_te, p_te) = TR[s], TE[s]
    res = analyze(r_tr, x_tr, r_te, x_te, p_te=p_te, grid=(16, 64, 128), K=512, log=lambda *a: print(*a, flush=True))
    json.dump(res, open(f'{OUTD}/resid_snr{SNR:g}_v{V:g}_S{s + 1}.json', 'w'), indent=1)
    summary[f'S{s + 1}'] = res['verdict']
    print('STAGE', s + 1, res['verdict'], flush=True)
json.dump(summary, open(f'{OUTD}/resid_snr{SNR:g}_v{V:g}_summary.json', 'w'), indent=1)
print('RESID DONE', flush=True)
