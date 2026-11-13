"""Rebuild the LMMSE anchors of the cascade stages (runs_v21/cas*/stage_anchor_snr*.pt).

The anchors are 7 x 1.9 GB per stage network, too large for the release, so they are rebuilt from the
released networks with the producer of `cascade train`: frames of the training cities passed through the
earlier stages.  Stages that need an earlier stage (cas3_*) must come after it (cas2_*), as in runs.txt.
A stage whose 7 anchors already exist is skipped.

  python build_stage_anchors.py ROOT cas2_std_ss_v800 cas3_std_ss_v800 ...

Build on the GPU.  The frames come from the CUDA random generator with the seeds of training, and a GPU build
differs from the anchors of the paper by 1 to 2.5 % (Frobenius norm, numerical differences only); the NMSE of the
cascade evaluations then moves by at most 0.004 dB.  OTFS_DEV=cpu runs (about 45 min per SNR point), but the CPU
generator draws other frames and the anchor differs by about 77 %, so the cascade rows will not match the paper.
"""
import json
import os
import sys

import torch

from otfs5.anchor import SNR_GRID
from otfs5.cascade import PATHS, Cascade, StageAnchors
from otfs5.sim import TRAIN_CITIES, PathBank, Scenario

DEV = os.environ.get('OTFS_DEV', 'cuda')
root = sys.argv[1]
for name in sys.argv[2:]:
    out = f'{root}/runs_v21/{name}'
    if all(os.path.exists(f'{out}/stage_anchor_snr{s:+.1f}.pt') for s in SNR_GRID):
        print('[skip] anchors of', name, flush=True)
        continue
    c = json.load(open(f'{out}/config.json'))
    prev = [f'{root}/{x}' for x in c['prev'].split(',') if x]
    cas = Cascade(f"{root}/{c['stage1']}", prev, c['kmax2'], c['speed_hi'], device=DEV, layout=c.get('layout', 'std'))
    tr = Scenario(PathBank(PATHS, TRAIN_CITIES, 'train', device=DEV), cas.link, (30.0, c['speed_hi']))

    def producer_for_snr(s):
        def prod(bs, g):
            d = tr.draw(bs, g, snr=s)
            return d['H'], cas.next_input(d, cas.chain(d)[-1])
        return prod

    torch.manual_seed(c['seed'])
    StageAnchors(out, producer_for_snr, cas.link2, device=DEV)
    print('anchors built:', name, flush=True)
