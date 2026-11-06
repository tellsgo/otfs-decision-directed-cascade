"""Table IV and Sec. V-E: the training-free version of the stage-matched controls (CPU).

Every stage is an LMMSE anchor with empirical second moments (no networks), built on the CPU for one SNR:
  S1-lin   : the stage-1 anchor (|kappa| <= 7, cached std AnchorBank)
  S2-lin   : decide with S1-lin, cancel, LMMSE on the |kappa| <= 14 window of the cancelled frame
  S3-lin   : the same with S2-lin
  C-lin    : LMMSE on the |kappa| <= 14 window of the raw frame (cached w14 AnchorBank).  By Lemma 1 of the paper
             every linear stage without cancellation that re-reads the raw frame, with or without the
             previous linear estimate as a further input, equals C-lin, so C-lin is the stage-matched linear control
             at every depth.
  Ceil-lin : LMMSE on the |kappa| <= 14 window of the same frame without data (perfect cancellation), the ceiling.
Statistics: 8192 training frames per anchor, speeds 30-800 km/h, the fixed SNR, diagonal loading 1e-6 (as the learned
cascade).  Evaluation on the frames of Table II (seen cities, batches 0..NB-1).  Also records the wide-window data
energy before and after each cancellation of the linear chain, the window noise and the pilot response.

With P5M_SAME_N=1 every anchor, S1-lin and C-lin included, is rebuilt from P5M_NDRAW training frames (the same count
for all five, against the finite-sample loss of the sample LMMSE), and both the seen and the unseen frames are scored.

  P5M_SNRS=20 python p5m_linear.py OUT.json [NB]
  P5M_SNRS=20 P5M_SAME_N=1 P5M_NDRAW=32768 python p5m_linear.py OUT.json 8     # Table IV of the paper
The LMMSE matrices are cached in lin_anchors_v21/ (about 9 GB per SNR with 32768 frames).
"""
import json
import math
import os
import sys

import torch

from p5m_common import (DEV, LMMSE_ROOT, ROOT, SNRS, SPEEDS, AnchorBank, Link, PathBank, Scenario, TRAIN_CITIES,
                        WindowPower, as_frame, conv, data_only, decide, frame_errors, frames, get_layout, nmse_db,
                        pilot_frame, stage2_input, wide_link, PATHS)
from otfs5.twostage import GenericLMMSE

OUT = sys.argv[1]; NB = int(sys.argv[2]) if len(sys.argv) > 2 else 8
assert len(SNRS) == 1, 'one SNR per run (memory)'
SNR = SNRS[0]; CACHE = f'{ROOT}/lin_anchors_v21'; os.makedirs(CACHE, exist_ok=True)
NDRAW = int(os.environ.get('P5M_NDRAW', '8192')); SAME_N = os.environ.get('P5M_SAME_N') == '1'
SPLITS = ('test', 'unseen') if SAME_N else ('test',)

link = Link(layout=get_layout('std'), data_tx=(0,)); link2 = wide_link(link, 14)
linkp = Link(layout=get_layout('std'), data_tx=())          # same frame without data (pilots only)
lw = Link(layout=get_layout('w14'), data_tx=(0,))
if not SAME_N:
    a1 = AnchorBank(link, 'std', speed_range=(30.0, 800.0), snrs=SNRS, device=DEV, root=LMMSE_ROOT)
    aw = AnchorBank(lw, 'w14', speed_range=(30.0, 800.0), snrs=SNRS, device=DEV, root=LMMSE_ROOT)
tr = Scenario(PathBank(PATHS, TRAIN_CITIES, 'train', device=DEV), link, (30.0, 800.0))
trp = Scenario(PathBank(PATHS, TRAIN_CITIES, 'train', device=DEV), linkp, (30.0, 800.0))
stages = []


def chain(d, upto):
    """Estimates of the linear stages 1..upto and the wide-window inputs they produce."""
    H = a1(d['Hls'], d['snr_db']); out = [H]
    for A in stages[:upto - 1]:
        D = decide(link, d['Y'], H, d['guard'], d['snr_db'])
        H = A(stage2_input(link, link2, d['Y'], H, D)); out.append(H)
    return out


def cached(name, producer, lk=None):
    lk = link2 if lk is None else lk
    f = f'{CACHE}/{name}_snr{SNR:+.1f}_n{NDRAW}.pt'
    if os.path.exists(f):
        G = GenericLMMSE.__new__(GenericLMMSE); G.W = torch.load(f); G.link_obs = lk; G.shape = (4, 4, 64, 128)
        return G
    G = GenericLMMSE(producer, lk, n_draws=NDRAW, device=DEV)
    torch.save(G.W, f + '.tmp'); os.replace(f + '.tmp', f)
    print('built', name, flush=True)
    return G


with torch.no_grad():
    if SAME_N:
        g1 = cached('S1lin', lambda bs, g: (lambda d: (d['H'], d['Hls']))(tr.draw(bs, g, snr=SNR)), link)
        gw = cached('Clin', lambda bs, g: (lambda d: (d['H'], link2.ls(d['Y'])))(tr.draw(bs, g, snr=SNR)))
        a1 = lambda Hls, snr_db: g1(Hls)
        aw = lambda Hls, snr_db: gw(Hls)        # lw and link2 read the same windows
    for s in (2, 3):
        def prod(bs, g, s=s):
            d = tr.draw(bs, g, snr=SNR); H = chain(d, s - 1)[-1]
            D = decide(link, d['Y'], H, d['guard'], d['snr_db'])
            return d['H'], stage2_input(link, link2, d['Y'], H, D)
        stages.append(cached(f'S{s}lin', prod))

    def prodp(bs, g):
        d = trp.draw(bs, g, snr=SNR); return d['H'], link2.ls(d['Y'])
    ceil = cached('Ceil', prodp)
    wp = WindowPower(link2)
    res = {}
    for split, v in [(sp, v) for sp in SPLITS for v in SPEEDS]:
        rec = {k: [] for k in ('users', 'pilot', 'before', 'after1', 'after2', 'noise', 'ser1', 'ser2',
                               'err_S1lin', 'err_S2lin', 'err_S3lin', 'err_Clin', 'err_Ceil',
                               'biterr_S1lin', 'biterr_S2lin', 'biterr_S3lin', 'biterr_Clin', 'biterr_Ceil')}
        for b in range(NB):
            d = frames(split, SNR, v, b, link); dp = frames(split, SNR, v, b, linkp)
            assert torch.equal(d['H'], dp['H'])
            Df = data_only(d); rec['users'] += d['idx'].tolist()
            rec['pilot'] += wp(conv(d['H'], pilot_frame(link, 64, DEV))).tolist()
            rec['before'] += wp(conv(d['H'], Df)).tolist()
            rec['noise'] += (wp.n_obs * 10.0 ** (-d['snr_db'] / 10.0) / link.layout.Ep).tolist()
            hs = chain(d, 3)
            for k in (1, 2):
                D = decide(link, d['Y'], hs[k - 1], d['guard'], d['snr_db'])
                rec[f'after{k}'] += wp(conv(d['H'], Df) - conv(hs[k - 1], as_frame(D, d['X']))).tolist()
                rec[f'ser{k}'] += ((D - d['X'][:, 0]).abs() > 1e-3)[:, ~d['guard']].float().mean(1).tolist()
            est = dict(S1lin=hs[0], S2lin=hs[1], S3lin=hs[2], Clin=aw(lw.ls(d['Y']), d['snr_db']), Ceil=ceil(link2.ls(dp['Y'])))
            for n, H in est.items():
                rec[f'err_{n}'] += nmse_db(H, d['H'])[1].tolist()
                rec[f'biterr_{n}'] += frame_errors(link, d, H).tolist()
        rec['nbits'] = int((~d['guard']).sum()) * 2
        key = f'{split}_snr{SNR:g}_v{v:g}'; res[key] = rec
        db = lambda x, y: round(10 * math.log10(sum(x) / sum(y)), 2)
        print(key, {n: round(10 * math.log10(sum(rec[f'err_{n}']) / len(rec[f'err_{n}'])), 2) for n in est},
              {k: db(rec[k], rec['pilot']) for k in ('before', 'after1', 'after2', 'noise')}, flush=True)
        json.dump(res, open(OUT + '.tmp', 'w')); os.replace(OUT + '.tmp', OUT)
print('LINEAR DONE', flush=True)
