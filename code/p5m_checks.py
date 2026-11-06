"""Three CPU checks on the frames of Table II (seen cities, 20 dB): hide (Sec. V-D), litw (Sec. V-F), lin2 (Sec. V-G).

hide   For the decisions of stages 1 and 2 of the learned cascade: are the decision errors concentrated on the
       time-frequency bins where the estimated channel is weak?  With e = d - d_hat and the 2D DFTs E_f, Hhat_rf,
       the whole-frame energy of h_hat (*) e is (1/MN) sum_r sum_f |Hhat_rf|^2 |E_f|^2 (Parseval).  The ratio
           rho = sum_r sum_f |Hhat_rf|^2 |E_f|^2 / ( sum_r mean_f |Hhat_rf|^2 * sum_f |E_f|^2 )
       is 1 when the error spectrum is unrelated to the channel gain and < 1 when the errors hide in its fades.
       Also: the same ratio for the wide-window energy (measured dec / 4 p L_W(h_hat) per frame, pooled), and the
       Spearman correlation over f between |E_f|^2 and sum_r |Hhat_rf|^2.
lin2   Source of the linear R^2 = 0.20 of the stage-2 anchor residual at 800 km/h: the same ridge probe as
       residual_test/residual_test.py (full_linear) fitted on 1024 training frames at 800 km/h only, against 1024 training
       frames with speeds uniform in 30 to 800 km/h (the statistics of the anchor), scored on the 512 frames of
       Table II at 800 km/h.
litw   The data leakage in the wide window of the literature receiver Lit-W (threshold 3 sigma, p5m_lit.py), after
       cancelling with its stages 1 and 2: total, channel and decision terms, lambda, window noise and Delta.

  P5M_SNRS=20 python p5m_checks.py OUT.json [hide,lin2,litw]
"""
import json
import math
import os
import sys

import torch

from p5m_common import (DEV, LMMSE_ROOT, RUNS, SNRS, AnchorBank, Link, PathBank, Scenario, StageAnchors, TRAIN_CITIES,
                        PATHS, WindowPower, as_frame, conv, data_only, decide, frames, get_layout, load_net, nmse_db,
                        pilot_frame, regress, stage2_input, wide_link, window_vectors)
from otfs5.baselines import threshold_estimator

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'residual_test'))
from residual_test import full_linear  # noqa: E402

OUT = sys.argv[1]; PARTS = (sys.argv[2] if len(sys.argv) > 2 else 'hide,lin2,litw').split(',')
SNR = SNRS[0]; NB = 8
link = Link(layout=get_layout('std'), data_tx=(0,)); link2 = wide_link(link, 14); wp = WindowPower(link2)
N, M = link.num.N, link.num.M
res = json.load(open(OUT)) if os.path.exists(OUT) else {}


def save():
    json.dump(res, open(OUT + '.tmp', 'w'), indent=1); os.replace(OUT + '.tmp', OUT)


def spearman(a, b):
    ra = a.argsort().argsort().double(); rb = b.argsort().argsort().double()
    ra, rb = ra - ra.mean(), rb - rb.mean()
    return float((ra * rb).sum() / (ra.norm() * rb.norm()))


need_learned = 'hide' in PARTS or 'lin2' in PARTS
if need_learned:
    a1 = AnchorBank(link, 'std', speed_range=(30.0, 800.0), snrs=SNRS, device=DEV, root=LMMSE_ROOT)
    nets = [load_net(f'{RUNS}/reg_std_ss_v800/best.pt', dev=DEV), load_net(f'{RUNS}/cas2_std_ss_v800/best.pt', dev=DEV)]
    anc2 = StageAnchors(f'{RUNS}/cas2_std_ss_v800', None, link2, device=DEV)

    def two_stages(d):
        n, sc, _ = nets[0]; H1 = regress(n, a1(d['Hls'], d['snr_db']), d['snr_db'], sc)
        D1 = decide(link, d['Y'], H1, d['guard'], d['snr_db'])
        Hin = stage2_input(link, link2, d['Y'], H1, D1); A2 = anc2(Hin, d['snr_db'])
        n, sc, _ = nets[1]; H2 = regress(n, A2, d['snr_db'], sc)
        return H1, D1, Hin, A2, H2

with torch.no_grad():
    if 'hide' in PARTS:
        for v in (650.0, 800.0):
            acc = {s: dict(num=0.0, den=0.0, win=0.0, winu=0.0, sp=[], nerr=0) for s in (1, 2)}
            for b in range(NB):
                d = frames('test', SNR, v, b, link); Df = data_only(d)
                H1, D1, Hin, A2, H2 = two_stages(d)
                D2 = decide(link, d['Y'], H2, d['guard'], d['snr_db'])
                for s, (H, D) in ((1, (H1, D1)), (2, (H2, D2))):
                    E = Df[:, 0] - D                                           # [B,N,M]
                    Ef = torch.fft.fft2(E).abs().pow(2)                        # [B,N,M]
                    G = torch.fft.fft2(H[:, :, 0]).abs().pow(2)                # [B,r,N,M]
                    acc[s]['num'] += float((G * Ef[:, None]).sum())
                    acc[s]['den'] += float((G.mean((-1, -2)) * Ef.sum((-1, -2))[:, None]).sum())
                    dec = wp(conv(H, as_frame(E, d['X'])))
                    p = ((E.real.abs() > 1e-3).float().sum((-1, -2)) + (E.imag.abs() > 1e-3).float().sum((-1, -2))) / (2 * float((~d['guard']).sum()))
                    acc[s]['win'] += float(dec.sum()); acc[s]['winu'] += float((4 * p * wp.leakage_functional(H, d['guard'])).sum())
                    gs = G.sum(1)
                    for i in range(E.shape[0]):
                        if Ef[i].sum() > 0:
                            acc[s]['sp'].append(spearman(Ef[i].flatten(), gs[i].flatten())); acc[s]['nerr'] += 1
                print('hide', v, b, flush=True)
            res[f'hide_snr{SNR:g}_v{v:g}'] = {f'S{s}': dict(rho_frame_db=10 * math.log10(a['num'] / a['den']),
                                                             window_measured_over_uniform_db=10 * math.log10(a['win'] / a['winu']),
                                                             spearman_mean=sum(a['sp']) / max(1, len(a['sp'])), frames_with_errors=a['nerr'])
                                               for s, a in acc.items()}
            print(res[f'hide_snr{SNR:g}_v{v:g}'], flush=True); save()

    if 'lin2' in PARTS:
        v = 800.0
        trs = {'fixed800': Scenario(PathBank(PATHS, TRAIN_CITIES, 'train', device=DEV), link, (30.0, 800.0)),
               'mixed30_800': Scenario(PathBank(PATHS, TRAIN_CITIES, 'train', device=DEV), link, (30.0, 800.0))}

        def collect(ds):
            xs, rs = [], []
            for d in ds:
                _, _, Hin, A2, _ = two_stages(d)
                xs.append(window_vectors(link2, Hin).flatten(1)); rs.append((d['H'] - A2).flatten(1))
            return torch.cat(xs), torch.cat(rs)
        x_te, r_te = collect(frames('test', SNR, v, b, link) for b in range(NB))
        tot = r_te.abs().pow(2).sum(1).double()
        o = {}
        for name, sc in trs.items():
            g = torch.Generator(device=DEV); g.manual_seed(20261104)
            spd = v if name == 'fixed800' else None
            x_tr, r_tr = collect(sc.draw(64, g, speed=spd, snr=SNR) for _ in range(16))
            err, lam = full_linear(r_tr, x_tr, r_te, x_te, lams=(1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 1e2, 1e3, 1e4, 1e6))
            o[name] = dict(r2=1 - float(err.sum() / tot.sum()), ridge=lam)
            print('lin2', name, o[name], flush=True)
        res[f'lin2_snr{SNR:g}_v{v:g}'] = o; save()

    if 'litw' in PARTS:
        for v in (120.0, 650.0, 800.0):
            acc = {k: 0.0 for k in ('pilot', 'before', 'noise', 'L_h')}
            for s in (1, 2):
                for k in ('chan', 'dec', 'after', 'L_dh'):
                    acc[f'{k}{s}'] = 0.0
            for b in range(NB):
                d = frames('test', SNR, v, b, link); Df = data_only(d)
                acc['pilot'] += float(wp(conv(d['H'], pilot_frame(link, 64, DEV))).sum())
                acc['before'] += float(wp(conv(d['H'], Df)).sum())
                acc['noise'] += float((wp.n_obs * 10.0 ** (-d['snr_db'] / 10.0) / link.layout.Ep).sum())
                acc['L_h'] += float(wp.leakage_functional(d['H'], d['guard']).sum())
                H = threshold_estimator(link, link.ls(d['Y']), d['snr_db'], c=3.0)
                for s in (1, 2):
                    D = decide(link, d['Y'], H, d['guard'], d['snr_db']); Dh = as_frame(D, d['X'])
                    chan = conv(d['H'] - H, Df); dec = conv(H, Df - Dh)
                    acc[f'chan{s}'] += float(wp(chan).sum()); acc[f'dec{s}'] += float(wp(dec).sum())
                    acc[f'after{s}'] += float(wp(chan + dec).sum())
                    acc[f'L_dh{s}'] += float(wp.leakage_functional(d['H'] - H, d['guard']).sum())
                    Hls = stage2_input(link, link2, d['Y'], H, D); H = threshold_estimator(link2, Hls, d['snr_db'], c=3.0)
                print('litw', v, b, flush=True)
            P = acc['pilot']; db = lambda x: 10 * math.log10(x / P)
            o = dict(noise=db(acc['noise']), before=db(acc['before']))
            for s in (1, 2):
                o[f's{s}'] = dict(chan=db(acc[f'chan{s}']), dec=db(acc[f'dec{s}']), after=db(acc[f'after{s}']),
                                  lam_db=10 * math.log10(acc[f'L_dh{s}'] / acc['L_h']),
                                  delta=10 * math.log10((acc['noise'] + acc['before']) / (acc['noise'] + acc[f'after{s}'])))
            res[f'litw_snr{SNR:g}_v{v:g}'] = o; print('litw', v, o, flush=True); save()
print('CHECKS DONE', flush=True)
