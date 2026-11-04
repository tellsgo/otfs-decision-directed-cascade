"""What is left in the wide window after cancellation, term by term (CPU).

On the frames of Table II (seen cities, batches 0..NB-1 of code/p5_r3_eval.py) the learned cascade (stages 1 to 3,
6.73% guard) is run on the CPU.  For s = 1, 2 the frame after cancelling the decisions made with stage s is

    y - h_hat_s (*) d_hat_s = pilots + (h - h_hat_s) (*) d + h_hat_s (*) (d - d_hat_s) + w        (exact)

and the wide-window energy of each term is recorded per frame:
  before   : h (*) d                        (no cancellation)
  chan     : (h - h_hat_s) (*) d            (channel-error term)
  dec      : h_hat_s (*) (d - d_hat_s)      (decision-error term)
  after    : sum of the two (the residual the next stage sees, = leak_db of p5_r3_eval.py)
  pilot    : pilot response h (*) p
together with the closed-form expectations L_W(h), L_W(h - h_hat_s), L_W(h_hat_s) of WindowPower.leakage_functional,
the symbol and bit error rates of the decisions, the NMSE of every stage and of the linear wide-window anchor
(the LMMSE part of receiver C) and, optionally, the anchors of every stage.  One SNR per run (memory).

  P5M_SNRS=20 python p5m_leak.py OUT.json [NB] [DUMP_DIR]
"""
import json
import math
import os
import sys

import torch

from p5m_common import (DEV, conv, pilot_frame, LMMSE_ROOT, RUNS, SNRS, SPEEDS, AnchorBank, Link, StageAnchors, WindowPower, as_frame,
                        data_only, decide, frame_errors, frames, get_layout, load_net, nmse_db, regress, stage2_input,
                        wide_link)

OUT = sys.argv[1]; NB = int(sys.argv[2]) if len(sys.argv) > 2 else 8; DUMP = sys.argv[3] if len(sys.argv) > 3 else None
SPLIT = os.environ.get('P5M_SPLIT', 'test')
SPEEDS = tuple(float(x) for x in os.environ.get('P5M_SPEEDS', ','.join(f'{v:g}' for v in SPEEDS)).split(','))
DUMP_SPEEDS = (250.0, 650.0, 800.0)

link = Link(layout=get_layout('std'), data_tx=(0,)); link2 = wide_link(link, 14)
lw = Link(layout=get_layout('w14'), data_tx=(0,))
a1 = AnchorBank(link, 'std', speed_range=(30.0, 800.0), snrs=SNRS, device=DEV, root=LMMSE_ROOT)
aw = AnchorBank(lw, 'w14', speed_range=(30.0, 800.0), snrs=SNRS, device=DEV, root=LMMSE_ROOT)
nets = [load_net(f'{RUNS}/reg_std_ss_v800/best.pt', dev=DEV)] + [load_net(f'{RUNS}/cas{k}_std_ss_v800/best.pt', dev=DEV) for k in (2, 3)]
ancs = [None] + [StageAnchors(f'{RUNS}/cas{k}_std_ss_v800', None, link2, device=DEV) for k in (2, 3)]
wp = WindowPower(link2)


def ser(D, d):
    """Symbol error rate of the hard decisions on the data bins."""
    m = ~d['guard']
    return ((D - d['X'][:, 0]).abs() > 1e-3)[:, m].float().mean(1)


res = {}
with torch.no_grad():
    for snr in SNRS:
        for v in SPEEDS:
            rec = {k: [] for k in ('users', 'pilot', 'before', 'L_h', 'noise')}
            for s in (1, 2):
                for k in ('chan', 'dec', 'after', 'L_dh', 'L_hh', 'ser', 'ber_bits'):
                    rec[f'{k}{s}'] = []
            for s in (1, 2, 3):
                rec[f'err_S{s}'] = []; rec[f'biterr_S{s}'] = []; rec[f'errA_S{s}'] = []
            rec['err_Clin'] = []
            dump = {f'A{s}': [] for s in (1, 2, 3)}; dump['H'] = []
            for b in range(NB):
                d = frames(SPLIT, snr, v, b, link)
                Df = data_only(d)
                rec['users'] += d['idx'].tolist()
                rec['pilot'] += wp(conv(d['H'], pilot_frame(link, 64, DEV))).tolist()
                rec['before'] += wp(conv(d['H'], Df)).tolist()
                rec['L_h'] += wp.leakage_functional(d['H'], d['guard']).tolist()
                rec['noise'] += (wp.n_obs * 10.0 ** (-d['snr_db'] / 10.0) / link.layout.Ep).tolist()
                # linear wide-window anchor without cancellation
                Aw = aw(lw.ls(d['Y']), d['snr_db']); rec['err_Clin'] += nmse_db(Aw, d['H'])[1].tolist()
                n, sc, _ = nets[0]; A = a1(d['Hls'], d['snr_db']); H = regress(n, A, d['snr_db'], sc)
                As, Hs = [A], [H]
                for k in (1, 2):
                    D = decide(link, d['Y'], H, d['guard'], d['snr_db']); Dh = as_frame(D, d['X'])
                    chan = conv(d['H'] - H, Df); dec = conv(H, Df - Dh)
                    rec[f'chan{k}'] += wp(chan).tolist(); rec[f'dec{k}'] += wp(dec).tolist(); rec[f'after{k}'] += wp(chan + dec).tolist()
                    rec[f'L_dh{k}'] += wp.leakage_functional(d['H'] - H, d['guard']).tolist()
                    rec[f'L_hh{k}'] += wp.leakage_functional(H, d['guard']).tolist()
                    rec[f'ser{k}'] += ser(D, d).tolist()
                    rec[f'ber_bits{k}'] += frame_errors(link, d, H).tolist()
                    Hin = stage2_input(link, link2, d['Y'], H, D)
                    n, sc, _ = nets[k]; A = ancs[k](Hin, d['snr_db']); H = regress(n, A, d['snr_db'], sc)
                    As.append(A); Hs.append(H)
                for s in (1, 2, 3):
                    rec[f'err_S{s}'] += nmse_db(Hs[s - 1], d['H'])[1].tolist()
                    rec[f'errA_S{s}'] += nmse_db(As[s - 1], d['H'])[1].tolist()
                    rec[f'biterr_S{s}'] += frame_errors(link, d, Hs[s - 1]).tolist()
                if DUMP and v in DUMP_SPEEDS and b < 2:
                    dump['H'].append(d['H'].to(torch.complex64))
                    for s in (1, 2, 3):
                        dump[f'A{s}'].append(As[s - 1].to(torch.complex64))
                print(f'{SPLIT} snr {snr:g} v {v:g} batch {b} done', flush=True)
            key = f'{SPLIT}_snr{snr:g}_v{v:g}'
            rec['nbits'] = int((~d['guard']).sum()) * 2
            res[key] = rec
            db = lambda x: 10 * math.log10(sum(x) / sum(rec['pilot']))
            summ = {k: round(db(rec[k]), 2) for k in ('before', 'chan1', 'dec1', 'after1', 'chan2', 'dec2', 'after2', 'noise')}
            summ.update({f'S{s}': round(10 * math.log10(sum(rec[f'err_S{s}']) / len(rec[f'err_S{s}'])), 2) for s in (1, 2, 3)})
            print(key, summ, flush=True)
            if DUMP and dump['H']:
                os.makedirs(DUMP, exist_ok=True)
                torch.save({k: torch.cat(x) for k, x in dump.items()} | {'snr': snr, 'speed': v},
                           f'{DUMP}/anchors_{key}.pt')
            json.dump(res, open(OUT + '.tmp', 'w')); os.replace(OUT + '.tmp', OUT)
print('LEAK DONE', flush=True)
