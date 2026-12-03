"""Data of the system figure (fig_system.py): one received frame of the evaluation set split into its parts.

Frame: seen cities, 20 dB, 800 km/h, batch 0 of code/p5_r3_eval.py (the frames of Table II).  Of its 64 frames the one
whose wide-window leakage after the stage-2 cancellation is closest to the median of the batch is kept, so the figure
shows a typical frame and not a selected one.  Saved, as energies summed over the four receive antennas, on the full
64 x 128 DD grid (Doppler bin first):

  pil     pilot responses sum_t h_rt (*) p_t of the four antennas
  leak0   data before cancellation, h_r1 (*) d
  leak1   data left after cancelling with the stage-1 estimate, h_r1 (*) d - hhat1_r1 (*) dhat1   (input of stage 2)
  leak2   data left after cancelling with the stage-2 estimate                                    (input of stage 3)
  noise   mean noise energy per bin, summed over the receive antennas

Run from a checkout of the code repository with the trained networks and anchors (run_all.sh weights, eval):
  OTFS_REPO=/path/to/otfs-decision-directed-cascade OTFS_DEV=cpu python fig_system_data.py system_frame.npz
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.environ['OTFS_REPO'], 'code'))
os.environ.setdefault('P5M_SNRS', '20')
import torch  # noqa: E402

from p5m_common import (DEV, LMMSE_ROOT, RUNS, AnchorBank, Link, StageAnchors, WindowPower, as_frame, conv,  # noqa: E402
                        data_only, decide, frames, get_layout, load_net, pilot_frame, regress, stage2_input, wide_link)

OUT = sys.argv[1]
link = Link(layout=get_layout('std'), data_tx=(0,)); link2 = wide_link(link, 14); wp = WindowPower(link2)
a1 = AnchorBank(link, 'std', speed_range=(30.0, 800.0), snrs=(20.0,), device=DEV, root=LMMSE_ROOT)
nets = [load_net(f'{RUNS}/reg_std_ss_v800/best.pt', dev=DEV), load_net(f'{RUNS}/cas2_std_ss_v800/best.pt', dev=DEV)]
anc2 = StageAnchors(f'{RUNS}/cas2_std_ss_v800', None, link2, device=DEV)

with torch.no_grad():
    d = frames('test', 20.0, 800.0, 0, link); s = d['snr_db']
    Df = data_only(d); P = pilot_frame(link, Df.shape[0], DEV)
    pil = conv(d['H'], P); leak0 = conv(d['H'], Df)
    noise = d['Y'] - pil - leak0
    n, sc, _ = nets[0]; H1 = regress(n, a1(d['Hls'], s), s, sc)
    D1 = decide(link, d['Y'], H1, d['guard'], s); leak1 = leak0 - conv(H1, as_frame(D1, d['X']))
    n, sc, _ = nets[1]; H2 = regress(n, anc2(stage2_input(link, link2, d['Y'], H1, D1), s), s, sc)
    D2 = decide(link, d['Y'], H2, d['guard'], s); leak2 = leak0 - conv(H2, as_frame(D2, d['X']))
    w2 = wp(leak2) / wp(pil)                                          # wide-window leakage after stage 2, per frame
    i = int((w2 - w2.median()).abs().argmin())
    e = lambda x: x[i].abs().pow(2).sum(0).cpu().numpy().astype(np.float32)
    np.savez_compressed(OUT, pil=e(pil), leak0=e(leak0), leak1=e(leak1), leak2=e(leak2),
                        noise=np.float32(noise[i].abs().pow(2).sum(0).mean().item()), frame=i, user=int(d['idx'][i]),
                        heading_speed=np.float32(800.0), snr_db=np.float32(20.0),
                        w_db=np.float32([10 * np.log10(float(wp(x)[i] / wp(pil)[i])) for x in (leak0, leak1, leak2)]))
    print('frame', i, 'user', int(d['idx'][i]), 'window leakage dB (before, after s1, after s2)',
          [round(10 * float(np.log10(float(wp(x)[i] / wp(pil)[i]))), 2) for x in (leak0, leak1, leak2)],
          'batch medians', [round(10 * float(torch.log10((wp(x) / wp(pil)).median())), 2) for x in (leak0, leak1, leak2)])
