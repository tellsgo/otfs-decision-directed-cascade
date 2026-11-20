"""Shared pieces of the CPU leakage measurements (p5m_leak.py).

Reads the otfs5 library and the trained receivers read-only, from the folders that run_all.sh creates (runs_v22/,
lmmse_v22/, paths/).  Frames are drawn exactly as in code/p5_r3_eval.py (same generator seeds), so the receivers of
Table II are evaluated on the same frames.
"""
import math
import os
import sys
import zlib

ROOT = '__OTFS_ROOT__'
sys.path.insert(0, f'{ROOT}/code')
import torch  # noqa: E402

torch.set_num_threads(int(os.environ.get('OTFS_THREADS', '14')))
DEV = 'cpu'
PATHS, RUNS, LMMSE_ROOT = f'{ROOT}/paths', f'{ROOT}/runs_v22', f'{ROOT}/lmmse_v22'

import otfs5.anchor as oa  # noqa: E402
import otfs5.cascade as oc  # noqa: E402

SNRS = tuple(float(x) for x in os.environ.get('P5M_SNRS', '10,20').split(','))
oc.SNR_GRID = SNRS


def f32_cmatmul(y, Wr, Wi):
    """Same values as anchor.half_cmatmul (fp16-rounded inputs and weights, fp32 accumulation), computed with fp32
    GEMMs because CPU fp16 GEMMs are slow.  Weights are cast once and cached by id."""
    s = y.abs().amax().clamp_min(1e-30)
    yr, yi = (y.real / s).half().float(), (y.imag / s).half().float()
    key = (id(Wr), id(Wi))
    if key not in _W32:
        _W32[key] = (Wr.float(), Wi.float())
    Wr, Wi = _W32[key]
    re = yr @ Wr.T - yi @ Wi.T
    im = yr @ Wi.T + yi @ Wr.T
    return torch.complex(re, im) * s


_W32 = {}
oa.half_cmatmul = f32_cmatmul
oc.half_cmatmul = f32_cmatmul
from otfs5.anchor import AnchorBank, half_cmatmul  # noqa: E402
from otfs5.baselines import window_vectors  # noqa: E402
from otfs5.cascade import StageAnchors  # noqa: E402
from otfs5.diffusion import regress  # noqa: E402
from otfs5.evaluate import load_net  # noqa: E402
from otfs5.layouts import get_layout  # noqa: E402
from otfs5.sim import TRAIN_CITIES, UNSEEN_CITIES, Link, PathBank, Scenario, nmse_db  # noqa: E402
from otfs5.twostage import conv, decide, pilot_frame, stage2_input, wide_link  # noqa: E402

SPEEDS = (120.0, 250.0, 500.0, 650.0, 800.0)


def frames(split, snr, v, b, link):
    """Batch b (64 frames) of the evaluation set of code/p5_r3_eval.py."""
    cities = TRAIN_CITIES if split == 'test' else UNSEEN_CITIES
    scen = Scenario(PathBank(PATHS, cities, 'test' if split == 'test' else 'all', device=DEV), link, (30.0, 800.0))
    g = torch.Generator(device=DEV); g.manual_seed(zlib.crc32(repr((split, snr, v, b)).encode()) % (2**31))
    return scen.draw(64, g, speed=v, snr=snr)


def frame_errors(link, d, Hh):
    """Bit errors per frame of the data stream, as in code/p5_r3_eval.py (per-bin SIMO LMMSE, hard QPSK)."""
    N, M = link.num.N, link.num.M; Pf = pilot_frame(link, d['Y'].shape[0], DEV)
    Hf = torch.fft.fft2(Hh); Z = torch.fft.fft2(d['Y']) - torch.einsum('brtkl,btkl->brkl', Hf, torch.fft.fft2(Pf))
    K = float((~d['guard']).sum()); q = (10.0 ** (-d['snr_db'] / 10.0) * N * M)[:, None, None, None]; h = Hf[:, :, 0]
    xh = torch.fft.ifft2((h.conj() * Z / q).sum(1) / ((h.abs().pow(2) / q).sum(1) + 1.0 / K))
    bh = torch.stack([(xh.real < 0), (xh.imag < 0)], -1).long()
    return ((bh != d['bits'][:, 0]) & (~d['guard'])[None, :, :, None]).flatten(1).sum(1)


def data_only(d):
    """Transmitted data of antenna 1 on the data bins, zeros elsewhere, as a [B,nt,N,M] frame."""
    Dt = (d['X'][:, 0] * (~d['guard'])[None]).to(torch.complex64)
    Df = torch.zeros_like(d['X']); Df[:, 0] = Dt
    return Df


def as_frame(D, like):
    F = torch.zeros_like(like); F[:, 0] = D
    return F


class WindowPower:
    """Energy that a DD frame puts into the wide windows (pilot read-out units, i.e. divided by the pilot energy)."""

    def __init__(self, link2):
        self.link2 = link2
        N, M = link2.num.N, link2.num.M
        m = torch.zeros(N, M, dtype=torch.bool)
        for kr, lr, _, _ in link2.layout.window_index(N, M, DEV):
            m[kr[:, None], lr[None, :]] = True
        self.rxmask = m                      # receive-grid bins read by some wide window
        self.n_obs = int(m.sum()) * link2.nr  # observed values per frame (all receive antennas)

    def __call__(self, Y):
        return self.link2.ls(Y).abs().pow(2).flatten(1).sum(1)

    def leakage_functional(self, G, guard):
        """L_W(G) = sum_r sum_{q in W} sum_{j in data} |G_r1(q - j)|^2 / Ep: the expected window energy of G (*) d
        for i.i.d. unit-power data d on the data bins (exact expectation of the data-induced term)."""
        P = G[:, :, 0].abs().pow(2)                                   # [B,nr,N,M]
        Dm = (~guard).to(P.dtype)
        Lmap = torch.fft.ifft2(torch.fft.fft2(P) * torch.fft.fft2(Dm)[None, None]).real
        return (Lmap * self.rxmask[None, None]).flatten(1).sum(1) / self.link2.layout.Ep
