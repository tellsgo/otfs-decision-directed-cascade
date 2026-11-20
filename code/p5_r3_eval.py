"""P5 round 3: every receiver of the ablation on the same frames (the cascade evaluation frames), with per-frame NMSE and
bit errors for paired user-cluster bootstrap intervals, and the data interference in the wide window before and after
cancellation.  One receiver family per run (GPU memory):
  std : stage 1 (A), cascade stages 2 and 3 with cancellation (proposed), 6.73% guard, |kappa| <= 14 after stage 1
  w14 : wide single stage (C) and the stacked refinements without cancellation (p5_stack.py)
  k11 : stage 1 and cascade stage 3 on the 10.44% guard, |kappa| <= 22 after stage 1
  k3, k4 : the same on the guards designed for 200 and 300 km/h at 3.5 GHz (Sec. V-C, guard-design sweep), |kappa| <= 2K
  python p5_r3_eval.py FAMILY OUT.json"""
import json, math, sys, zlib, torch
import otfs5.cascade as oc
oc.SNR_GRID = (10.0, 20.0)                                        # StageAnchors: only the evaluated SNR points
from otfs5.anchor import AnchorBank
from otfs5.cascade import StageAnchors
from otfs5.diffusion import regress
from otfs5.evaluate import load_net
from otfs5.layouts import get_layout
from otfs5.sim import TRAIN_CITIES, UNSEEN_CITIES, Link, PathBank, Scenario, nmse_db
from otfs5.twostage import conv, decide, pilot_frame, stage2_input, wide_link
import os; dev = os.environ.get('OTFS_DEV', 'cuda'); torch.set_num_threads(int(os.environ.get('OTFS_THREADS', '16'))); P = '__OTFS_ROOT__/paths'; R = '__OTFS_ROOT__/runs_v22'
FAM, OUT = sys.argv[1], sys.argv[2]
SNRS = (10.0, 20.0); SPEEDS = (120.0, 250.0, 500.0, 650.0, 800.0); NB = 8

def frame_errors(link, d, Hh):
    """Bit errors per frame of the single stream (antenna 1), pilots cancelled with the estimate, per-bin SIMO LMMSE."""
    N, M = link.num.N, link.num.M; Pf = pilot_frame(link, d['Y'].shape[0], dev)
    Hf = torch.fft.fft2(Hh); Z = torch.fft.fft2(d['Y']) - torch.einsum('brtkl,btkl->brkl', Hf, torch.fft.fft2(Pf))
    K = float((~d['guard']).sum()); q = (10.0 ** (-d['snr_db'] / 10.0) * N * M)[:, None, None, None]; h = Hf[:, :, 0]
    xh = torch.fft.ifft2((h.conj() * Z / q).sum(1) / ((h.abs().pow(2) / q).sum(1) + 1.0 / K))
    bh = torch.stack([(xh.real < 0), (xh.imag < 0)], -1).long()
    return ((bh != d['bits'][:, 0]) & (~d['guard'])[None, :, :, None]).flatten(1).sum(1).cpu()

class Chain:
    def __init__(self, fam):
        if fam in ('std', 'k11') or (fam.startswith('k') and fam[1:].isdigit()):
            lay, k2 = ('std', 14) if fam == 'std' else (fam, 2 * int(fam[1:]))
            self.link = Link(layout=get_layout(lay), data_tx=(0,)); self.link2 = wide_link(self.link, k2)
            self.a1 = AnchorBank(self.link, lay, speed_range=(30.0, 800.0), snrs=SNRS, device=dev)
            self.nets = [load_net(f'{R}/reg_{lay}_ss_v800/best.pt', dev=dev)] + [load_net(f'{R}/cas{k}_{lay}_ss_v800/best.pt', dev=dev) for k in (2, 3)]
            self.ancs = [None] + [StageAnchors(f'{R}/cas{k}_{lay}_ss_v800', None, self.link2, device=dev) for k in (2, 3)]
            self.names = ['S1', 'S2', 'S3']
        else:
            from p5_stack import Stack
            st = Stack([f'{R}/stack2_w14_ss_v800', f'{R}/stack3_w14_ss_v800']); self.st = st; self.link = st.link
            self.names = ['C', 'C_stack2', 'C_stack3']
        self.fam = fam

    @torch.no_grad()
    def run(self, d):
        if self.fam == 'w14':
            return self.st.chain(d), None
        n, sc, _ = self.nets[0]; H = regress(n, self.a1(d['Hls'], d['snr_db']), d['snr_db'], sc); out = [H]; leak = None
        for k in (1, 2):
            D = decide(self.link, d['Y'], H, d['guard'], d['snr_db'])
            if self.fam == 'std':                      # data interference in the wide windows, before / after cancellation
                Dt = (d['X'][:, 0] * (~d['guard'])[None]).to(torch.complex64)
                Dfull = torch.zeros_like(d['X']); Dfull[:, 0] = Dt; Dhat = torch.zeros_like(d['X']); Dhat[:, 0] = D
                Yd = conv(d['H'], Dfull); Yc = Yd - conv(H, Dhat); Yp = conv(d['H'], pilot_frame(self.link, Dt.shape[0], dev))
                e = lambda Y: self.link2.ls(Y).abs().pow(2).flatten(1).sum(1)
                lk = torch.stack([e(Yd), e(Yc), e(Yp)], 1).cpu(); leak = lk if k == 1 else torch.cat([leak, lk[:, 1:2]], 1)   # [before, after S1, pilot, after S2]
            Hin = stage2_input(self.link, self.link2, d['Y'], H, D)
            n, sc, _ = self.nets[k]; H = regress(n, self.ancs[k](Hin, d['snr_db']), d['snr_db'], sc); out.append(H)
        return out, leak

ch = Chain(FAM); res = {}
with torch.no_grad():
    for split in ('test', 'unseen'):
        scen = Scenario(PathBank(P, TRAIN_CITIES if split == 'test' else UNSEEN_CITIES, 'test' if split == 'test' else 'all', device=dev), ch.link, (30.0, 800.0))
        for snr in SNRS:
            for v in SPEEDS:
                acc = {n: ([], []) for n in ch.names}; users = []; leaks = []
                for b in range(NB):
                    g = torch.Generator(device=dev); g.manual_seed(zlib.crc32(repr((split, snr, v, b)).encode()) % (2**31))
                    d = scen.draw(64, g, speed=v, snr=snr); hs, leak = ch.run(d); users.append(d['idx'].cpu())
                    if leak is not None: leaks.append(leak)
                    for n, h in zip(ch.names, hs):
                        acc[n][0].append(nmse_db(h, d['H'])[1].cpu()); acc[n][1].append(frame_errors(ch.link, d, h))
                key = f'{split}_snr{snr:g}_v{v:g}'; nb = int((~d['guard']).sum()) * 2
                o = res[key] = {'users': torch.cat(users).tolist(), 'nbits': nb}
                for n, (e, b_) in acc.items():
                    o[n] = dict(err_frames=torch.cat(e).tolist(), biterr_frames=torch.cat(b_).tolist())
                if leaks:
                    L = torch.cat(leaks).double(); o['leak_db'] = dict(before=10 * math.log10(L[:, 0].sum() / L[:, 2].sum()), after_s1=10 * math.log10(L[:, 1].sum() / L[:, 2].sum()), after_s2=10 * math.log10(L[:, 3].sum() / L[:, 2].sum()))
                print(FAM, key, {n: round(10 * math.log10(torch.tensor(o[n]['err_frames']).mean().item()), 2) for n in ch.names},
                      {n: f"{sum(o[n]['biterr_frames']) / (len(o[n]['biterr_frames']) * nb):.2e}" for n in ch.names}, o.get('leak_db'), flush=True)
    json.dump(res, open(OUT, 'w'))
