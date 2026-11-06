"""Table II (rows Re-read, stage 2 and stage 3) and Sec. V-C: the learned stage-matched control without cancellation
that re-reads the raw wide window at every stage.

Stage 1 is receiver C (the wide-window LMMSE anchor A_W of the raw frame refined by reg_w14_ss_v800).  Stage k >= 2
re-reads the raw frame: it sees the same anchor A_W again together with the previous estimate,

    H_k = H_{k-1} + f_k(A_W, H_{k-1}),

where f_k has the U-Net of every other stage with an input layer for both grids (16 more input channels, 9216 more
real parameters out of 8.26 M).  Training follows the cascade and the stacked controls (25000 steps of 64 frames,
AdamW 2e-4, cosine schedule with 1000 warm-up steps, EMA 0.999, speeds 30-800 km/h, one SNR of the grid per batch).
Compared with C+1 (H_k = H_{k-1} + f_k(H_{k-1})) the only difference is the re-read raw window, and compared with the
proposed cascade the only difference is the missing cancellation.

  python p5m_reread.py train --out RUN [--prev RUN2] [--steps 25000] [--micro 32]
  python p5m_reread.py eval  --out RES.json --prev RUN2,RUN3
OTFS_DEV=cpu runs on the CPU (slow, the paper used a GPU for both).  The frames of the evaluation are drawn on the CPU
with the generator seeds of p5_r3_eval.py, so they are the frames of Table II on any device.
"""
import argparse
import copy
import json
import math
import os
import sys
import time
import zlib

ROOT = '__OTFS_ROOT__'
sys.path.insert(0, f'{ROOT}/code')
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from otfs5.anchor import SNR_GRID, half_cmatmul  # noqa: E402
from otfs5.baselines import window_vectors  # noqa: E402
from otfs5.diffusion import build_unet, regress, snr_code, to_complex, to_real  # noqa: E402
from otfs5.evaluate import load_net  # noqa: E402
from otfs5.layouts import get_layout  # noqa: E402
from otfs5.sim import TRAIN_CITIES, UNSEEN_CITIES, Link, PathBank, Scenario, nmse_db  # noqa: E402
from otfs5.twostage import pilot_frame  # noqa: E402

DEV = os.environ.get('OTFS_DEV', 'cuda')
PATHS, RUNS, LMMSE = f'{ROOT}/paths', f'{ROOT}/runs_v21', f'{ROOT}/lmmse_v21'


class LazyAnchor:
    """The w14 LMMSE anchor (raw wide window) in host memory as fp16, one SNR point on the GPU at a time."""

    def __init__(self, link, snrs=SNR_GRID):
        self.link, self.W, self.cur = link, {}, (None, None)
        for s in snrs:
            W = torch.load(f'{LMMSE}/w14_v30-800_n16384_ue1_bs1.047_ss_snr{s:+.1f}.pt', map_location='cpu')
            self.W[s] = tuple(x.to(torch.float16) for x in (W.real, W.imag)); del W
            if DEV != 'cpu':
                self.W[s] = tuple(x.pin_memory() for x in self.W[s])

    def __call__(self, Hls, snr_db):
        s = float(snr_db[0]); assert bool((snr_db == s).all()), 'one SNR per batch'
        if self.cur[0] != s:
            self.cur = (s, tuple(w.to(DEV, non_blocking=True) for w in self.W[s]))
        return half_cmatmul(window_vectors(self.link, Hls).flatten(1), *self.cur[1]).view(Hls.shape)


def two_input_unet():
    """The stage U-Net with an input layer for two stacked grids (A_W and H_{k-1})."""
    net = build_unet(32, (1, 2, 4), (), num_res_blocks=2)
    mc = net.input_conv_real.out_channels
    net.input_conv_real = nn.Conv2d(32, mc, 3, padding=1)
    net.input_conv_imag = nn.Conv2d(32, mc, 3, padding=1)
    return net


def forward2(net, A, Hp, snr_db, scale):
    """Complex U-Net path of OTFSDiffusionModel.forward with the two grids stacked on the input channels."""
    B, nr, nt, N, M = A.shape
    xr = torch.cat([A.real, Hp.real], 1).reshape(B, 2 * nr * nt, N, M) / scale
    xi = torch.cat([A.imag, Hp.imag], 1).reshape(B, 2 * nr * nt, N, M) / scale
    t = torch.zeros(B, device=A.device, dtype=torch.long)
    with torch.autocast(DEV.split(':')[0], dtype=torch.bfloat16, enabled=DEV != 'cpu'):
        emb = net.time_embed(t)
        z = torch.zeros_like(snr_db)
        sn = snr_code(snr_db)
        speed_emb = torch.zeros_like(net.speed_embed(((z - net.speed_norm_min) / (net.speed_norm_max - net.speed_norm_min)).clamp(0, 1).unsqueeze(-1).float()))
        snr_emb = net.snr_embed(net.snr_sinusoidal((sn / 10.0 * 1000.0).clamp(0.0, 1000.0).float()))
        emb = emb + torch.cat([speed_emb, snr_emb], -1)
        hr, hi = net.input_conv_real(xr), net.input_conv_imag(xi)
        sr, si = [hr], [hi]
        for m in net.down_blocks:
            hr, hi = m(hr, hi, emb) if type(m).__name__ == 'ResBlock' else m(hr, hi)
            sr.append(hr); si.append(hi)
        hr, hi = net.middle_block1(hr, hi, emb)
        hr, hi = net.middle_block2(hr, hi, emb)
        for m in net.up_blocks:
            if type(m).__name__ == 'ResBlock':
                hr, hi = m(torch.cat([hr, sr.pop()], 1), torch.cat([hi, si.pop()], 1), emb)
            else:
                hr, hi = m(hr, hi)
        out_r = net.output_conv_real(hr).float().view(B, nr, nt, N, M)
        out_i = net.output_conv_imag(hi).float().view(B, nr, nt, N, M)
    return torch.complex(out_r, out_i) * scale


def load2(path):
    s = torch.load(path, map_location=DEV)
    net = two_input_unet().to(DEV); net.load_state_dict(s['ema']); net.eval()
    return net, s['scale']


class Chain:
    def __init__(self, prev):
        self.link = Link(layout=get_layout('w14'), data_tx=(0,))
        self.anchor = LazyAnchor(self.link)
        self.c = load_net(f'{RUNS}/reg_w14_ss_v800/best.pt', dev=DEV)
        self.nets = [load2(f'{p}/best.pt') for p in prev]

    @torch.no_grad()
    def run(self, d):
        A = self.anchor(d['Hls'], d['snr_db'])
        n, sc, _ = self.c; H = regress(n, A, d['snr_db'], sc); out = [H]
        for net, sc in self.nets:
            H = H + forward2(net, A, H, d['snr_db'], sc); out.append(H)
        return A, out


def train(a):
    torch.manual_seed(a.seed); torch.backends.cudnn.benchmark = True; os.makedirs(a.out, exist_ok=True)
    prev = [x for x in a.prev.split(',') if x]; ch = Chain(prev)
    tr = Scenario(PathBank(PATHS, TRAIN_CITIES, 'train', device=DEV), ch.link, (30.0, 800.0))
    va = Scenario(PathBank(PATHS, TRAIN_CITIES, 'val', device=DEV), ch.link, (30.0, 800.0))
    grid = torch.tensor(SNR_GRID, device=DEV); gen = torch.Generator(device=DEV); gen.manual_seed(a.seed)

    def draw(scen, B, g, snr=None):
        snr = grid[torch.randint(0, len(grid), (1,), generator=g, device=DEV)].expand(B) if snr is None else snr
        d = scen.draw(B, g, snr=snr); d['A'], hs = ch.run(d); d['Hp'] = hs[-1]; return d

    net = two_input_unet().to(DEV); ema = copy.deepcopy(net).eval()
    for q in ema.parameters():
        q.requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-6)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 1000) * 0.5 * (1 + math.cos(math.pi * min(s, a.steps) / a.steps)))
    ck = os.path.join(a.out, 'last.pt'); step, best, scale = 0, float('inf'), None
    if os.path.exists(ck):
        s = torch.load(ck, map_location=DEV); net.load_state_dict(s['net']); ema.load_state_dict(s['ema']); opt.load_state_dict(s['opt'])
        sched.load_state_dict(s['sched']); step, best, scale = s['step'], s['best'], s['scale']; gen.manual_seed(a.seed + step)
    if scale is None:
        with torch.no_grad():
            scale = math.sqrt(sum(to_real(d['H'] - d['Hp']).pow(2).mean().item() for d in (draw(tr, 64, gen) for _ in range(10))) / 10)
    cfg = dict(vars(a), mode='reg', anchor='reread', scale=scale, model_channels=32, channel_mult='1,2,4', attention='',
               num_res_blocks=2, inputs='A_W,H_prev', params=sum(q.numel() for q in net.parameters()))
    json.dump(cfg, open(os.path.join(a.out, 'config.json'), 'w'), indent=1)
    print(f"reread stage {len(prev) + 2}: params {cfg['params']} scale {scale:.3e}", flush=True)
    vgen = torch.Generator(device=DEV); net.train(); t0 = time.time(); run = None; nmic = a.bs // a.micro
    while step < a.steps:
        with torch.no_grad():
            d = draw(tr, a.bs, gen)
        opt.zero_grad(set_to_none=True); tot = 0.0
        for i in range(nmic):
            sl = slice(i * a.micro, (i + 1) * a.micro)
            pred = forward2(net, d['A'][sl], d['Hp'][sl], d['snr_db'][sl], scale)
            loss = F.mse_loss(to_real(pred) / scale, to_real(d['H'][sl] - d['Hp'][sl]) / scale) / nmic
            loss.backward(); tot += loss.item()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step(); step += 1
        with torch.no_grad():
            for pe, pn in zip(ema.parameters(), net.parameters()):
                pe.mul_(0.999).add_(pn.detach(), alpha=0.001)
            for be, bn in zip(ema.buffers(), net.buffers()):
                be.copy_(bn)
        run = tot if run is None else 0.98 * run + 0.02 * tot
        if step % a.log_every == 0:
            print(f'step {step} loss {run:.4f} {(time.time() - t0) / a.log_every * 1e3:.0f} ms/step '
                  f'mem {(torch.cuda.max_memory_allocated() if DEV != "cpu" else 0) / 2**30:.2f} GiB', flush=True); t0 = time.time()
        if step % a.val_every == 0 or step == a.steps:
            net.eval(); v, vp, vr, va_ = [], [], [], []
            with torch.no_grad():
                for snr in (10.0, 20.0):
                    vgen.manual_seed(12345); hs, hp, hr, ha, gs = [], [], [], [], []
                    for _ in range(4):
                        dv = draw(va, 64, vgen, snr=torch.full((64,), snr, device=DEV))
                        hs.append(dv['Hp'] + forward2(ema, dv['A'], dv['Hp'], dv['snr_db'], scale)); hp.append(dv['Hp']); gs.append(dv['H'])
                        hr.append(dv['Hp'] + forward2(net, dv['A'], dv['Hp'], dv['snr_db'], scale)); ha.append(dv['A'])
                    G = torch.cat(gs)
                    v.append(nmse_db(torch.cat(hs), G)[0]); vp.append(nmse_db(torch.cat(hp), G)[0])
                    vr.append(nmse_db(torch.cat(hr), G)[0]); va_.append(nmse_db(torch.cat(ha), G)[0])
            net.train(); print(f'VAL step {step} NMSE@10/20dB ema {v[0]:.2f} {v[1]:.2f} raw {vr[0]:.2f} {vr[1]:.2f} '
                               f'(input stage {vp[0]:.2f} {vp[1]:.2f}, anchor A_W {va_[0]:.2f} {va_[1]:.2f})', flush=True)
            score = sum(v) / 2
            torch.save(dict(net=net.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), step=step,
                            best=min(best, score), scale=scale), ck + '.tmp'); os.replace(ck + '.tmp', ck)
            if score < best:
                best = score; torch.save(dict(ema=ema.state_dict(), scale=scale, step=step, val=v, config=cfg), os.path.join(a.out, 'best.pt'))
    open(os.path.join(a.out, 'DONE'), 'w').write('done\n'); print('done', flush=True)


def frame_errors(link, d, Hh):
    """Bit errors per frame of the data stream, as in code/p5_r3_eval.py."""
    N, M = link.num.N, link.num.M; Pf = pilot_frame(link, d['Y'].shape[0], Hh.device)
    Hf = torch.fft.fft2(Hh); Z = torch.fft.fft2(d['Y']) - torch.einsum('brtkl,btkl->brkl', Hf, torch.fft.fft2(Pf))
    K = float((~d['guard']).sum()); q = (10.0 ** (-d['snr_db'] / 10.0) * N * M)[:, None, None, None]; h = Hf[:, :, 0]
    xh = torch.fft.ifft2((h.conj() * Z / q).sum(1) / ((h.abs().pow(2) / q).sum(1) + 1.0 / K))
    bh = torch.stack([(xh.real < 0), (xh.imag < 0)], -1).long()
    return ((bh != d['bits'][:, 0]) & (~d['guard'])[None, :, :, None]).flatten(1).sum(1).cpu()


@torch.no_grad()
def evaluate(a):
    """The frames of Table II: drawn on the CPU with the generator seeds of code/p5_r3_eval.py, scored on the GPU."""
    prev = [x for x in a.prev.split(',') if x]; ch = Chain(prev); names = ['C'] + [f'R{k + 2}' for k in range(len(prev))]
    res = json.load(open(a.out)) if os.path.exists(a.out) else {}
    for split in ('test', 'unseen'):
        scen = Scenario(PathBank(PATHS, TRAIN_CITIES if split == 'test' else UNSEEN_CITIES, 'test' if split == 'test' else 'all', device='cpu'),
                        ch.link, (30.0, 800.0))
        for snr in (10.0, 20.0):
            for v in (120.0, 250.0, 500.0, 650.0, 800.0):
                key = f'{split}_snr{snr:g}_v{v:g}'
                if key in res:
                    continue
                acc = {n: ([], []) for n in names}; users = []
                for b in range(8):
                    g = torch.Generator(device='cpu'); g.manual_seed(zlib.crc32(repr((split, snr, v, b)).encode()) % (2**31))
                    d = {k: (x.to(DEV) if torch.is_tensor(x) else x) for k, x in scen.draw(64, g, speed=v, snr=snr).items()}
                    _, hs = ch.run(d); users.append(d['idx'].cpu())
                    for n, h in zip(names, hs):
                        acc[n][0].append(nmse_db(h, d['H'])[1].cpu()); acc[n][1].append(frame_errors(ch.link, d, h))
                o = res[key] = {'users': torch.cat(users).tolist(), 'nbits': int((~d['guard']).sum()) * 2}
                for n, (e, bb) in acc.items():
                    o[n] = dict(err_frames=torch.cat(e).tolist(), biterr_frames=torch.cat(bb).tolist())
                print(key, {n: round(10 * math.log10(torch.tensor(o[n]['err_frames']).mean().item()), 2) for n in names}, flush=True)
                json.dump(res, open(a.out + '.tmp', 'w')); os.replace(a.out + '.tmp', a.out)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('cmd', choices=['train', 'eval']); p.add_argument('--out', required=True); p.add_argument('--prev', default='')
    p.add_argument('--steps', type=int, default=25000); p.add_argument('--bs', type=int, default=64); p.add_argument('--micro', type=int, default=64)
    p.add_argument('--lr', type=float, default=2e-4); p.add_argument('--seed', type=int, default=0)
    p.add_argument('--log_every', type=int, default=500); p.add_argument('--val_every', type=int, default=5000)
    a = p.parse_args(); train(a) if a.cmd == 'train' else evaluate(a)
