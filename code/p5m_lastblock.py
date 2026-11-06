"""Sec. V-C: activation and gradient statistics of the last residual block of every stage network (CPU, 2 threads).

The last up-sampling ResBlock of the U-Net returns silu(bn2(h) + res(x)), where res is the 1x1 convolution of its
input.  For every network on the frames of Table II (seen cities, the first 8 frames of batch 0, 10 and 20 dB,
650 and 800 km/h) the script reports

  res_mean   mean of the residual branch res(x) of the last ResBlock (real part)
  zero_frac  fraction of the outputs of that block with |x| < 1e-3 (SiLU underflow)
  g_inner    norm of the gradient of all parameters except the output convolution after one backward pass of the
             MSE regression loss against the stage target
  g_total    the same with the output convolution
  corr_energy, r2   energy of the correction relative to the stage target and the fraction of it removed

res_mean, zero_frac and the gradients are taken in train mode (batch statistics, dropout seed 2), the *_eval values
and corr_energy, r2 in eval mode (the network as it is evaluated).  Networks: C, the cascade stages S1 to S3, the
stacked controls C+1 and C+2 and the re-read stages R2 and R3 (the checkpoints selected by validation).
The paper quotes res_mean of R3, zero_frac of R2 and g_inner of R3 against the other networks.

  python p5m_lastblock.py OUT.json
"""
import copy
import json
import math
import os
import sys

os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['OTFS_DEV'] = 'cpu'
os.environ.setdefault('OTFS_THREADS', '2')
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import p5m_common as pc  # noqa: E402
from p5m_common import (AnchorBank, Link, StageAnchors, decide, frames, get_layout, load_net, regress,  # noqa: E402
                        stage2_input, wide_link, RUNS, LMMSE_ROOT)
from otfs5.diffusion import net_call, to_complex, to_real  # noqa: E402

torch.set_num_threads(2)
import p5m_reread as rr  # noqa: E402

OUT = sys.argv[1]; NF = 8

link = Link(layout=get_layout('std'), data_tx=(0,)); link2 = wide_link(link, 14)
lw = Link(layout=get_layout('w14'), data_tx=(0,))
SN = (10.0, 20.0)
a1 = AnchorBank(link, 'std', speed_range=(30.0, 800.0), snrs=SN, device='cpu', root=LMMSE_ROOT)
aw = AnchorBank(lw, 'w14', speed_range=(30.0, 800.0), snrs=SN, device='cpu', root=LMMSE_ROOT)
C = load_net(f'{RUNS}/reg_w14_ss_v800/best.pt', dev='cpu')
S1 = load_net(f'{RUNS}/reg_std_ss_v800/best.pt', dev='cpu')
CAS = {k: load_net(f'{RUNS}/cas{k}_std_ss_v800/best.pt', dev='cpu') for k in (2, 3)}
ANC = {k: StageAnchors(f'{RUNS}/cas{k}_std_ss_v800', None, link2, device='cpu') for k in (2, 3)}
STK = {k: load_net(f'{RUNS}/stack{k}_w14_ss_v800/best.pt', dev='cpu') for k in (2, 3)}


def load_rr(k):
    s = torch.load(f'{RUNS}/reread{k}_w14_ss_v800/best.pt', map_location='cpu')
    net = rr.two_input_unet(); net.load_state_dict(s['ema']); return net, s['scale']


RR = {k: load_rr(k) for k in (2, 3)}


def last_block(net):
    return [m for m in net.up_blocks if type(m).__name__ == 'ResBlock'][-1]


def probe(net, call, target, scale):
    """call(net) -> correction (complex grid); target: the complex grid the correction should equal."""
    out, rec = {}, {}

    def hook(name):
        def f(m, i, o):
            x = (o[0] if isinstance(o, tuple) else o).detach().float()
            rec[name] = (x.mean().item(), (x.abs() < 1e-3).float().mean().item())
        return f

    def res_in(m, i):
        if m.residual_conv is None:
            rec['res'] = (i[0].detach().float().mean().item(), None)

    def attach(n):
        blk = last_block(n)
        H = [blk.register_forward_hook(hook('out')), blk.register_forward_pre_hook(res_in)]
        if blk.residual_conv is not None:
            H.append(blk.residual_conv.register_forward_hook(hook('res')))
        return H
    tr = to_real(target) / scale; e = lambda x: x.pow(2).sum().item()
    H = attach(net); net.eval()
    with torch.no_grad():
        f = to_real(call(net)) / scale
    out['zero_frac_eval'] = rec['out'][1]; out['res_mean_eval'] = rec['res'][0]
    out['corr_energy'] = e(f) / e(tr); out['r2'] = 1 - e(f - tr) / e(tr)
    for h in H:
        h.remove()
    net = copy.deepcopy(net); rec.clear(); H = attach(net)      # train mode moves the BN running statistics: use a copy
    net.train(); torch.manual_seed(2); net.zero_grad(set_to_none=True)
    f = to_real(call(net)) / scale; loss = F.mse_loss(f, tr); loss.backward()
    out['res_mean'] = rec['res'][0]; out['zero_frac'] = rec['out'][1]; out['out_mean'] = rec['out'][0]
    out['g_total'] = math.sqrt(sum(q.grad.pow(2).sum().item() for q in net.parameters() if q.grad is not None))
    out['g_inner'] = math.sqrt(sum(q.grad.pow(2).sum().item() for n, q in net.named_parameters()
                                   if q.grad is not None and 'output_conv' not in n))
    out['loss'] = loss.item()
    for h in H:
        h.remove()
    return {k: (round(v, 6) if isinstance(v, float) else v) for k, v in out.items()}


def ucall(net, x, snr, sc):
    """Correction of a single-input stage network (regress without the anchor)."""
    c = to_real(x) / sc; t = torch.zeros(c.shape[0], dtype=torch.long)
    return to_complex(net_call(net, c, t, snr).float()) * sc


res = {}
for snr in SN:
    for v in (650.0, 800.0):
        d = frames('test', snr, v, 0, link)
        d = {k: (x[:NF] if torch.is_tensor(x) and x.dim() and x.shape[0] == 64 and k != 'guard' else x) for k, x in d.items()}
        s = d['snr_db']; Ht = d['H']
        with torch.no_grad():
            Aw = aw(lw.ls(d['Y']), s); n, sc, _ = C; Hc = regress(n, Aw, s, sc)
            A1 = a1(d['Hls'], s); n1, sc1, _ = S1; H1 = regress(n1, A1, s, sc1)
            Hk, Ak = H1, {}
            for k in (2, 3):
                D = decide(link, d['Y'], Hk, d['guard'], s)
                Ak[k] = ANC[k](stage2_input(link, link2, d['Y'], Hk, D), s); nk, sck, _ = CAS[k]; Hk = regress(nk, Ak[k], s, sck)
            n2, sc2, _ = STK[2]; Hc1 = regress(n2, Hc, s, sc2)
            r2n, r2s = RR[2]; Hr2 = Hc + rr.forward2(r2n.eval(), Aw, Hc, s, r2s)
        key = f'snr{snr:g}_v{v:g}'; res[key] = {}
        jobs = {'C': (C[0], lambda m, x=Aw: ucall(m, x, s, C[1]), Ht - Aw, C[1]),
                'S1': (S1[0], lambda m, x=A1: ucall(m, x, s, S1[1]), Ht - A1, S1[1])}
        for k in (2, 3):
            jobs[f'S{k}'] = (CAS[k][0], lambda m, x=Ak[k], sc=CAS[k][1]: ucall(m, x, s, sc), Ht - Ak[k], CAS[k][1])
        jobs['C+1'] = (STK[2][0], lambda m: ucall(m, Hc, s, STK[2][1]), Ht - Hc, STK[2][1])
        jobs['C+2'] = (STK[3][0], lambda m: ucall(m, Hc1, s, STK[3][1]), Ht - Hc1, STK[3][1])
        for k, prev in ((2, Hc), (3, Hr2)):
            net, sc = RR[k]
            jobs[f'R{k}'] = (net, lambda m, p=prev, sc=sc: rr.forward2(m, Aw, p, s, sc), Ht - prev, sc)
        for name, (net, call, tgt, sc) in jobs.items():
            res[key][name] = probe(net, call, tgt, sc)
            print(key, name, res[key][name], flush=True)
        json.dump(res, open(OUT + '.tmp', 'w'), indent=1); os.replace(OUT + '.tmp', OUT)
print('LASTBLOCK DONE', flush=True)
