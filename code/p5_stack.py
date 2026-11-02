"""P5 round 3: stage-matched control without cancellation.  Stage 1 is the single-stage wide-window receiver C
(reg_w14_ss_v800, |kappa| <= 14 on the 6.73% guard).  Stage k >= 2 refines the estimate of stage k-1 with its own
regression network of the same architecture, H_k = H_{k-1} + f_k(H_{k-1}, SNR), trained like the cascade stages
(25000 steps of 64 frames, same optimizer and schedule), but without any data cancellation: the wide window it sees is
the one of stage 1, so the control has the depth, the network count and the training budget of the cascade.
  python p5_stack.py train --out RUN --prev RUN2,...       (stage 2: --prev empty)
  python p5_stack.py eval  --out RES.json --prev RUN2,RUN3"""
import argparse, copy, json, math, os, time, zlib, torch
from otfs5.anchor import AnchorBank, SNR_GRID
from otfs5.baselines import detect_ber
from otfs5.diffusion import build_unet, regress, regression_loss, to_real
from otfs5.evaluate import load_net
from otfs5.layouts import get_layout
from otfs5.sim import TRAIN_CITIES, UNSEEN_CITIES, Link, PathBank, Scenario, nmse_db
import os; dev = os.environ.get('OTFS_DEV', 'cuda'); PATHS = '__OTFS_ROOT__/paths'; R = '__OTFS_ROOT__/runs_v21'

class LazyAnchor:
    """The cached w14 AnchorBank weights kept in host memory; one SNR point at a time on the GPU (free GPU memory is
    short of the 6.8 GB that all seven points need).  Every batch then uses a single SNR of the grid."""
    def __init__(self, link, layout='w14', root='__OTFS_ROOT__/lmmse_v21'):
        from otfs5.baselines import window_vectors
        self.wv = window_vectors; self.link = link; self.W = {}; self.cur = (None, None)
        tag = f'{layout}_v30-800_n16384_ue1_bs1.047_ss'
        for s in SNR_GRID:
            W = torch.load(f'{root}/{tag}_snr{s:+.1f}.pt', map_location='cpu')
            self.W[s] = tuple((x.to(torch.float16).pin_memory() if dev == 'cuda' else x.to(torch.float16)) for x in (W.real, W.imag))
    def __call__(self, Hls, snr_db):
        from otfs5.anchor import half_cmatmul
        s = float(snr_db[0]); assert bool((snr_db == s).all()), 'one SNR per batch'
        if self.cur[0] != s:
            self.cur = (s, tuple(w.to(dev, non_blocking=True) for w in self.W[s]))
        y = self.wv(self.link, Hls).flatten(1)
        return half_cmatmul(y, *self.cur[1]).view(Hls.shape)

class Stack:
    def __init__(self, prev):
        self.link = Link(layout=get_layout('w14'), data_tx=(0,))
        self.anchor = LazyAnchor(self.link)
        self.nets = [load_net(f'{R}/reg_w14_ss_v800/best.pt', dev=dev)] + [load_net(f'{p}/best.pt', dev=dev) for p in prev]

    @torch.no_grad()
    def chain(self, d):
        n, sc, _ = self.nets[0]; H = regress(n, self.anchor(d['Hls'], d['snr_db']), d['snr_db'], sc); out = [H]
        for n, sc, _ in self.nets[1:]:
            H = regress(n, H, d['snr_db'], sc); out.append(H)
        return out

def train(a):
    torch.manual_seed(a.seed); torch.backends.cudnn.benchmark = True; os.makedirs(a.out, exist_ok=True)
    prev = [x for x in a.prev.split(',') if x]; st = Stack(prev)
    tr = Scenario(PathBank(PATHS, TRAIN_CITIES, 'train', device=dev), st.link, (30.0, 800.0))
    va = Scenario(PathBank(PATHS, TRAIN_CITIES, 'val', device=dev), st.link, (30.0, 800.0))
    grid = torch.tensor(SNR_GRID, device=dev); gen = torch.Generator(device=dev); gen.manual_seed(a.seed)
    def draw(scen, B, g, snr=None):
        snr = grid[torch.randint(0, len(grid), (1,), generator=g, device=dev)].expand(B) if snr is None else snr
        d = scen.draw(B, g, snr=snr); d['A'] = st.chain(d)[-1]; return d
    net = build_unet(32, (1, 2, 4), (), num_res_blocks=2).to(dev); ema = copy.deepcopy(net).eval()
    for q in ema.parameters():
        q.requires_grad_(False)
    fnet = torch.compile(net) if a.compile else net
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-6)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 1000) * 0.5 * (1 + math.cos(math.pi * min(s, a.steps) / a.steps)))
    ck = os.path.join(a.out, 'last.pt'); step, best, scale = 0, float('inf'), None
    if os.path.exists(ck):
        s = torch.load(ck, map_location=dev); net.load_state_dict(s['net']); ema.load_state_dict(s['ema']); opt.load_state_dict(s['opt'])
        sched.load_state_dict(s['sched']); step, best, scale = s['step'], s['best'], s['scale']; gen.manual_seed(a.seed + step)
    if scale is None:
        with torch.no_grad():
            scale = math.sqrt(sum(to_real(d['H'] - d['A']).pow(2).mean().item() for d in (draw(tr, 64, gen) for _ in range(10))) / 10)
    cfg = dict(vars(a), mode='reg', anchor='stack', scale=scale, model_channels=32, channel_mult='1,2,4', attention='', num_res_blocks=2,
               params=sum(q.numel() for q in net.parameters()))
    json.dump(cfg, open(os.path.join(a.out, 'config.json'), 'w'), indent=1)
    print(f'stack stage {len(prev) + 2}: scale {scale:.3e}', flush=True)
    vgen = torch.Generator(device=dev); net.train(); t0 = time.time(); run = None
    while step < a.steps:
        with torch.no_grad():
            d = draw(tr, a.bs, gen)
        loss = regression_loss(fnet, d['H'], d['A'], d['snr_db'], scale)
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step(); step += 1
        with torch.no_grad():
            for pe, pn in zip(ema.parameters(), net.parameters()):
                pe.mul_(0.999).add_(pn.detach(), alpha=0.001)
            for be, bn in zip(ema.buffers(), net.buffers()):
                be.copy_(bn)
        run = loss.item() if run is None else 0.98 * run + 0.02 * loss.item()
        if step % 500 == 0:
            print(f'step {step} loss {run:.4f} {(time.time()-t0)/500*1e3:.0f} ms/step', flush=True); t0 = time.time()
        if step % 5000 == 0 or step == a.steps:
            net.eval(); v = []
            for snr in (10.0, 20.0):
                vgen.manual_seed(12345); hs, gs = [], []
                for _ in range(4):
                    dv = draw(va, 64, vgen, snr=snr); hs.append(regress(ema, dv['A'], dv['snr_db'], scale)); gs.append(dv['H'])
                v.append(nmse_db(torch.cat(hs), torch.cat(gs))[0])
            net.train(); print(f'VAL step {step} NMSE@10/20dB {v[0]:.2f} {v[1]:.2f}', flush=True); score = sum(v) / 2
            torch.save(dict(net=net.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), step=step, best=min(best, score), scale=scale), ck + '.tmp'); os.replace(ck + '.tmp', ck)
            if score < best:
                best = score; torch.save(dict(ema=ema.state_dict(), scale=scale, step=step, val=v, config=cfg), os.path.join(a.out, 'best.pt'))
    print('done', flush=True)

if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('cmd', choices=['train']); p.add_argument('--out', required=True); p.add_argument('--prev', default='')
    p.add_argument('--steps', type=int, default=25000); p.add_argument('--bs', type=int, default=64); p.add_argument('--lr', type=float, default=2e-4)
    p.add_argument('--compile', action='store_true'); p.add_argument('--seed', type=int, default=0)
    a = p.parse_args(); train(a)
