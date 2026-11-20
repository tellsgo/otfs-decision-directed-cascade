"""Iterated data-aided LMMSE: stage 1 on standard windows, stages 2..L on data-cancelled wide windows."""
import os
import sys, json, torch
sys.path.insert(0, '__OTFS_ROOT__/code')
from otfs5.sim import *; from otfs5.layouts import get_layout; from otfs5.twostage import *
dev = os.environ.get('OTFS_DEV', 'cuda'); snr = float(sys.argv[1]); k2 = int(sys.argv[2]); L = int(sys.argv[3])
tr = PathBank('__OTFS_ROOT__/paths', TRAIN_CITIES, 'train', device=dev); te = PathBank('__OTFS_ROOT__/paths', TRAIN_CITIES, 'test', device=dev)
link = Link(layout=get_layout('std'), data_tx=(0,)); link2 = wide_link(link, k2)
S = lambda bank: Scenario(bank, link, (30.0, 800.0))
stages = []
def run(d, upto):
    H = stages[0](d['Hls']); out = [H]
    for A in stages[1:upto]:
        D = decide(link, d['Y'], H, d['guard'], d['snr_db'])
        H = A(stage2_input(link, link2, d['Y'], H, D)); out.append(H)
    return out
def p1(bs, g):
    d = S(tr).draw(bs, g, snr=snr); return d['H'], d['Hls']
stages.append(GenericLMMSE(p1, link))
for l in range(1, L):
    def pl(bs, g):
        d = S(tr).draw(bs, g, snr=snr); H = run(d, l)[-1]
        D = decide(link, d['Y'], H, d['guard'], d['snr_db'])
        return d['H'], stage2_input(link, link2, d['Y'], H, D)
    stages.append(GenericLMMSE(pl, link2))
    print('built stage', l + 1, flush=True)
res = {}
for v in (250, 500, 650, 800, 1000):
    g = torch.Generator(device=dev); g.manual_seed(v); d = S(te).draw(256, g, speed=float(v), snr=snr)
    hs = run(d, L); res[v] = [nmse_db(h, d['H'])[0] for h in hs]
    print(f'SNR {snr:g} kmax2 {k2} v {v}:', ' '.join(f'{x:6.2f}' for x in res[v]), flush=True)
json.dump(res, open(f'__OTFS_ROOT__/results/v22/p5_iter_lmmse_snr{snr:g}_k{k2}_L{L}.json', 'w'), indent=1)
