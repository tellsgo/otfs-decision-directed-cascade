import os
import sys, json, torch
sys.path.insert(0, '__OTFS_ROOT__/code')
from otfs5.sim import *; from otfs5.layouts import get_layout; from otfs5.twostage import *
dev = os.environ.get('OTFS_DEV', 'cuda'); snr = float(sys.argv[1]) if len(sys.argv) > 1 else 20.0
tr = PathBank('__OTFS_ROOT__/paths', TRAIN_CITIES, 'train', device=dev); te = PathBank('__OTFS_ROOT__/paths', TRAIN_CITIES, 'test', device=dev)
link = Link(layout=get_layout('std'), data_tx=(0,)); lk11 = Link(layout=get_layout('k11'), data_tx=(0,))
S = lambda bank, l: Scenario(bank, l, (30.0, 800.0))
def p1(bs, g):
    d = S(tr, link).draw(bs, g, snr=snr); return d['H'], d['Hls']
A1 = GenericLMMSE(p1, link)
def p11(bs, g):
    d = S(tr, lk11).draw(bs, g, snr=snr); return d['H'], d['Hls']
A11 = GenericLMMSE(p11, lk11)
res = {}
for k2 in (14, 31):
    link2 = wide_link(link, k2)
    def p2(bs, g, oracle=False):
        d = S(tr, link).draw(bs, g, snr=snr); H1 = A1(d['Hls'])
        D = d['X'][:, 0] - pilot_frame(link, bs, dev)[:, 0] if oracle else decide(link, d['Y'], H1, d['guard'], d['snr_db'])
        return d['H'], stage2_input(link, link2, d['Y'], H1, D)
    A2 = GenericLMMSE(p2, link2)
    for v in (250, 500, 650, 800, 1000):
        g = torch.Generator(device=dev); g.manual_seed(v)
        d = S(te, link).draw(256, g, speed=float(v), snr=snr)
        H1 = A1(d['Hls']); D = decide(link, d['Y'], H1, d['guard'], d['snr_db'])
        H2 = A2(stage2_input(link, link2, d['Y'], H1, D))
        Dor = d['X'][:, 0] - pilot_frame(link, 256, dev)[:, 0]
        H2o = A2(stage2_input(link, link2, d['Y'], H1, Dor))
        ser = ((D - Dor).abs() > 1e-3).float()[:, ~d['guard']].mean().item()
        g = torch.Generator(device=dev); g.manual_seed(v); d11 = S(te, lk11).draw(256, g, speed=float(v), snr=snr)
        r = dict(stage1=nmse_db(H1, d['H'])[0], stage2=nmse_db(H2, d['H'])[0], stage2_oracle_data=nmse_db(H2o, d['H'])[0],
                 ser_stage1=ser, k11_single=nmse_db(A11(d11['Hls']), d11['H'])[0])
        res[f'k2={k2}_v={v}'] = r
        print(f'SNR {snr:g} kmax2 {k2:2d} v {v:4d}: stage1 {r["stage1"]:6.2f} stage2 {r["stage2"]:6.2f} (oracle data {r["stage2_oracle_data"]:6.2f}) SER1 {ser:.3f} | k11 single {r["k11_single"]:6.2f}', flush=True)
json.dump(res, open(f'__OTFS_ROOT__/results/v22/p5_twostage_lmmse_snr{snr:g}.json', 'w'), indent=1)
