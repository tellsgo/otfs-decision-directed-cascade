"""LMMSE-only sweep: conventional vs Doppler-centred layouts over speed (stats over 30-800 km/h)."""
import os
import sys, json, torch
sys.path.insert(0, '__OTFS_ROOT__/code')
from otfs5.sim import *; from otfs5.baselines import LMMSE; from otfs5.layouts import get_layout
dev = os.environ.get('OTFS_DEV', 'cuda')
tr = PathBank('__OTFS_ROOT__/paths', TRAIN_CITIES, 'train', device=dev)
te = PathBank('__OTFS_ROOT__/paths', TRAIN_CITIES, 'test', device=dev)
out = {}
for name, centre in [('std', False), ('k11', False), ('dc3', True), ('dc5', True), ('std', True), ('k11', True)]:
    link = Link(layout=get_layout(name)); key = f"{name}{'+centre' if centre else ''}"
    row = dict(overhead=link.layout.overhead(64, 128))
    for snr in (10.0, 20.0):
        lm = LMMSE(Scenario(tr, link, (30.0, 800.0), centre=centre), snr, n_draws=8192)
        for v in (120, 250, 500, 650, 800):
            g = torch.Generator(device=dev); g.manual_seed(v); d = Scenario(te, link, centre=centre).draw(256, g, speed=float(v), snr=snr)
            row[f'ls_{snr:g}_{v}'] = nmse_db(d['Hls'], d['H'])[0]; row[f'lmmse_{snr:g}_{v}'] = nmse_db(lm(d['Hls']), d['H'])[0]
        del lm; torch.cuda.empty_cache()
    out[key] = row
    print(f"{key:12s} {100*row['overhead']:5.2f}% LMMSE@20dB by speed 120/250/500/650/800:",
          ' '.join(f"{row[f'lmmse_20_{v}']:6.2f}" for v in (120, 250, 500, 650, 800)), flush=True)
json.dump(out, open('__OTFS_ROOT__/results/v22/p5_sweep.json', 'w'), indent=1)
