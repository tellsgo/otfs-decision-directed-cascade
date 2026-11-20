"""Summary of p5m_leak_snr{10,20}.json: per point (SNR, speed) the wide-window terms relative to
the pilot response, their closed forms, the stage NMSE, the reproduction check against
results/v22/p5_r3_std2.json and the comparison with receiver C (results/v22/p5_r3_w14.json, same frames).
RESULTS_DIR holds p5m_leak_snr10.json and p5m_leak_snr20.json.

  python p5m_analyze_leak.py RESULTS_DIR OUT.json
"""
import json
import math
import os
import sys

R = sys.argv[1]; OUT = sys.argv[2]
V21 = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results', 'v22')
std = json.load(open(f'{V21}/p5_r3_std2.json')); w14 = json.load(open(f'{V21}/p5_r3_w14.json'))
db = lambda x: 10 * math.log10(x)
S = lambda x: sum(x)
out = {}
for snr in (10, 20):
    L = json.load(open(f'{R}/p5m_leak_snr{snr}.json'))
    for key, r in L.items():
        n = len(r['pilot']); P = S(r['pilot']); I0 = S(r['before']); N = S(r['noise'])
        o = dict(n=n, noise=db(N / P), before=db(I0 / P), rho_db=db(I0 / N), delta_max=db(1 + I0 / N))
        for s in (1, 2):
            nb = r['nbits'] * n
            ber = S(r[f'ber_bits{s}']) / nb
            lam = S(r[f'L_dh{s}']) / S(r['L_h']); gam = S(r[f'L_hh{s}']) / S(r['L_h'])
            mu = (1 + gam - lam) / 2                            # Re L_W<h, h_hat> / L_W(h)
            Ia = S(r[f'after{s}'])
            o[f's{s}'] = dict(
                chan=db(S(r[f'chan{s}']) / P), dec=db(S(r[f'dec{s}']) / P), after=db(Ia / P),
                after_minus_sum=db(Ia) - db(S(r[f'chan{s}']) + S(r[f'dec{s}'])),
                chan_vs_LW=db(S(r[f'chan{s}'])) - db(S(r[f'L_dh{s}'])),
                dec_pred=db(4 * ber * mu * S(r['L_h']) / P) if mu > 0 and ber > 0 else None,
                dec_pred_simple=db(4 * ber * S(r[f'L_hh{s}']) / P) if ber > 0 else None,
                after_pred=db((lam + 4 * ber * mu) * I0 / P) if lam + 4 * ber * mu > 0 else None,
                lam_db=db(lam), gamma_db=db(gam), mu=mu, ber=ber, ser=S(r[f'ser{s}']) / n,
                delta=db((N + I0) / (N + Ia)))
        for s in (1, 2, 3):
            o[f'S{s}'] = db(S(r[f'err_S{s}']) / n); o[f'A{s}'] = db(S(r[f'errA_S{s}']) / n)
            o[f'BER_S{s}'] = S(r[f'biterr_S{s}']) / (r['nbits'] * n)
        o['Clin'] = db(S(r['err_Clin']) / n)
        ref = std.get(key)
        if ref:
            o['repro_max_abs_db'] = max(abs(o[f'S{s}'] - db(S(ref[f'S{s}']['err_frames']) / len(ref[f'S{s}']['err_frames'])))
                                        for s in (1, 2, 3))
            o['repro_users_same'] = ref['users'] == r['users']
        c = w14.get(key)
        if c:
            for nm in ('C', 'C_stack2', 'C_stack3'):
                o[nm] = db(S(c[nm]['err_frames']) / len(c[nm]['err_frames']))
            o['S2_minus_C'] = o['S2'] - o['C']; o['S3_minus_C'] = o['S3'] - o['C']
            o['S3_minus_Cbest'] = o['S3'] - min(o['C'], o['C_stack2'], o['C_stack3'])
        out[key] = o
json.dump(out, open(OUT, 'w'), indent=1)
f = lambda x: '   -  ' if x is None else f'{x:6.2f}'
print('key              noise before | s1: chan   dec  decP after aftP  lamS1 | s2: chan   dec  decP after aftP | D1    D2  Dmax | S1     S2     S3     C    S2-C  S3-C | repro')
for k, o in out.items():
    a, b = o['s1'], o['s2']
    print(f"{k:16s} {f(o['noise'])} {f(o['before'])} | {f(a['chan'])} {f(a['dec'])} {f(a['dec_pred'])} {f(a['after'])} {f(a['after_pred'])} {f(a['lam_db'])} |"
          f" {f(b['chan'])} {f(b['dec'])} {f(b['dec_pred'])} {f(b['after'])} {f(b['after_pred'])} | {f(a['delta'])} {f(b['delta'])} {f(o['delta_max'])} |"
          f" {f(o['S1'])} {f(o['S2'])} {f(o['S3'])} {f(o.get('C'))} {f(o.get('S2_minus_C'))} {f(o.get('S3_minus_C'))} | {o.get('repro_max_abs_db', float('nan')):.3f}")
