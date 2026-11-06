"""Summary of PREFIX_snr{10,20}.json (p5m_linear.py) for Table IV and Sec. V-E: NMSE of the linear receivers, the wide-window terms of
the linear chain, and the error-disturbance law e(D) = e_inf + kappa D calibrated per point on C-lin (D = N + I_0) and
Ceil-lin (D = N), used to predict S2-lin (D = N + I_1) and S3-lin (D = N + I_2).

  python p5m_analyze_linear.py RESULTS_DIR OUT.json [PREFIX]     # PREFIX defaults to p5m_linear
"""
import json
import math
import sys

R = sys.argv[1]; OUT = sys.argv[2]; PREFIX = sys.argv[3] if len(sys.argv) > 3 else 'p5m_linear'
db = lambda x: 10 * math.log10(x)
mean = lambda x: sum(x) / len(x)
out = {}
for snr in (20, 10):
    try:
        L = json.load(open(f'{R}/{PREFIX}_snr{snr}.json'))
    except FileNotFoundError:
        continue
    for key, r in L.items():
        P = sum(r['pilot']); n = len(r['pilot'])
        N, I0, I1, I2 = (sum(r[k]) / P for k in ('noise', 'before', 'after1', 'after2'))
        e = {nm: mean(r[f'err_{nm}']) for nm in ('S1lin', 'S2lin', 'S3lin', 'Clin', 'Ceil')}
        kap = (e['Clin'] - e['Ceil']) / I0; einf = e['Ceil'] - kap * N
        pred2, pred3 = einf + kap * (N + I1), einf + kap * (N + I2)
        o = {nm: db(v) for nm, v in e.items()}
        o.update(noise=db(N), before=db(I0), after1=db(I1), after2=db(I2), ser1=mean(r['ser1']), ser2=mean(r['ser2']),
                 delta1=db((N + I0) / (N + I1)), delta2=db((N + I0) / (N + I2)), e_inf=db(einf) if einf > 0 else None,
                 kappa=kap, pred_S2=db(pred2) if pred2 > 0 else None, pred_S3=db(pred3) if pred3 > 0 else None,
                 err_pred_S2=(db(pred2) - o['S2lin']) if pred2 > 0 else None,
                 err_pred_S3=(db(pred3) - o['S3lin']) if pred3 > 0 else None,
                 S3_minus_C=o['S3lin'] - o['Clin'], S2_minus_C=o['S2lin'] - o['Clin'], S3_minus_Ceil=o['S3lin'] - o['Ceil'])
        for nm in ('S1lin', 'S2lin', 'S3lin', 'Clin', 'Ceil'):
            o[f'BER_{nm}'] = sum(r[f'biterr_{nm}']) / (r['nbits'] * n)
        out[key] = o
json.dump(out, open(OUT, 'w'), indent=1)
f = lambda x: '   -  ' if x is None else f'{x:6.2f}'
print('key             S1lin  S2lin  S3lin  Clin   Ceil  | N     I0     I1     I2    | D1    D2   | predS2 predS3 errS2 errS3 | S3-C  S2-C  S3-Ceil')
for k, o in out.items():
    print(f"{k:15s} {f(o['S1lin'])} {f(o['S2lin'])} {f(o['S3lin'])} {f(o['Clin'])} {f(o['Ceil'])} | {f(o['noise'])} {f(o['before'])} {f(o['after1'])} {f(o['after2'])} |"
          f" {f(o['delta1'])} {f(o['delta2'])} | {f(o['pred_S2'])} {f(o['pred_S3'])} {f(o['err_pred_S2'])} {f(o['err_pred_S3'])} | {f(o['S3_minus_C'])} {f(o['S2_minus_C'])} {f(o['S3_minus_Ceil'])}")
