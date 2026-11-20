"""P5 table: NMSE, BER and hard-decision rate per frame versus speed (single stream, test cities)."""
import json, math, sys
R = sys.argv[1] if len(sys.argv) > 1 else '../results/v22'
cas = json.load(open(f'{R}/p5_cascade.json')) if len(sys.argv) < 3 else json.load(open(f'{R}/{sys.argv[2]}'))
def h2(p): return 0.0 if p <= 0 else -p * math.log2(p) - (1 - p) * math.log2(1 - p)
def rate(ber, ndata): return 2 * ndata * (1 - h2(ber))            # bits per frame through a BSC (hard decisions)
ND = {'std': 8192 - 551, 'k11': round(8192 * (1 - 0.1043701171875))}
for snr, sfx in (('20', ''), ('10', '_s10')):
    std = json.load(open(f'{R}/p5_std1{sfx}.json'))['results']['test']
    k11 = json.load(open(f'{R}/p5_k11{sfx}.json'))['results']['test']
    print(f'--- {snr} dB')
    for v in (120, 250, 500, 650, 800):
        c = cas[f'test_snr{snr}_v{v}']; s = std[f'speed={float(v)}']; k = k11[f'speed={float(v)}']
        rs = [rate(b, ND['std']) for b in c['ber_stream0']]; rk = rate(k['reg']['ber'], ND['k11'])
        print(v, 'NMSE lmmse %.2f' % s['lmmse']['nmse_db'], 'cas', [round(x, 2) for x in c['nmse_db']], 'k11 %.2f' % k['reg']['nmse_db'],
              '| BER cas', ['%.2e' % x for x in c['ber_stream0']], 'k11 %.2e' % k['reg']['ber'],
              '| rate cas/k11', [round(x / rk, 3) for x in rs])
