import os
import json, sys, io, contextlib, copy
import numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'code'))
os.chdir(os.path.join(ROOT, 'data'))
import qmintw_hw as H
D = 'ibm_zne100/'
raw = json.load(open(D + 'zne_counts.json')); user = json.load(open(D + 'zne_analysis_device.json'))
with contextlib.redirect_stdout(io.StringIO()):
    o = H.analyse_zne(raw, verbose=False)
json.dump(o, open(D + 'zne_analysis_rederived.json', 'w'), indent=1, default=float)
md = 0
for a, b in zip(user['results'], o['results']):
    md = max(md, abs(a['extrapolated'] - b['extrapolated']))
    for m in ('fresh', 'drift'):
        for k in ('rho_cal', 'rho_stat', 'L_lab', 'rho_total', 'error'):
            md = max(md, abs(a['modes'][m][k] - b['modes'][m][k]))
print('rederive max diff', md)
# bootstrap
meta = raw['meta']; Q = meta['Q']; scales = meta['scales']; w = H.richardson_weights(scales)
items = {it['name']: it for it in meta['plan']}
pos, _, _ = H.bit_map_from_probe(raw['counts'], Q)
C = {n: H.to_logical(c, pos, Q) for n, c in raw['counts'].items()}
groups = {'pair': 1.0, 't_ghz': 1.0}
names = lambda g: [f'{g}_c{c}' for c in scales]
def ev(Cx):
    K0 = np.zeros(Q); N0 = 0; K1 = np.zeros(Q); N1 = 0
    for a, b in (('cal0', 'cal1'), ('cal0_end', 'cal1_end')):
        k0, n0, k1, n1 = H.rates_from_cal(Cx[a], Cx[b], Q); K0 += k0; N0 += n0; K1 += k1; N1 += n1
    p0, p1 = K0 / N0, K1 / N1; out = {}
    for g in groups:
        terms = [(int(m), float(t)) for m, t in items[names(g)[0]]['terms']]
        mus = np.array([sum(t * H.mitigated(Cx[n], m, p0, p1, Q) for m, t in terms) for n in names(g)])
        out[g] = np.concatenate([mus, [w @ mus]])
    return out
base = ev(C); rng = np.random.default_rng(2026); S = {g: [] for g in groups}
need = ['cal0', 'cal1', 'cal0_end', 'cal1_end'] + sum((names(g) for g in groups), [])
for _ in range(2000):
    Cb = dict(C)
    for n in need:
        c = C[n]; N = int(c.sum()); Cb[n] = rng.multinomial(N, c / N).astype(float)
    r = ev(Cb)
    for g in groups: S[g].append(r[g])
pub = {'pair': 0.002229320658320627, 't_ghz': 0.002229320658320627 + 0.002156965453633225 + 0.002686158046128845}
boot = {}
for g, ideal in groups.items():
    A = np.array(S[g]); se = A.std(0, ddof=1); m = base[g]
    slope = (m[0] - m[2]) / 4; sse = ((A[:, 0] - A[:, 2]) / 4).std(ddof=1)
    boot[g] = dict(mus=m[:3].tolist(), se=se[:3].tolist(), extrap=m[3], se_extrap=se[3], resid=m[3] - ideal,
                   z=(m[3] - ideal) / se[3], ro_resid=m[0] - ideal, decay=slope, se_decay=sse,
                   pred=4 / 3 * pub[g], offset=m[0] + slope - ideal,
                   c3c1=m[1] - m[0], z_c3c1=(m[1] - m[0]) / (A[:, 1] - A[:, 0]).std(ddof=1))
    b = boot[g]
    print(f"{g}: mus {np.round(m[:3],4)} se {np.round(se[:3],4)} extrap {m[3]:.4f}±{se[3]:.4f} resid {b['resid']:+.4f} ({b['z']:+.1f}se) "
          f"ro {b['ro_resid']:+.4f} decay {slope:.4f}±{sse:.4f} pred {b['pred']:.4f} offset {b['offset']:+.4f} c3-c1 z {b['z_c3c1']:+.1f}")
json.dump(boot, open(D + 'zne_bootstrap.json', 'w'), indent=1, default=float)
# projection
err = {x['name']: abs(x['modes']['fresh']['error']) for x in o['results']}
rows = []
for k in (1, 1.5, 2, 3, 4, 6, 8, 12, 16):
    r = copy.deepcopy(raw); r['counts'] = {n: {b: v * k for b, v in c.items()} for n, c in raw['counts'].items()}
    with contextlib.redirect_stdout(io.StringIO()):
        oo = H.analyse_zne(r, verbose=False)
    d = {x['name']: x['modes']['fresh'] for x in oo['results']}
    row = dict(shots=int(100000 * k), pair_rho=d['amplified pair']['rho_total'], gate_rejects=not d['amplified pair']['pair_ok'],
               ghz_rho=d['t_ghz']['rho_total'], ghz_covered=d['t_ghz']['rho_total'] >= err['t_ghz'])
    rows.append(row); print(row, flush=True)
json.dump(rows, open(D + 'zne_projection.json', 'w'), indent=1)
