"""Gaussian-level look at the ZNE data: bootstrap standard errors of the per-scale
mitigated values and the extrapolated value, resampling every circuit (calibrations
included) multinomially. This is NOT the certificate; it is a check of how far each
residual sits from shot noise, to separate model bias from statistics."""
import os
import json, sys
import numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'code'))
os.chdir(os.path.join(ROOT, 'data'))
import qmintw_hw as H
raw = json.load(open('ibm_zne/zne_counts.json'))
meta = raw['meta']; Q = meta['Q']; scales = meta['scales']
w = H.richardson_weights(scales)
items = {it['name']: it for it in meta['plan']}
pos, _, _ = H.bit_map_from_probe(raw['counts'], Q)
C = {n: H.to_logical(c, pos, Q) for n, c in raw['counts'].items()}
groups = {'pair': ('pair', 1.0), 't_ghz': ('t_ghz', 1.0), 't_vqe0': ('t_vqe0', items['t_vqe0_c1']['ideal'])}
def names(g):
    return [f'{g}_c{c}' for c in scales]
def evaluate(Cx):
    K0 = np.zeros(Q); N0 = 0; K1 = np.zeros(Q); N1 = 0
    for a, b in (('cal0', 'cal1'), ('cal0_end', 'cal1_end')):
        k0, n0, k1, n1 = H.rates_from_cal(Cx[a], Cx[b], Q)
        K0 += k0; N0 += n0; K1 += k1; N1 += n1
    p0, p1 = K0 / N0, K1 / N1
    out = {}
    for g in groups:
        terms = [(int(m), float(wt)) for m, wt in items[names(g)[0]]['terms']]
        mus = np.array([sum(wt * H.mitigated(Cx[n], m, p0, p1, Q) for m, wt in terms) for n in names(g)])
        out[g] = (mus, float(w @ mus))
    return out
base = evaluate(C)
rng = np.random.default_rng(2026)
B = 2000
samples = {g: [] for g in groups}
need = ['cal0', 'cal1', 'cal0_end', 'cal1_end'] + sum((names(g) for g in groups), [])
for _ in range(B):
    Cb = dict(C)
    for n in need:
        c = C[n]; N = int(c.sum())
        Cb[n] = rng.multinomial(N, c / N).astype(float)
    r = evaluate(Cb)
    for g in groups:
        samples[g].append(np.concatenate([r[g][0], [r[g][1]]]))
res = {}
for g, (gname, ideal) in groups.items():
    S = np.array(samples[g]); se = S.std(axis=0, ddof=1)
    mus, ext = base[g]
    d31 = S[:, 1] - S[:, 0]
    r = dict(ideal=ideal, mus=mus.tolist(), extrapolated=ext, se_scales=se[:3].tolist(),
             se_extrap=float(se[3]), residual=ext - ideal,
             z_residual=float((ext - ideal) / se[3]),
             readout_only_residual=float(mus[0] - ideal),
             z_readout_only=float((mus[0] - ideal) / se[0]),
             c3_minus_c1=float(mus[1] - mus[0]), se_c3_minus_c1=float(d31.std(ddof=1)),
             z_c3_minus_c1=float((mus[1] - mus[0]) / d31.std(ddof=1)))
    res[g] = r
    print(f"{g:7s} mus " + " ".join(f"{m:+.4f}±{s:.4f}" for m, s in zip(mus, se[:3])) +
          f" | extrap {ext:+.4f}±{se[3]:.4f}  residual {ext-ideal:+.4f} ({r['z_residual']:+.1f} se)"
          f" | readout-only residual {mus[0]-ideal:+.4f} ({r['z_readout_only']:+.1f} se)"
          f" | c3-c1 {mus[1]-mus[0]:+.4f} ({r['z_c3_minus_c1']:+.1f} se)")
json.dump(dict(B=B, seed=2026, results=res), open('ibm_zne/zne_bootstrap.json', 'w'), indent=1)

# diagnostic: per-unit-scale decay (c5 - c1)/4 against the published two-qubit error
pub = {'pair': [0.002229320658320627], 't_ghz': [0.002229320658320627, 0.002156965453633225, 0.002686158046128845]}
print()
for g in ('pair', 't_ghz', 't_vqe0'):
    S = np.array(samples[g]); mus = base[g][0]
    slope = (mus[0] - mus[2]) / 4; sse = ((S[:, 0] - S[:, 2]) / 4).std(ddof=1)
    rel = slope / abs(mus[0])
    res[g].update(decay_per_unit_scale=float(slope), se_decay=float(sse), relative_decay=float(rel),
                  unscaled_offset=float(mus[0] + slope - res[g]['ideal']))
    extra = ''
    if g in pub:
        e = sum(pub[g]); res[g]['published_2q_sum'] = e
        extra = f'  published 2q error summed over its edges {e:.4f} (x16/15 = {16/15*e:.4f})'
    print(f"{g:7s} decay per unit scale {slope:.4f} ± {sse:.4f} (relative {rel:.4f}); "
          f"offset left at c=0 by a straight line {res[g]['unscaled_offset']:+.4f}{extra}")
json.dump(dict(B=B, seed=2026, results=res), open('ibm_zne/zne_bootstrap.json', 'w'), indent=1)
