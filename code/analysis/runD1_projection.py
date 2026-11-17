import os
import json, sys, io, contextlib, copy
import numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'code'))
os.chdir(os.path.join(ROOT, 'data'))
import qmintw_hw as H
raw = json.load(open('ibm_zne/zne_counts.json'))
err = {'t_ghz': 0.05815888826751081, 't_vqe0': 0.04269335172473018}
out = []
for k in [1, 2, 4, 6, 7, 8, 9, 10, 12, 16, 24, 32, 40, 48]:
    r = copy.deepcopy(raw)
    r['counts'] = {n: {b: v * k for b, v in c.items()} for n, c in raw['counts'].items()}
    with contextlib.redirect_stdout(io.StringIO()):
        o = H.analyse_zne(r, verbose=False)
    d = {x['name']: x['modes']['fresh'] for x in o['results']}
    row = dict(shots=10000 * k, gate_rejects=not d['amplified pair']['pair_ok'],
               pair_rho=d['amplified pair']['rho_total'],
               ghz_covered=d['t_ghz']['rho_total'] >= err['t_ghz'], ghz_rho=d['t_ghz']['rho_total'],
               vqe_covered=d['t_vqe0']['rho_total'] >= err['t_vqe0'], vqe_rho=d['t_vqe0']['rho_total'])
    out.append(row); print(row, flush=True)
json.dump(out, open('ibm_zne/zne_gate_cross.json', 'w'), indent=1)
