"""How many shots the fail-closed pair gate needs before it can reject the bias seen on
ibm_fez. Same empirical frequencies, every circuit's counts multiplied by k, analysis rerun.
The gate rejects when |pair residual| > rho_total(pair)."""
import os
import json, sys, io, contextlib, copy
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'code'))
os.chdir(os.path.join(ROOT, 'data'))
import qmintw_hw as H
raw = json.load(open('ibm_zne/zne_counts.json'))
rows = []
for k in (1, 2, 4, 8, 16, 32):
    r = copy.deepcopy(raw)
    r['counts'] = {n: {b: v * k for b, v in c.items()} for n, c in raw['counts'].items()}
    with contextlib.redirect_stdout(io.StringIO()):
        o = H.analyse_zne(r, verbose=False)
    p = next(x for x in o['results'] if x['role'] == 'pair')['modes']['fresh']
    g = {x['name']: x['modes']['fresh'] for x in o['results'] if x['role'] != 'pair'}
    row = dict(shots=10000 * k, pair_rho=p['rho_total'], rho_cal=p['rho_cal'], rho_stat=p['rho_stat'],
               L_lab=p['L_lab'], residual=p['pair_residual'], gate='REJECT' if not p['pair_ok'] else 'pass',
               ghz_rho=g['t_ghz']['rho_total'], vqe_rho=g['t_vqe0']['rho_total'])
    rows.append(row)
    print(f"{row['shots']:>7} shots/circuit: pair rho {row['pair_rho']:.4f} (cal {row['rho_cal']:.4f} stat {row['rho_stat']:.4f} "
          f"lab {row['L_lab']:.4f} bias 0.0100) residual {row['residual']:+.4f} -> {row['gate']};  "
          f"ghz rho {row['ghz_rho']:.4f} vqe rho {row['vqe_rho']:.4f}", flush=True)
json.dump(rows, open('ibm_zne/zne_gate_power.json', 'w'), indent=1)
