import os
import json, sys, io, contextlib
import numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'code'))
os.chdir(os.path.join(ROOT, 'data'))
import qmintw_hw as H
raw = json.load(open('ibm_zne/zne_counts.json'))
user = json.load(open('ibm_zne/zne_analysis_device.json'))
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    o = H.analyse_zne(raw)
json.dump(o, open('ibm_zne/zne_analysis_rederived.json', 'w'), indent=1, default=float)
md = 0.0
for a, b in zip(user['results'], o['results']):
    assert a['name'] == b['name']
    md = max(md, abs(a['extrapolated'] - b['extrapolated']))
    for m in ('fresh', 'drift'):
        for k in ('rho_cal', 'exact', 'rho_stat', 'L_lab', 'rho_total', 'error'):
            md = max(md, abs(a['modes'][m][k] - b['modes'][m][k]))
        assert a['modes'][m]['verdict'] == b['modes'][m]['verdict']
        assert a['modes'][m]['covered'] == b['modes'][m]['covered']
print('max difference from the analysis saved at run time:', md)
print('placement', o['placement'], 'folds', o['folds_exact'], 'context', o['context_test_ok'])
