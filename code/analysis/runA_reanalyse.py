import os
import json, copy, sys, io, contextlib
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'code'))
os.chdir(os.path.join(ROOT, 'data/hw1'))
import qmintw_hw as H
raw = json.load(open("hw_counts.json"))
Q = 4
def summarise(o, tag):
    print(f"\n=== {tag}")
    print("context ok:", o["readout_context_test"]["tensor_product_ok"])
    for r in o["results"]:
        s = f"{r['target']:<10}{r['mode']:<10} ideal {r['ideal']:+.3f} mit {r['mitigated']:+.3f} |"
        for arm, e in r["arms"].items():
            s += f" {arm[:4]} {e['verdict'][:4]} rho={e['rho']:.4f} blind={100*e['blind_inf']:.1f}% gain={'' if e.get('gain_vs_box') is None else round(100*e['gain_vs_box'],1)} |"
        print(s)
    for a in o["attacks"]:
        print("attack", a.get("target"), a.get("status"), a.get("shift"), a.get("shift_over_stat"), a.get("caught_by_explicit"), a.get("workload_max_res_over_tau"), a.get("explicit_max_res_over_tau"))
def run(raw, tag, **kw):
    with contextlib.redirect_stdout(io.StringIO()):
        o = H.analyse(raw, verbose=False, **kw)
    summarise(o, tag); return o
o0 = run(raw, "as measured")
# mask out logical qubit 1 (physical 90), the qubit the context test flagged
r2 = copy.deepcopy(raw)
drop = 1 << (Q - 1 - 1)
for it in r2["meta"]["plan"]:
    it["terms"] = [[m & ~drop, w] for m, w in it["terms"]]
o1 = run(r2, "masked: Z on physical 81,99,100 (drop 90)")
for u in (2.0, 4.0):
    run(raw, f"full parity, workload model uncertainty x{u}", rel_unc=u)
o3 = run(r2, "masked + workload model unc x4", rel_unc=4.0)
json.dump(dict(masked=o1, masked_unc4=o3), open("reanalysis.json","w"), indent=1, default=float)
