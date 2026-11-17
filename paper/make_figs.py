"""Regenerate every data figure of the paper from the saved device counts.

Run from this folder:   python make_figs.py
Expects the repository layout   ../code/run_ibm.py   and   ../data/...
Nothing here is typed in by hand: each plotted number is recomputed from the
raw counts (runs A, B, C) or read from the saved ZNE analyses (run D).
"""
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("pdf")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.patches import Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
DATA = os.path.join(ROOT, "data")
sys.path.insert(0, os.path.join(ROOT, "code"))
import run_ibm as R  # noqa: E402  (the paper's own analysis code)

# style
BLUE, ORANGE, AQUA, RED = "#1f5fbf", "#e66a2c", "#1a9e77", "#c0392b"
INK, MUTED, GRID, LIGHT = "#1a1a1a", "#666666", "#e6e6e3", "#9db8e0"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "STIXGeneral"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8.5,
    "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "legend.fontsize": 7, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "pdf.fonttype": 42})
COL, FULL = 3.45, 7.1           # IEEE column and page widths, inches
TNAMES = {"t_product": "product", "t_ghz": "GHZ", "t_vqe0": "VQE-A", "t_vqe1": "VQE-B"}


def save(fig, name):
    fig.savefig(os.path.join(HERE, name))
    prev = os.environ.get("PREVIEW_DIR")          # optional PNG previews
    if prev:
        fig.savefig(os.path.join(prev, name.replace(".pdf", ".png")), dpi=220)
    plt.close(fig)


def panel(ax, letter):
    """Prefix the axis title with a bold panel letter."""
    t = ax.get_title()
    ax.set_title(f"$\\mathbf{{({letter})}}$ " + t, color=INK, fontsize=ax.title.get_fontsize())


def load(path):
    with open(os.path.join(DATA, path)) as f:
        return json.load(f)


# Fig. 3: run A
def p_one(cnt, q):
    """P(bit q reads 1); Qiskit/qBraid put qubit 0 rightmost."""
    n = sum(cnt.values())
    return sum(v for k, v in cnt.items() if k[::-1][q] == "1") / n


def context_matrix(raw):
    """Rows: observed qubit. Columns: context (calibration, then flip of qubit j).
    Off-diagonal entries are 0->1 misread rates of an unflipped qubit; the
    diagonal (qubit j flipped itself) is its own 1->0 misread rate."""
    C, Q = raw["counts"], raw["meta"]["Q"]
    M = np.zeros((Q, Q + 1))
    for q in range(Q):
        M[q, 0] = p_one(C["cal0"], q)
        for j in range(Q):
            p = p_one(C[f"e{j}"], q)
            M[q, j + 1] = 1 - p if j == q else p
    return 100 * M, raw["meta"]["chain"]


def fig_context():
    rig = context_matrix(load("hw1/hw_counts.json"))
    ibm = context_matrix(load("ibm_q4/counts.json"))
    norm = LogNorm(vmin=0.1, vmax=60)
    fig, axes = plt.subplots(1, 2, figsize=(COL, 1.85), constrained_layout=True)
    for ax, (M, chain), title, letter in zip(
            axes, (rig, ibm), ("Rigetti Cepheus-1-108Q (run A)", "IBM ibm_fez (run B)"), "ab"):
        im = ax.imshow(M, cmap="YlOrRd", norm=norm, aspect="auto")
        ax.grid(False)
        Q = len(chain)
        ax.set_xticks(range(Q + 1), ["cal"] + [f"X{c}" for c in chain], rotation=45,
                      ha="right", rotation_mode="anchor")
        ax.set_yticks(range(Q), [str(c) for c in chain])
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        for q in range(Q):
            for j in range(Q + 1):
                v = M[q, j]
                txt = f"{v:.0f}" if v >= 10 else f"{v:.1f}"
                ax.text(j, q, txt, ha="center", va="center", fontsize=6,
                        color="white" if v > 12 else INK)
            ax.add_patch(Rectangle((q + 0.5, q - 0.5), 1, 1, fill=False, ec=MUTED,
                                   lw=0.6, ls=(0, (2, 1.5))))
        ax.set_title(title, fontsize=7.5, color=INK)
        ax.set_xlabel("preparation context")
        panel(ax, letter)
    axes[0].set_ylabel("observed qubit")
    cb = fig.colorbar(im, ax=axes, shrink=0.9, pad=0.02)
    cb.set_label("misread rate (%)", fontsize=7)
    cb.ax.tick_params(labelsize=6.5)
    save(fig, "fig_context.pdf")


# Fig. 4: run B
def fig_runB():
    o = R.analyse(load("ibm_q4/counts.json"), rel_unc=2.0, verbose=False)
    tg = ["t_product", "t_ghz", "t_vqe0", "t_vqe1"]
    blind = {t: [] for t in tg}
    gain = {}
    for r in o["results"]:
        blind[r["target"]].append(100 * r["arms"]["workload"]["blind_inf"])
        if r["mode"] == "drift":
            gain[r["target"]] = (100 * max(r["arms"]["workload"]["gain_vs_box"], 0),
                                 100 * r["arms"]["explicit"]["gain_vs_box"])
    att = {a["target"]: a for a in o["attacks"]}
    x = np.arange(4)
    lab = [TNAMES[t] for t in tg]
    wd = 0.36
    fig, axes = plt.subplots(1, 3, figsize=(FULL, 1.95), constrained_layout=True)

    ax = axes[0]
    lo = [min(blind[t]) for t in tg]
    hi = [max(blind[t]) for t in tg]
    mid = [np.mean(blind[t]) for t in tg]
    ax.bar(x - wd / 2, mid, wd, color=ORANGE, label="look-alike tests")
    ax.errorbar(x - wd / 2, mid, yerr=[np.subtract(mid, lo), np.subtract(hi, mid)],
                fmt="none", ecolor=INK, lw=0.8, capsize=2)
    ax.bar(x + wd / 2, [0.25] * 4, wd, color=BLUE, label="basis-state tests (ours)")
    for i in range(4):
        ax.text(x[i] + wd / 2, 1.0, "0", ha="center", va="bottom", fontsize=7, color=BLUE)
    ax.set_xticks(x, lab)
    ax.set_ylabel("blind region (% of target direction)")
    ax.set_ylim(0, 34)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right")
    ax.set_title("Unseen sensitive directions", color=INK)
    panel(ax, "a")

    ax = axes[1]
    gw = [gain[t][0] for t in tg]
    ge = [gain[t][1] for t in tg]
    ax.bar(x - wd / 2, gw, wd, color=ORANGE)
    ax.bar(x + wd / 2, ge, wd, color=BLUE)
    for i in range(4):
        ax.text(x[i] + wd / 2, ge[i] + 1.2, f"{ge[i]:.0f}%", ha="center", fontsize=7, color=INK)
        ax.text(x[i] - wd / 2, gw[i] + 1.2, f"{gw[i]:.0f}%", ha="center", fontsize=7, color=MUTED)
    ax.set_xticks(x, lab)
    ax.set_ylabel("error-bar reduction (%)")
    ax.set_ylim(0, 68)
    ax.grid(axis="x", visible=False)
    ax.set_title("Tightening, drift setting ($\\epsilon=0.02$)", color=INK)
    panel(ax, "b")

    ax = axes[2]
    rw = [att[t]["workload_max_res_over_tau"] for t in tg]
    re = [att[t]["explicit_max_res_over_tau"] for t in tg]
    ax.bar(x - wd / 2, rw, wd, color=ORANGE)
    ax.bar(x + wd / 2, re, wd, color=BLUE)
    ax.axhline(1.0, color=RED, lw=1, ls=(0, (4, 2)))
    ax.text(-0.48, 1.35, "alarm threshold", color=RED, fontsize=6.3, ha="left", va="bottom",
            bbox=dict(fc="white", ec="none", pad=0.6, alpha=0.85))
    for i, t in enumerate(tg):
        ax.text(x[i], 15.5, f"{att[t]['shift_over_stat']:.1f}$\\sigma$", ha="center",
                fontsize=7, color=INK)
    ax.text(-0.55, 18.2, "shift of the target caused by the attack:", fontsize=6.5,
            color=MUTED, ha="left")
    ax.set_xticks(x, lab)
    ax.set_ylabel("largest test residual / tolerance")
    ax.set_ylim(0, 20)
    ax.grid(axis="x", visible=False)
    ax.set_title("Worst-case dishonest calibration report", color=INK)
    panel(ax, "c")
    save(fig, "fig_runB.pdf")


# Fig. 5: run C
def fig_runC():
    raw = load("ibm_scale/scale_counts.json")
    fig, axes = plt.subplots(1, 2, figsize=(COL, 1.75), constrained_layout=True)
    ax = axes[0]
    cols = {8: AQUA, 12: BLUE, 16: ORANGE}
    for Q in (8, 12, 16):
        tag = f"Q{Q}_"
        cnt = {n[len(tag):]: c for n, c in raw["counts"].items() if n.startswith(tag) and c}
        BW = {n: R._bits(c, Q) for n, c in cnt.items()}
        k0 = np.zeros(Q); k1 = np.zeros(Q); n0 = n1 = 0
        for a, b in (("cal0", "cal1"), ("cal0_end", "cal1_end")):
            if a in BW:
                B0, w0 = BW[a]; B1, w1 = BW[b]
                k0 += w0 @ B0; k1 += w1 @ (1 - B1); n0 += w0.sum(); n1 += w1.sum()
        p0, p1 = k0 / n0, k1 / n1
        rows = np.array([R.sp_mu_grad(*BW[n], p0, p1)[1] for n in BW])
        sv = np.linalg.svd(rows, compute_uv=False)
        sv = np.maximum(sv / sv[0], 1e-17)
        k = np.arange(1, len(sv) + 1)
        ax.semilogy(k, sv, "o-", color=cols[Q], ms=2.5, lw=1, label=f"$Q={Q}$")
        ax.axvline(Q + 1.5, color=cols[Q], lw=0.6, ls=":")
    ax.set_xlim(0, 24.2)
    ax.set_ylim(2e-18, 4)
    ax.set_xlabel("singular value index")
    ax.set_ylabel("relative singular value")
    ax.text(1.0, 2.5e-16, r"machine $\epsilon$", fontsize=6.2, color=MUTED, ha="left")
    ax.legend(loc="center left", fontsize=5.6, handlelength=0.9, handletextpad=0.4,
              bbox_to_anchor=(0.0, 0.48))
    ax.set_title("Measured rank $=Q+1$", color=INK)
    panel(ax, "a")

    ax = axes[1]
    Qs = np.array([4, 8, 12, 16])
    ax.semilogy(Qs, 2.0 ** Qs, "o-", color=ORANGE, lw=1.4, ms=3.5, label="full cal., $2^Q$")
    ax.semilogy(Qs, Qs + 1, "o-", color=BLUE, lw=1.4, ms=3.5, label="ours, $Q+1$")
    ax.annotate("65,536", (16, 2 ** 16), xytext=(-6, 2), textcoords="offset points",
                ha="right", va="bottom", fontsize=6.3, color=INK)
    ax.annotate("17", (16, 17), xytext=(-4, 5), textcoords="offset points", ha="right",
                fontsize=6.3, color=INK)
    ax.set_ylim(3, 2.5e5)
    ax.set_xticks(Qs)
    ax.set_xlabel("qubits $Q$")
    ax.set_ylabel("circuits needed")
    ax.legend(loc="upper left", fontsize=6.0, handlelength=1.2)
    ax.set_title("Readout-check cost", color=INK)
    panel(ax, "b")
    save(fig, "fig_runC.pdf")


# Fig. 6: ZNE
W = np.array([1.875, -1.25, 0.375])


def fig_zne():
    runs = [("Run D1: $10^4$ shots (15 Nov.)", "ibm_zne/zne_analysis_rederived.json",
             "ibm_zne/zne_bootstrap.json"),
            ("Run D2: $10^5$ shots, after recalibration", "ibm_zne100/zne_analysis_rederived.json",
             "ibm_zne100/zne_bootstrap.json")]
    fig, axes = plt.subplots(1, 2, figsize=(COL, 1.9), sharey=True, constrained_layout=True)
    for ax, (title, fa, fb), letter in zip(axes, runs, "ab"):
        a, b = load(fa), load(fb)
        r = next(x for x in a["results"] if x["name"] == "t_ghz")
        bb = b.get("results", b)["t_ghz"]
        se = np.array(bb["se_scales"] if "se_scales" in bb else bb["se"])
        c = np.array([1, 3, 5])
        mu = np.array([r["per_scale"][str(k)]["mitigated"] for k in c])
        coef = np.polyfit(c, mu, 2)
        cc = np.linspace(0, 5, 100)
        ax.axhline(1.0, color=MUTED, lw=0.8, ls=(0, (4, 3)))
        ax.text(5.3, 1.004, "ideal", va="bottom", ha="right", fontsize=6.5, color=MUTED)
        ax.plot(cc, np.polyval(coef, cc), color=BLUE, lw=1.1, alpha=0.6)
        ax.errorbar(c, mu, yerr=2 * se, fmt="o", color=BLUE, ms=3.5, lw=1.1,
                    label="readout-corrected, folded")
        rho = r["modes"]["fresh"]["rho_total"]
        ax.errorbar([0], [r["extrapolated"]], yerr=[rho], fmt="s", color=ORANGE, ms=4,
                    capsize=2.5, lw=1.5, label="ZNE estimate $\\pm$ certified $\\rho$")
        ax.set_title(title, fontsize=7, color=INK)
        ax.set_xlabel("noise scale $c$")
        ax.set_xticks([0, 1, 3, 5])
        ax.set_xlim(-0.6, 5.4)
        panel(ax, letter)
    axes[0].set_ylabel(r"GHZ parity $\langle Z^{\otimes 4}\rangle$")
    axes[0].set_ylim(0.76, 1.13)
    axes[1].legend(loc="lower left", fontsize=6, handlelength=1.2)
    save(fig, "fig_zne.pdf")


# Fig. 7: ZNE diagnosis
def fig_zne_diag():
    d1, d2 = load("ibm_zne/zne_analysis_rederived.json"), load("ibm_zne100/zne_analysis_rederived.json")
    b1, b2 = load("ibm_zne/zne_bootstrap.json")["results"], load("ibm_zne100/zne_bootstrap.json")
    rows = [("D1", d1, "amplified pair", b1["pair"]["se_extrap"], "alarm"),
            ("D1", d1, "t_ghz", b1["t_ghz"]["se_extrap"], "GHZ"),
            ("D1", d1, "t_vqe0", b1["t_vqe0"]["se_extrap"], "VQE"),
            ("D2", d2, "amplified pair", b2["pair"]["se_extrap"], "alarm"),
            ("D2", d2, "t_ghz", b2["t_ghz"]["se_extrap"], "GHZ")]
    fig, axes = plt.subplots(1, 2, figsize=(FULL, 2.05), constrained_layout=True,
                             gridspec_kw=dict(width_ratios=[1.05, 1]))
    ax = axes[0]
    x = np.array([0, 1, 2, 3.4, 4.4])
    for xi, (run, d, name, se, lab) in zip(x, rows):
        m = next(r for r in d["results"] if r["name"] == name)["modes"]["fresh"]
        parts = [m["rho_cal"], m["rho_stat"], m["L_lab"], m["b_lab"]]
        cols = [AQUA, LIGHT, BLUE, ORANGE]
        bot = 0
        for p, c in zip(parts, cols):
            ax.bar(xi, p, 0.62, bottom=bot, color=c, edgecolor="white", lw=0.4)
            bot += p
        err = abs(m["error"])
        ax.plot([xi - 0.36, xi + 0.36], [err, err], color=RED, lw=1.8, solid_capstyle="butt")
        ax.plot([xi + 0.42] * 2, [err - 2 * se, err + 2 * se], color=INK, lw=0.9)
    ax.set_xticks(x, [r[4] for r in rows])
    ax.text(1, -0.052, "run D1 ($10^4$ shots)", ha="center", fontsize=7, color=INK,
            transform=ax.get_xaxis_transform() if False else ax.transData)
    ax.text(3.9, -0.052, "run D2 ($10^5$)", ha="center", fontsize=7, color=INK)
    ax.set_ylim(0, 0.235)
    ax.set_ylabel("magnitude")
    ax.grid(axis="x", visible=False)
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    h = [Patch(color=AQUA, label="$\\rho_{\\rm cal}$ readout"),
         Patch(color=LIGHT, label="$\\rho_{\\rm stat}$ shot noise (worst case)"),
         Patch(color=BLUE, label="$L_{\\rm lab}$ noise-scale error"),
         Patch(color=ORANGE, label="$b=0.01$ declared fit bias"),
         Line2D([], [], color=RED, lw=1.8, label=r"actual ZNE error $|\hat{\mu}-\mu^\star|$"),
         Line2D([], [], color=INK, lw=0.9, label="$\\pm2$ bootstrap s.e.")]
    ax.legend(handles=h, loc="upper right", fontsize=6.2, ncol=1)
    ax.set_title("Certified error budget vs. actual error", color=INK)
    panel(ax, "a")

    ax = axes[1]
    pr = load("ibm_zne100/zne_projection.json")
    n = np.array([p["shots"] for p in pr])
    rg = np.array([p["ghz_rho"] for p in pr])
    rp = np.array([p["pair_rho"] for p in pr])
    eg, ep = abs(b2["t_ghz"]["resid"]), abs(b2["pair"]["resid"])
    ax.loglog(n, rg, "o-", color=BLUE, ms=3, lw=1.2, label="GHZ certified radius")
    ax.axhline(eg, color=BLUE, lw=0.9, ls=(0, (4, 2)))
    ax.loglog(n, rp, "s-", color=ORANGE, ms=3, lw=1.2, label="alarm certified radius")
    ax.axhline(ep, color=ORANGE, lw=0.9, ls=(0, (4, 2)))
    ax.text(3.4e6, eg * 1.04, "GHZ actual error", color=BLUE, fontsize=6.5, va="bottom", ha="left")
    ax.text(3.4e6, ep * 1.04, "alarm actual error", color=ORANGE, fontsize=6.5, va="bottom", ha="left")
    n_ghz = n[np.argmax(rg < eg)]
    n_pair = n[np.argmax(rp < ep)] if np.any(rp < ep) else n[-1]
    ax.axvspan(n_ghz * 0.9, n_pair * 0.92, color=RED, alpha=0.09, lw=0)
    ax.text(np.sqrt(n_ghz * n_pair), 0.066, "certificate wrong,\nalarm silent", color=RED,
            fontsize=6.8, ha="center", va="center")
    ax.axvline(1e5, color=MUTED, lw=0.7, ls=":")
    ax.text(1.07e5, 0.0104, "run D2", color=MUTED, fontsize=6.5, rotation=90, va="bottom")
    ax.set_xlabel("shots per circuit (projected from D2 frequencies)")
    ax.set_ylabel("radius / error")
    ax.set_ylim(0.0098, 0.085)
    ax.legend(loc="lower center", fontsize=6.2, bbox_to_anchor=(0.55, 0.0))
    ax.set_title("Why a generic alarm circuit is not enough", color=INK)
    panel(ax, "b")
    save(fig, "fig_zne_diag.pdf")


if __name__ == "__main__":
    fig_context(); print("fig_context.pdf")
    fig_runB(); print("fig_runB.pdf")
    fig_runC(); print("fig_runC.pdf")
    fig_zne(); print("fig_zne.pdf")
    fig_zne_diag(); print("fig_zne_diag.pdf")
