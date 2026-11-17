"""
run_hardware.py  --  Q-MINT-W hardware run on qBraid, readout mode. ONE FILE.

Quick use: edit the CONFIG block (search for "EDIT THIS BLOCK") and run
    python run_hardware.py
Or use subcommands directly:  python run_hardware.py screen --live ...

One file. Needs numpy and scipy for the analysis, qbraid for submitting, and
qiskit + qiskit-aer only for the local rehearsal. Run  python qmintw_hw.py -h

What the run measures
---------------------
The visibility theorem says that only a (Q+1)-dimensional slice of the 2Q
readout-rate perturbations can move a parity-type value, and that Q+1 basis
states (|0..0> and the Q single flips) see all of that slice. Workload-matched
witnesses do not. This run checks that on a real device, in three arms that
share one target, one calibration and one shot budget:

    none      no witnesses (the certificate is the box bound)
    workload  Q+1 near-Clifford VQE witnesses, the construction we used first
    explicit  |0..0> and the Q single-flip states, the derived construction

Everything is read out in one submission set, raw counts are saved before any
analysis, and the analysis runs offline from the saved file as often as needed.

Two calibration settings are analysed from the same data, at no extra cost:

    fresh     the service uses rates measured by the |0..0>/|1..1> circuits in
              this run (bracketed by a second pair at the end to cover drift)
    declared  the service uses the device's published readout error and
              declares a drift box around it; only the witnesses can pin it

Safety for a paid run
---------------------
  * plan and run are DRY by default. Nothing is sent without --live.
  * smoke first: two circuits, about one dollar, to confirm that the qubits we
    ask for are the qubits that run, and which bit is which in the counts.
    Each job on qBraid is compiled separately, so a circuit can land on other
    physical qubits than its calibration did. That would make the certificate
    about the wrong qubits with no error raised, so the run pins the qubits and
    the analysis checks the compiled program of every job.
  * job ids are written to disk the moment they exist, so a dropped session
    loses nothing:  python qmintw_hw.py fetch --jobs <file>
  * tolerance: tau = nu*sqrt(2 ln(2K/beta)/n) for Hoeffding (range 2*nu). The
    old tau_eta_with_bias in qmintw.py was a factor 2 too small. The default
    here is the empirical-Bernstein bound, which is valid and usually tighter.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
from datetime import datetime, timezone
from fractions import Fraction
from itertools import product as iproduct
from pathlib import Path

import numpy as np

VERSION = "1.0"

# USD per task and per shot. Amazon Braket list prices as of September 2026;
# qBraid bills 100 credits per dollar. Check the qBraid device page before a
# large run; the script also prints a price from the device profile if qBraid
# exposes one.
PRICES = {
    "aws:rigetti:qpu:cepheus-1-108q": (0.30, 0.000425),
    "aws:iqm:qpu:garnet": (0.30, 0.00145),
    "aws:iqm:qpu:emerald": (0.30, 0.0016),
    "aws:aqt:qpu:ibex-q1": (0.30, 0.0235),
    "aws:ionq:qpu:forte-1": (0.30, 0.08),
}


# small quantum sim
_I2 = np.eye(2, dtype=complex)
_X = np.array([[0, 1], [1, 0]], dtype=complex)
_Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
_Z = np.array([[1, 0], [0, -1]], dtype=complex)
_H = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
_PAULI = [_I2, _X, _Y, _Z]


def _rx(t):
    c, s = np.cos(t / 2), np.sin(t / 2)
    return np.array([[c, -1j * s], [-1j * s, c]])


def _ry(t):
    c, s = np.cos(t / 2), np.sin(t / 2)
    return np.array([[c, -s], [s, c]], dtype=complex)


def _rz(t):
    return np.diag([np.exp(-0.5j * t), np.exp(0.5j * t)])


_CX = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)
_CZ = np.diag([1, 1, 1, -1]).astype(complex)


def gate_matrix(name, param=None):
    if name == "x": return _X
    if name == "y": return _Y
    if name == "z": return _Z
    if name == "h": return _H
    if name == "id": return _I2
    if name == "rx": return _rx(param)
    if name == "ry": return _ry(param)
    if name == "rz": return _rz(param)
    if name == "cx": return _CX
    if name == "cz": return _CZ
    raise ValueError(f"unknown gate {name}")


def _apply(psi, U, qs):
    """Apply U to axes qs of a (2,)*Q tensor (axis q is qubit q, big-endian)."""
    k = len(qs)
    Ut = U.reshape((2,) * (2 * k))
    out = np.tensordot(Ut, psi, axes=(list(range(k, 2 * k)), list(qs)))
    return np.moveaxis(out, list(range(k)), list(qs))


def ideal_probs(spec):
    """Noiseless output distribution, big-endian (qubit 0 most significant)."""
    Q = spec["Q"]
    psi = np.zeros((2,) * Q, dtype=complex)
    psi[(0,) * Q] = 1.0
    for g, qs, p in spec["ops"]:
        psi = _apply(psi, gate_matrix(g, p), qs)
    pr = np.abs(psi.reshape(-1)) ** 2
    return pr / pr.sum()


def noisy_probs(spec, e1, e2):
    """Density-matrix prediction under depolarising gate noise.

    e1[q] and e2[(a, b)] are published average gate INFIDELITIES; the
    depolarising probability is p = r d/(d-1), i.e. 2r for one qubit and 4r/3
    for two. Readout is not modelled because it is mitigated."""
    Q = spec["Q"]
    rho = np.zeros((2,) * (2 * Q), dtype=complex)
    rho[(0,) * (2 * Q)] = 1.0

    def unitary(rho, U, qs):
        rho = _apply(rho, U, qs)
        cols = [Q + q for q in qs]
        k = len(qs)
        Uc = U.conj().reshape((2,) * (2 * k))
        out = np.tensordot(Uc, rho, axes=(list(range(k, 2 * k)), cols))
        return np.moveaxis(out, list(range(k)), cols)

    def depol(rho, p, qs):
        if p <= 0:
            return rho
        acc = np.zeros_like(rho)
        for Ps in iproduct(_PAULI, repeat=len(qs)):
            P = Ps[0]
            for M in Ps[1:]:
                P = np.kron(P, M)
            acc += unitary(rho, P, qs)
        return (1 - p) * rho + p * acc / (4 ** len(qs))

    for g, qs, p in spec["ops"]:
        rho = unitary(rho, gate_matrix(g, p), qs)
        if len(qs) == 1:
            rho = depol(rho, min(1.0, 2.0 * e1.get(qs[0], 0.0)), qs)
        else:
            key = tuple(sorted(qs))
            rho = depol(rho, min(1.0, 4.0 / 3.0 * e2.get(key, 0.0)), qs)
    d = 2 ** Q
    pr = np.real(np.diag(rho.reshape(d, d)))
    pr = np.clip(pr, 0, None)
    return pr / pr.sum()


def mask_value(probs, mask, Q):
    signs = np.array([(-1.0) ** bin(b & mask).count("1") for b in range(2 ** Q)])
    return float(signs @ probs)


def term_value(probs, terms, Q):
    return float(sum(w * mask_value(probs, m, Q) for m, w in terms))


def full_mask(Q):
    return (1 << Q) - 1


def qmask(Q, qs):
    """Mask with the given logical qubits set (qubit 0 most significant)."""
    m = 0
    for q in qs:
        m |= 1 << (Q - 1 - q)
    return m


# circuit specs
def spec(name, role, Q, ops, terms, **meta):
    return dict(name=name, role=role, Q=Q,
                ops=[[g, list(qs), (None if p is None else float(p))] for g, qs, p in ops],
                terms=[[int(m), float(w)] for m, w in terms], **meta)


def basis_spec(Q, bits, name, role):
    ops = [("x", (q,), None) for q in range(Q) if bits[q]]
    return spec(name, role, Q, ops, [(full_mask(Q), 1.0)])


def vqe_ops(Q, depth, params):
    p = iter(params)
    ops = []
    for _ in range(depth):
        for q in range(Q):
            ops.append(("ry", (q,), next(p)))
            ops.append(("rz", (q,), next(p)))
        for q in range(Q - 1):
            ops.append(("cx", (q, q + 1), None))
    for q in range(Q):
        ops.append(("ry", (q,), next(p)))
        ops.append(("rz", (q,), next(p)))
    return ops


def _snap(ops, bits):
    it = iter(bits)
    out = []
    for g, qs, p in ops:
        if g in ("rx", "ry", "rz"):
            n = int(np.floor(p / (np.pi / 2))) + int(next(it))
            out.append((g, qs, n * np.pi / 2))
        else:
            out.append((g, qs, p))
    return out


def stabilizer_witness_ops(ops, Q, rng, tries=400):
    """Near-Clifford copy of a workload circuit whose parity is +-1 (the
    stabilizer-selected construction used in the paper)."""
    nrot = sum(1 for g, _, _ in ops if g in ("rx", "ry", "rz"))
    best, bestv = None, -1.0
    for _ in range(tries):
        w = _snap(ops, rng.integers(0, 2, nrot))
        v = abs(mask_value(ideal_probs(dict(Q=Q, ops=[[g, list(q), p] for g, q, p in w])),
                           full_mask(Q), Q))
        if v > bestv:
            best, bestv = w, v
        if bestv > 1 - 1e-9:
            break
    return best, bestv


_H_NATIVE = [("rz", None, np.pi / 2), ("rx", None, np.pi / 2), ("rz", None, np.pi / 2)]


def native_ops(ops):
    """Rewrite h and cx into the rx/rz/cz set a verbatim box needs
    (H = RZ(pi/2) RX(pi/2) RZ(pi/2) up to phase; CX = (I x H) CZ (I x H))."""
    out = []
    def h(q):
        return [(g, (q,), p) for g, _, p in _H_NATIVE]
    for g, qs, p in ops:
        qs = tuple(qs)
        if g == "h":
            out += h(qs[0])
        elif g == "cx":
            out += h(qs[1]) + [("cz", qs, None)] + h(qs[1])
        elif g == "x":
            out += [("rx", qs, np.pi / 2), ("rx", qs, np.pi / 2)]
        elif g in ("rx", "rz", "cz"):
            out.append((g, qs, p))
        else:
            raise ValueError(f"no native form for {g}")
    return out


def fold_items(Q, methods=("plain",)):
    """Noise-amplification probes. All are ideally H(0) CX(0,1), <Z0 Z1> = +1.
      plain     CX repeated 1,3,5 times (cancelled by an optimising compiler)
      barrier   CX x5 with a barrier between repeats
      verbatim  CX x1 and x5 in native gates inside a Braket verbatim box
      relay     CX(0,1) then B^(2m), B = CX01 CX12 CX01 CX12 = CX(0,2), so B^2 = I;
                the identity spans three qubits, out of reach of 2-qubit compression"""
    out = []
    zz = [(qmask(Q, (0, 1)), 1.0)]
    base = [("h", (0,), None)]
    for meth in methods:
        if meth == "plain":
            for reps in (1, 3, 5):
                out.append(spec(f"fold{reps}", "fold", Q, base + [("cx", (0, 1), None)] * reps,
                                zz, reps=reps, method="plain", n2q=reps))
        elif meth == "barrier":
            out.append(spec("fold_barrier5", "fold", Q, base + [("cx", (0, 1), None)] * 5, zz,
                            reps=5, method="barrier", n2q=5, barrier=True))
        elif meth == "verbatim":
            for reps in (1, 5):
                ops = native_ops(base + [("cx", (0, 1), None)] * reps)
                out.append(spec(f"fold_verbatim{reps}", "fold", Q, ops, zz, reps=reps,
                                method="verbatim", n2q=reps, verbatim=True))
        elif meth == "relay" and Q >= 3:
            B = [("cx", (0, 1), None), ("cx", (1, 2), None)] * 2
            for m in (1, 2):
                ops = base + [("cx", (0, 1), None)] + B * (2 * m)
                out.append(spec(f"fold_relay{m}", "fold", Q, ops, zz, reps=1 + 8 * m,
                                method="relay", n2q=1 + 8 * m))
    return out


def build_plan(Q, seed=7, targets=("product", "ghz", "vqe", "vqe"),
               fold_probe=True, end_cal=True, depth=2):
    """Every circuit in the run, in submission order."""
    rng = np.random.default_rng(seed)
    items = []
    F = full_mask(Q)
    items.append(basis_spec(Q, [0] * Q, "cal0", "cal"))
    items.append(basis_spec(Q, [1] * Q, "cal1", "cal"))

    # explicit family: |0..0> and the Q single flips (these are also the bit
    # order probe, so they are always in the run)
    items.append(basis_spec(Q, [0] * Q, "b0", "explicit"))
    for q in range(Q):
        bits = [0] * Q
        bits[q] = 1
        items.append(basis_spec(Q, bits, f"e{q}", "explicit"))

    # targets
    nv = 0
    for kind in targets:
        if kind == "product":
            th = np.arccos(rng.uniform(0.75, 0.95, Q))
            ops = [("ry", (q,), th[q]) for q in range(Q)]
            items.append(spec("t_product", "target", Q, ops, [(F, 1.0)],
                              no_entangler=True))
        elif kind == "ghz":
            ops = [("h", (0,), None)] + [("cx", (q, q + 1), None) for q in range(Q - 1)]
            if Q % 2 == 0:
                terms = [(F, 1.0)]
            else:      # parity of an odd GHZ state is exactly zero
                terms = [(qmask(Q, (q, q + 1)), 1.0) for q in range(Q - 1)]
            items.append(spec("t_ghz", "target", Q, ops, terms))
        elif kind == "vqe":
            for _ in range(200):
                params = rng.uniform(0, 2 * np.pi, 2 * Q * (depth + 1))
                ops = vqe_ops(Q, depth, params)
                v = mask_value(ideal_probs(dict(Q=Q, ops=[[g, list(q), p] for g, q, p in ops])), F, Q)
                if abs(v) >= 0.2:
                    break
            items.append(spec(f"t_vqe{nv}", "target", Q, ops, [(F, 1.0)]))
            nv += 1
        elif kind == "qaoa":
            g_, b_ = rng.uniform(0.2, 1.2), rng.uniform(0.2, 1.2)
            ops = [("h", (q,), None) for q in range(Q)]
            for q in range(Q - 1):
                ops += [("cx", (q, q + 1), None), ("rz", (q + 1,), 2 * g_),
                        ("cx", (q, q + 1), None)]
            ops += [("rx", (q,), 2 * b_) for q in range(Q)]
            terms = [(qmask(Q, (q, q + 1)), 1.0) for q in range(Q - 1)]
            items.append(spec("t_qaoa", "target", Q, ops, terms))
        else:
            raise ValueError(f"unknown target kind {kind}")

    # workload-matched witnesses: Q+1 stabilizer-selected VQE snaps
    for j in range(Q + 1):
        params = rng.uniform(0, 2 * np.pi, 2 * Q * (depth + 1))
        w_ops, absP = stabilizer_witness_ops(vqe_ops(Q, depth, params), Q, rng)
        items.append(spec(f"w{j}", "workload", Q, w_ops, [(F, 1.0)], absP=absP))

    if fold_probe:
        for reps in (1, 3, 5):
            ops = [("h", (0,), None)] + [("cx", (0, 1), None)] * reps
            items.append(spec(f"fold{reps}", "fold", Q, ops,
                              [(qmask(Q, (0, 1)), 1.0)], reps=reps))
    if end_cal:
        items.append(basis_spec(Q, [0] * Q, "cal0_end", "cal"))
        items.append(basis_spec(Q, [1] * Q, "cal1_end", "cal"))
    return items


# encoding
def _angle(p):
    """Exact multiples of pi/2 are written symbolically (native rx on some
    devices accepts only those values); everything else as a decimal."""
    k = p / (np.pi / 2)
    if abs(k - round(k)) < 1e-9:
        k = int(round(k))
        return "0" if k == 0 else f"{k}*pi/2"
    return f"{p:.12f}"


def to_qasm3(sp, chain, style="virtual"):
    """OpenQASM 3 with logical qubit q placed on physical qubit chain[q] and
    measured into c[q]. qBraid reports c[0] as the RIGHTMOST bit."""
    Q = sp["Q"]
    if style == "logical":
        chain = list(range(Q))
    if style == "physical":
        ref = lambda q: f"${chain[q]}"
        head = ["OPENQASM 3.0;", 'include "stdgates.inc";', f"bit[{Q}] c;"]
    else:
        n = max(chain) + 1
        ref = lambda q: f"q[{chain[q]}]"
        head = ["OPENQASM 3.0;", 'include "stdgates.inc";', f"qubit[{n}] q;", f"bit[{Q}] c;"]
    if sp.get("verbatim"):
        # Braket verbatim boxes need physical qubits and native gates only
        ref = lambda q: f"${chain[q]}"
        head = ["OPENQASM 3.0;", f"bit[{Q}] c;"]
    body = []
    prev = None
    for g, qs, p in sp["ops"]:
        args = ", ".join(ref(q) for q in qs)
        if sp.get("barrier") and g == "cx" and prev == "cx":
            body.append(f"barrier {args};")
        body.append(f"{g}({_angle(p)}) {args};" if p is not None else f"{g} {args};")
        prev = g
    if sp.get("verbatim"):
        body = ["#pragma braket verbatim", "box{"] + ["  " + b for b in body] + ["}"]
    meas = [f"c[{q}] = measure {ref(q)};" for q in range(Q)]
    return "\n".join(head + body + meas) + "\n"


def runtime_options_for(device_id, style):
    if style == "logical":
        return {}
    if device_id.startswith("aws:") and ":qpu:" in device_id:
        return {"disable_qubit_rewiring": True}
    if device_id.startswith("rigetti:"):
        return {"initial_rewiring": "NAIVE"}
    return {}


# readout math
def v_pair(p0, p1):
    """Per-qubit mitigation row for Z: v = (1,-1) A_q^{-1}."""
    D = 1.0 - p0 - p1
    return np.array([(1 - p1 + p0) / D, -(1 - p0 + p1) / D])


def dv_pair(p0, p1):
    """d v / d p0 and d v / d p1 (closed form, checked against differences)."""
    D = 1.0 - p0 - p1
    d0 = np.array([2 - 2 * p1, -2 * p1]) / D ** 2
    d1 = np.array([2 * p0, -(2 - 2 * p0)]) / D ** 2
    return d0, d1


def mitigated(counts, mask, p0, p1, Q):
    """Readout-mitigated <Z_mask> from a big-endian count vector."""
    T = np.asarray(counts, float).reshape((2,) * Q)
    T = T / T.sum()
    for q in range(Q):
        if (mask >> (Q - 1 - q)) & 1:
            T = np.tensordot(v_pair(p0[q], p1[q]), T, axes=([0], [0]))
        else:
            T = T.sum(axis=0)
    return float(T)


def gradient(counts, mask, p0, p1, Q):
    """d mu / d (p0_0, p1_0, p0_1, p1_1, ...)."""
    P = np.asarray(counts, float).reshape((2,) * Q)
    P = P / P.sum()
    g = np.zeros(2 * Q)
    for q in range(Q):
        if not (mask >> (Q - 1 - q)) & 1:
            continue
        for which in (0, 1):
            T = P
            for r in range(Q):
                if (mask >> (Q - 1 - r)) & 1:
                    vec = dv_pair(p0[r], p1[r])[which] if r == q else v_pair(p0[r], p1[r])
                    T = np.tensordot(vec, T, axes=([0], [0]))
                else:
                    T = T.sum(axis=0)
            g[2 * q + which] = float(T)
    return g


def per_shot_values(mask, p0, p1, Q):
    """v_b for every outcome b (big-endian)."""
    v = np.array([1.0])
    for q in range(Q):
        if (mask >> (Q - 1 - q)) & 1:
            v = np.kron(v, v_pair(p0[q], p1[q]))
        else:
            v = np.kron(v, np.ones(2))
    return v


def _corners(lo, hi, qs):
    """All corner rate vectors over the box, varying only the qubits in qs."""
    choices = []
    for q in qs:
        choices.append([(a, b) for a in (lo[2 * q], hi[2 * q])
                        for b in (lo[2 * q + 1], hi[2 * q + 1])])
    return iproduct(*choices)


def nu_and_shift(mask, p0, p1, plo, phi, Q):
    """nu = sup over the rate box of max_b |v_b|, and the largest change of any
    v_b between the estimate and a point of the box. Every component of v_q is
    monotone in p0 and p1 on a box with D > 0, and products of fixed-sign
    monotone factors take their extremes at corners, so corners suffice."""
    qs = [q for q in range(Q) if (mask >> (Q - 1 - q)) & 1]
    vhat = per_shot_values(mask, p0, p1, Q)
    nu, shift = float(np.abs(vhat).max()), 0.0
    for corner in _corners(plo, phi, qs):
        pp0, pp1 = np.array(p0, float), np.array(p1, float)
        for q, (a, b) in zip(qs, corner):
            pp0[q], pp1[q] = a, b
        v = per_shot_values(mask, pp0, pp1, Q)
        nu = max(nu, float(np.abs(v).max()))
        shift = max(shift, float(np.abs(v - vhat).max()))
    return nu, shift


def remainder_bound(mask, p0, p1, eps, Q, ngrid=31):
    """Bound on |mu(p - d) - mu(p) + g.d| for all |d_l| <= eps (second-order
    Taylor term with sup norms over the box; the 1.02 covers the grid)."""
    qs = [q for q in range(Q) if (mask >> (Q - 1 - q)) & 1]
    if not qs or eps <= 0:
        return 0.0
    Ms, Mds, Mdds = [], [], []
    hh = 1e-5
    gs = np.linspace(-eps, eps, ngrid)
    for q in qs:
        M = Md = Mdd = 0.0
        for d0 in gs:
            for d1 in gs:
                x0, x1 = p0[q] + d0, p1[q] + d1
                f0 = v_pair(x0, x1)
                M = max(M, np.abs(f0).max())
                for e0, e1 in ((1, 0), (0, 1)):
                    fp = v_pair(x0 + hh * e0, x1 + hh * e1)
                    fm = v_pair(x0 - hh * e0, x1 - hh * e1)
                    Md = max(Md, np.abs((fp - fm) / (2 * hh)).max())
                    Mdd = max(Mdd, np.abs((fp - 2 * f0 + fm) / hh ** 2).max())
        Ms.append(M * 1.02); Mds.append(Md * 1.02); Mdds.append(Mdd * 1.02)
    Ms, Mds, Mdds = map(np.array, (Ms, Mds, Mdds))
    P = float(np.prod(Ms))
    tot = 0.0
    for i in range(len(qs)):
        tot += 2 * Mdds[i] * P / Ms[i]
        for j in range(len(qs)):
            if j != i:
                tot += 4 * Mds[i] * Mds[j] * P / (Ms[i] * Ms[j])
    return float(0.5 * eps ** 2 * tot)


def _d2v(p0, p1):
    """Second derivatives of v: (d2/dp0dp0, d2/dp0dp1, d2/dp1dp1)."""
    D = 1.0 - p0 - p1
    a = np.array([4 * (1 - p1), -4 * p1]) / D ** 3
    b = np.array([2 + 2 * p0 - 2 * p1, -2 + 2 * p0 - 2 * p1]) / D ** 3
    c = np.array([4 * p0, -4 * (1 - p0)]) / D ** 3
    return a, b, c


def _component_box(fn, p0, p1, b0, b1, ngrid=21, margin=0.01):
    """Interval of each component of fn(p0, p1) over the rectangle, from a grid
    plus a 1% margin (the functions are smooth and monotone in each rate
    there, so the grid already hits the extremes at its corners)."""
    vals = np.array([fn(x0, x1) for x0 in np.linspace(p0 - b0, p0 + b0, ngrid)
                     for x1 in np.linspace(p1 - b1, p1 + b1, ngrid)])
    lo, hi = vals.min(axis=0), vals.max(axis=0)
    w = hi - lo
    pad = margin * np.maximum(np.abs(lo), np.abs(hi)) + 1e-12 + 0.0 * w
    return lo - pad, hi + pad


def _vertex_sup(P, factor_boxes, Q):
    """sup over the component boxes of |sum_b P(b) prod_q f_q[b_q]|. The form is
    multilinear in the components, so the sup is attained at a vertex."""
    T = P.reshape((2,) * Q)
    for q in range(Q):
        lo, hi = factor_boxes[q]
        verts = np.array([[a, b] for a in (lo[0], hi[0]) for b in (lo[1], hi[1])])
        if lo[0] == hi[0] and lo[1] == hi[1]:
            verts = verts[:1]
        # qubit q's axis is always the leading one by now; the vertex axis goes last
        T = np.moveaxis(np.tensordot(verts, T, axes=([1], [0])), 0, -1)
    return float(np.abs(T).max())


def remainder_tight(counts, mask, p0, p1, bvec, Q):
    """|mu(p - d) - mu(p) + g.d| <= 1/2 sum_{l,l'} S_ll' b_l b_l', with S_ll' the
    sup over the box of the second derivative FOR THIS DISTRIBUTION. Tighter
    than the distribution-free bound, often by 5x or more."""
    P = np.asarray(counts, float)
    P = P / P.sum()
    qs = [q for q in range(Q) if (mask >> (Q - 1 - q)) & 1]
    if not qs:
        return 0.0
    one = (np.array([1.0, 1.0]), np.array([1.0, 1.0]))
    boxes = {}
    for q in qs:
        b0, b1 = bvec[2 * q], bvec[2 * q + 1]
        boxes[(q, "v")] = _component_box(v_pair, p0[q], p1[q], b0, b1)
        boxes[(q, 0)] = _component_box(lambda x, y: dv_pair(x, y)[0], p0[q], p1[q], b0, b1)
        boxes[(q, 1)] = _component_box(lambda x, y: dv_pair(x, y)[1], p0[q], p1[q], b0, b1)
        for k, (i, j) in enumerate(((0, 0), (0, 1), (1, 1))):
            boxes[(q, "dd", i, j)] = _component_box(lambda x, y, k=k: _d2v(x, y)[k],
                                                    p0[q], p1[q], b0, b1)
    total = 0.0
    coords = [(q, a) for q in qs for a in (0, 1)]
    for (q, a) in coords:
        for (r, c) in coords:
            fb = []
            for t in range(Q):
                if t not in qs:
                    fb.append(one)
                elif t == q and t == r:
                    i, j = sorted((a, c))
                    fb.append(boxes[(t, "dd", i, j)])
                elif t == q:
                    fb.append(boxes[(t, a)])
                elif t == r:
                    fb.append(boxes[(t, c)])
                else:
                    fb.append(boxes[(t, "v")])
            S = _vertex_sup(P, fb, Q)
            total += S * bvec[2 * q + a] * bvec[2 * r + c]
    return 0.5 * total


# statistics bits
def clopper_pearson(k, n, alpha):
    from scipy.stats import beta as B
    lo = 0.0 if k == 0 else float(B.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(B.ppf(1 - alpha / 2, k + 1, n - k))
    return lo, hi


def tolerance(counts, mask, p0, p1, plo, phi, Q, delta, bound="bernstein"):
    """Two-sided deviation bound, at failure probability delta, for the mean of
    the per-shot mitigated values evaluated at the TRUE rates (anywhere in the
    rate box). Hoeffding: range 2 nu. Bernstein: Maurer-Pontil empirical
    Bernstein with the sample std inflated by the largest per-shot shift
    between the estimate and the box."""
    c = np.asarray(counts, float)
    n = c.sum()
    nu, shift = nu_and_shift(mask, p0, p1, plo, phi, Q)
    hoeff = nu * math.sqrt(2 * math.log(2 / delta) / n)
    v = per_shot_values(mask, p0, p1, Q)
    mean = float(c @ v) / n
    var = float(c @ (v - mean) ** 2) / (n - 1)
    s = math.sqrt(var) + math.sqrt(n / (n - 1)) * shift
    L = math.log(4 / delta)
    bern = math.sqrt(2 * s * s * L / n) + 7 * (2 * nu) * L / (3 * (n - 1))
    return (bern if bound == "bernstein" else hoeff), dict(nu=nu, hoeffding=hoeff,
                                                             bernstein=bern)


# the LP
class Infeasible(RuntimeError):
    pass


def build_lp(gT, BT, tau_loc, dlo, dhi, rows):
    """Variables x = (t, d[2Q], rT, u[K], rw[K]).
    objective  t + gT.d + rT ;  witness rows  |obs_j - (u_j + g_j.d + rw_j)| <= tau_j."""
    Q2, K = len(gT), len(rows)
    n = 2 + Q2 + 2 * K
    iT, iD, iR, iU, iW = 0, 1, 1 + Q2, 2 + Q2, 2 + Q2 + K
    c = np.zeros(n)
    c[iT] = 1.0
    c[iD:iD + Q2] = gT
    c[iR] = 1.0
    G, h, B = [], [], np.zeros(n)

    def box(i, lo, hi):
        e = np.zeros(n); e[i] = 1.0
        G.append(e.copy()); h.append(hi)
        G.append(-e); h.append(-lo)
        B[i] = max(abs(lo), abs(hi))

    box(iT, -tau_loc, tau_loc)
    for l in range(Q2):
        box(iD + l, dlo[l], dhi[l])
    box(iR, -BT, BT)
    for j, r in enumerate(rows):
        box(iU + j, -tau_loc, tau_loc)
        box(iW + j, -r["B"], r["B"])
    for j, r in enumerate(rows):
        row = np.zeros(n)
        row[iU + j] = -1.0
        row[iD:iD + Q2] = -np.asarray(r["g"])
        row[iW + j] = -1.0
        G.append(row.copy()); h.append(r["tau"] - r["obs"])
        G.append(-row); h.append(r["tau"] + r["obs"])
    return np.array(G), np.array(h), c, B, iD


def tighten_box(rows, dlo, dhi, tau_loc, remainder_of, iters=6, tol=1e-6):
    """Shrink the rate box to what the witness rows allow, recomputing the
    second-order remainders on the smaller box each time.

    Sound by induction: if the true d is in the current box, every remainder
    bound computed on that box holds at d, so d satisfies the witness rows and
    lies in the feasible set, hence in its bounding box. The final box and
    the remainders computed on it are therefore valid inputs to the LP."""
    from scipy.optimize import linprog
    dlo, dhi = np.array(dlo, float), np.array(dhi, float)
    if not rows:
        return dlo, dhi, 0
    n2 = len(dlo)
    for it in range(iters):
        bvec = np.maximum(np.abs(dlo), np.abs(dhi))
        for r in rows:
            r["B"] = remainder_of(r, bvec)
        # variables: d (n2), slack s_j = u_j + rw_j with |s_j| <= tau_loc + B_j
        K = len(rows)
        A, b = [], []
        for j, r in enumerate(rows):
            row = np.zeros(n2 + K); row[:n2] = r["g"]; row[n2 + j] = 1.0
            A.append(row); b.append(r["obs"] + r["tau"])
            A.append(-row); b.append(r["tau"] - r["obs"])
        bounds = list(zip(dlo, dhi)) + [(-(tau_loc + r["B"]), tau_loc + r["B"]) for r in rows]
        new_lo, new_hi = dlo.copy(), dhi.copy()
        for l in range(n2):
            for sg in (1.0, -1.0):
                cvec = np.zeros(n2 + K); cvec[l] = sg
                res = linprog(cvec, A_ub=np.array(A), b_ub=np.array(b), bounds=bounds,
                              method="highs")
                if res.status == 2:
                    raise Infeasible("witness rows are inconsistent with the declared boxes")
                if res.status != 0:
                    continue
                if sg > 0:
                    new_lo[l] = max(dlo[l], res.x[l])
                else:
                    new_hi[l] = min(dhi[l], res.x[l])
        change = max(np.abs(new_lo - dlo).max(), np.abs(new_hi - dhi).max())
        dlo, dhi = new_lo, new_hi
        if change < tol:
            break
    bvec = np.maximum(np.abs(dlo), np.abs(dhi))
    for r in rows:
        r["B"] = remainder_of(r, bvec)
    return dlo, dhi, it + 1


def certify(G, h, c, B):
    """Float-safe dual certificate rho = lam.h + sum_j B_j |s c_j - (G^T lam)_j|,
    maximised over the sign s. Valid for ANY lam >= 0."""
    from scipy.optimize import linprog
    best = None
    for sg in (1.0, -1.0):
        res = linprog(-sg * c, A_ub=G, b_ub=h, bounds=[(None, None)] * len(c),
                      method="highs")
        if res.status == 2:
            raise Infeasible("witness rows are inconsistent with the declared boxes")
        if res.status != 0:
            raise RuntimeError(res.message)
        lam = np.maximum(-res.ineqlin.marginals, 0.0)
        cert = float(lam @ h + B @ np.abs(sg * c - G.T @ lam))
        if best is None or cert > best[0]:
            best = (cert, lam, sg, res.x)
    return best


def certify_exact(G, h, c, B, lam, sign):
    """Same bound in exact rational arithmetic, rounded outward."""
    F = Fraction
    lamF = [F(float(v)) for v in lam]
    total = sum(l * F(float(x)) for l, x in zip(lamF, h))
    for j in range(G.shape[1]):
        col = G[:, j]
        gtl = sum(F(float(col[i])) * lamF[i] for i in range(len(lamF)) if col[i] != 0.0)
        total += F(float(B[j])) * abs(F(float(sign)) * F(float(c[j])) - gtl)
    return float(np.nextafter(float(total), np.inf))


def shared_influence(A, q, b):
    """sup{q.z : Az = 0, |z_l| <= b_l} <= min_lam sum_l b_l |q_l - (A^T lam)_l|."""
    from scipy.optimize import linprog
    b = np.asarray(b, float)
    if len(A) == 0:
        return float(b @ np.abs(q))
    A = np.asarray(A, float)
    nl, nz = A.shape
    cobj = np.concatenate([np.zeros(nl), b])
    Aub = np.vstack([np.hstack([-A.T, -np.eye(nz)]), np.hstack([A.T, -np.eye(nz)])])
    bub = np.concatenate([-q, q])
    res = linprog(cobj, A_ub=Aub, b_ub=bub,
                  bounds=[(None, None)] * nl + [(0, None)] * nz, method="highs")
    return float(res.fun) if res.status == 0 else float(b @ np.abs(q))


# counts handling
def _clean(key):
    return str(key).replace(" ", "")


def bit_map_from_probe(counts_by_name, Q):
    """Find which character of the count key carries each logical qubit, using
    the single-flip circuits e0..e{Q-1}. Works for any ordering, not only the
    two endiannesses."""
    L = None
    pos = []
    for q in range(Q):
        cnt = counts_by_name.get(f"e{q}")
        if not cnt:
            raise RuntimeError(f"probe circuit e{q} has no counts")
        keys = [_clean(k) for k in cnt]
        L = len(keys[0]) if L is None else L
        n = sum(cnt.values())
        frac = np.zeros(L)
        for k, v in cnt.items():
            k = _clean(k)
            for i, ch in enumerate(k):
                if ch == "1":
                    frac[i] += v
        frac /= n
        j = int(np.argmax(frac))
        if frac[j] < 0.5:
            raise RuntimeError(f"probe e{q}: no bit is 1 in most shots ({frac.round(3)}).")
        pos.append(j)
    if len(set(pos)) != Q:
        raise RuntimeError(f"probe gave a non-injective bit map {pos}")
    documented = [L - 1 - q for q in range(Q)]
    return pos, L, pos == documented


def to_logical(cnt, pos, Q):
    arr = np.zeros(2 ** Q)
    for k, v in cnt.items():
        k = _clean(k)
        b = 0
        for q in range(Q):
            if k[pos[q]] == "1":
                b |= 1 << (Q - 1 - q)
        arr[b] += v
    return arr


def rates_from_cal(c0, c1, Q):
    """Counts of read-1 on |0..0> and read-0 on |1..1>, per qubit."""
    k0, k1 = np.zeros(Q), np.zeros(Q)
    for b in range(2 ** Q):
        for q in range(Q):
            bit = (b >> (Q - 1 - q)) & 1
            if bit == 1:
                k0[q] += c0[b]
            else:
                k1[q] += c1[b]
    return k0, c0.sum(), k1, c1.sum()


# compiled programs
def parse_compiled(fmt, text):
    """Physical qubits and two-qubit gate count from a compiled program."""
    if text is None:
        return None
    text = str(text)
    phys = sorted({int(x) for x in re.findall(r"\$(\d+)", text)})
    twoq = 0
    if not phys and (fmt or "").lower().startswith("quil"):
        qs = set()
        for line in text.splitlines():
            line = re.sub(r"\(.*?\)", "", line.strip())
            if not line or line.startswith(("DECLARE", "PRAGMA", "#", "HALT")):
                continue
            toks = line.split()
            ints = [int(t) for t in toks[1:] if t.isdigit()]
            qs.update(ints)
            if len(ints) == 2 and toks[0].upper() in ("CZ", "CNOT", "ISWAP", "XY", "CPHASE"):
                twoq += 1
        phys = sorted(qs)
    else:
        for line in text.splitlines():
            l = line.strip().lower()
            if re.match(r"^(cz|cx|cnot|iswap|xy|ecr|cphaseshift)\b", l):
                twoq += 1
    return dict(physical=phys, twoq=twoq)


# analysis
def _rows_for(witnesses, terms_masks, p0, p1, plo, phi, Q, delta, bound, models):
    rows = []
    for w in witnesses:
        for m in terms_masks:
            mu = mitigated(w["counts"], m, p0, p1, Q)
            ref, mtol = models[(w["name"], m)]
            tau, info = tolerance(w["counts"], m, p0, p1, plo, phi, Q, delta, bound)
            rows.append(dict(name=w["name"], mask=m, obs=mu - ref, ref=ref, mu=mu,
                             g=gradient(w["counts"], m, p0, p1, Q),
                             tau=tau + mtol, tau_stat=tau, tau_model=mtol,
                             nu=info["nu"]))
    return rows


def apply_readout(probs, p0, p1, Q):
    """Expected read-out distribution of a big-endian state distribution."""
    T = np.asarray(probs, float).reshape((2,) * Q)
    for q in range(Q):
        A = np.array([[1 - p0[q], p1[q]], [p0[q], 1 - p1[q]]])
        T = np.moveaxis(np.tensordot(A, T, axes=([1], [q])), 0, q)
    return T.reshape(-1)


def _interleave(p0, p1):
    out = np.empty(2 * len(p0))
    out[0::2], out[1::2] = p0, p1
    return out


def analyse(raw, bound="bernstein", beta=0.05, tau_loc=2e-3, eps_decl=0.02,
            rel_unc=1.0, verbose=True):
    meta, counts_raw = raw["meta"], raw["counts"]
    Q = meta["Q"]
    items = {it["name"]: it for it in meta["plan"]}
    out = dict(version=VERSION, device=meta["device"], chain=meta["chain"], Q=Q,
               bound=bound, beta=beta, tau_loc=tau_loc, eps_decl=eps_decl,
               rel_unc=rel_unc, warnings=[])

    # 0. placement: did every job run on the qubits we asked for?
    comp = raw.get("compiled", {})
    seen = {}
    for name, cp in comp.items():
        info = parse_compiled(cp.get("format"), cp.get("data")) if cp else None
        if info:
            seen[name] = info
    want = sorted(meta["chain"])
    phys_sets = {n: tuple(i["physical"]) for n, i in seen.items() if i["physical"]}
    mismatched = sorted(n for n, s in phys_sets.items() if not set(s) <= set(want))
    if not phys_sets:
        placement = "UNVERIFIED (no compiled programs with physical qubits)"
    elif mismatched:
        placement = f"MISMATCH on {mismatched}"
        out["warnings"].append("some jobs ran on other physical qubits; their "
                               "calibration does not apply. Re-run them pinned.")
    else:
        placement = f"OK ({len(phys_sets)} jobs checked, all within {want})"
    out["placement"] = placement
    out["excluded_for_placement"] = mismatched
    out["twoq_compiled"] = {n: i["twoq"] for n, i in seen.items()}

    # 1. bit order from the single-flip circuits
    pos, L, documented = bit_map_from_probe(counts_raw, Q)
    out["bit_map"] = dict(positions=pos, key_length=L, matches_little_endian=documented)
    C = {n: to_logical(c, pos, Q) for n, c in counts_raw.items() if c and n not in mismatched}
    for n in ("cal0", "cal1"):
        if n not in C:
            raise RuntimeError(f"{n} is missing or ran on other qubits; no calibration to use")

    # 2. calibrations
    b_cal, b_stat = beta / 2, beta / 2
    alpha_rate = b_cal / (2 * Q)
    cal_sets = [("cal0", "cal1")] + ([("cal0_end", "cal1_end")]
                                     if "cal0_end" in C and "cal1_end" in C else [])
    per_epoch = []
    for a, b in cal_sets:
        k0, n0, k1, n1 = rates_from_cal(C[a], C[b], Q)
        per_epoch.append((k0, n0, k1, n1))
    a_each = alpha_rate / len(per_epoch)
    K0 = sum(e[0] for e in per_epoch); N0 = sum(e[1] for e in per_epoch)
    K1 = sum(e[2] for e in per_epoch); N1 = sum(e[3] for e in per_epoch)
    p0f, p1f = K0 / N0, K1 / N1
    lo = np.full(2 * Q, 1.0); hi = np.zeros(2 * Q)
    for k0, n0, k1, n1 in per_epoch:
        for q in range(Q):
            l0, h0 = clopper_pearson(int(k0[q]), int(n0), a_each)
            l1, h1 = clopper_pearson(int(k1[q]), int(n1), a_each)
            lo[2 * q] = min(lo[2 * q], l0); hi[2 * q] = max(hi[2 * q], h0)
            lo[2 * q + 1] = min(lo[2 * q + 1], l1); hi[2 * q + 1] = max(hi[2 * q + 1], h1)
    epochs = [dict(p0=(e[0] / e[1]).tolist(), p1=(e[2] / e[3]).tolist()) for e in per_epoch]
    out["calibration"] = dict(epochs=epochs, p0=p0f.tolist(), p1=p1f.tolist(),
                              box_lo=lo.tolist(), box_hi=hi.tolist())
    modes = {"fresh": (p0f, p1f, lo, hi)}
    # drift box: same estimate, but the service only promises that the rates
    # have not moved by more than eps_decl since it calibrated. Only the
    # witnesses can pin the rates inside that box.
    fv = _interleave(p0f, p1f)
    modes["drift"] = (p0f, p1f, np.clip(np.minimum(lo, fv - eps_decl), 0.0, 0.45),
                      np.clip(np.maximum(hi, fv + eps_decl), 0.0, 0.45))

    pub = meta.get("published", {}) or {}
    ro = pub.get("readout_error")
    if ro and all(x is not None for x in ro):
        e = np.asarray(ro, float)
        pd0, pd1 = e.copy(), e.copy()
        plo = np.clip(_interleave(pd0, pd1) - eps_decl, 0.0, 0.45)
        phi = np.clip(_interleave(pd0, pd1) + eps_decl, 0.0, 0.45)
        modes["published"] = (pd0, pd1, plo, phi)
        out["published_box_covers_fresh"] = [bool(l <= v <= h) for l, v, h in zip(plo, fv, phi)]
    else:
        out["warnings"].append("no published readout errors in the run file, so "
                               "the published-calibration analysis is skipped")

    # 3. references for every witness: exact for basis states, gate-noise
    # model for the workload copies (published errors, +-rel_unc)
    e1 = {int(k): float(v) for k, v in (pub.get("e1q") or {}).items()}
    e2 = {tuple(map(int, k.split(","))): float(v) for k, v in (pub.get("e2q") or {}).items()}
    if not e2:
        e2 = {(q, q + 1): meta.get("p2q_default", 1e-2) for q in range(Q - 1)}
    if not e1:
        e1 = {q: meta.get("p1q_default", 1e-3) for q in range(Q)}
    all_masks = sorted({m for it in meta["plan"] for m, _ in it["terms"]} | {full_mask(Q)})
    models, expected = {}, {}
    for it in meta["plan"]:
        if it["role"] not in ("explicit", "workload", "fold"):
            continue
        p_id = ideal_probs(it)
        if not any(len(qs) == 2 for _, qs, _ in it["ops"]):
            expected[it["name"]] = p_id
            for m in all_masks:
                models[(it["name"], m)] = (mask_value(p_id, m, Q), 0.0)
            continue
        p_mod = noisy_probs(it, e1, e2)
        expected[it["name"]] = p_mod
        p_hi = noisy_probs(it, {k: v * (1 + rel_unc) for k, v in e1.items()},
                           {k: v * (1 + rel_unc) for k, v in e2.items()})
        p_lo = noisy_probs(it, {k: v * max(0.0, 1 - rel_unc) for k, v in e1.items()},
                           {k: v * max(0.0, 1 - rel_unc) for k, v in e2.items()})
        for m in all_masks:
            r = mask_value(p_mod, m, Q)
            tol = max(abs(mask_value(p_hi, m, Q) - r), abs(mask_value(p_lo, m, Q) - r))
            models[(it["name"], m)] = (r, tol)
    out["model_errors_used"] = dict(e1q={str(k): v for k, v in e1.items()},
                                    e2q={f"{a},{b}": v for (a, b), v in e2.items()})

    arms = {
        "none": [],
        "workload": [dict(name=n, counts=C[n]) for n, it in items.items()
                     if it["role"] == "workload" and n in C],
        "explicit": [dict(name=n, counts=C[n]) for n, it in items.items()
                     if it["role"] == "explicit" and n in C],
    }
    out["arm_sizes"] = {k: len(v) for k, v in arms.items()}

    # 4. certificates
    # dimension the witnesses must resolve for each target: the rank of the
    # explicit family's rows (the visible readout subspace for its masks)
    needed = {}
    p0_, p1_ = modes["fresh"][0], modes["fresh"][1]
    for tname, it in items.items():
        if it["role"] != "target":
            continue
        ms = [int(m) for m, _ in it["terms"]]
        R = np.array([gradient(apply_readout(expected[w["name"]], p0_, p1_, Q), m, p0_, p1_, Q)
                      for w in arms["explicit"] for m in ms]) if arms["explicit"] else np.zeros((1, 2 * Q))
        sv = np.linalg.svd(R, compute_uv=False)
        needed[tname] = int((sv > 1e-9 * sv.max()).sum())
    results = []
    for tname, it in items.items():
        if it["role"] != "target" or tname not in C:
            continue
        terms = [(int(m), float(w)) for m, w in it["terms"]]
        masks = [m for m, _ in terms]
        ideal = term_value(ideal_probs(it), terms, Q)
        raw_val = term_value(C[tname] / C[tname].sum(), terms, Q)
        for mode, (p0, p1, plo, phi) in modes.items():
            pv = _interleave(p0, p1)
            dlo, dhi = pv - phi, pv - plo        # d = p_hat - p_true
            bvec = np.maximum(np.abs(dlo), np.abs(dhi))
            eps = float(bvec.max())
            muT = sum(w * mitigated(C[tname], m, p0, p1, Q) for m, w in terms)
            gT = sum(w * gradient(C[tname], m, p0, p1, Q) for m, w in terms)
            BT = sum(abs(w) * remainder_tight(C[tname], m, p0, p1, bvec, Q) for m, w in terms)
            statT = sum(abs(w) * tolerance(C[tname], m, p0, p1, plo, phi, Q,
                                           0.05 / len(terms), bound)[0] for m, w in terms)
            row = dict(target=tname, mode=mode, ideal=ideal, raw=raw_val,
                       mitigated=muT, stat_halfwidth=statT, arms={})
            for arm, wit in arms.items():
                K = len(wit) * len(masks)
                rows = _rows_for(wit, masks, p0, p1, plo, phi, Q,
                                 b_stat / max(K, 1), bound, models)
                rem = lambda r, bv: remainder_tight(C[r["name"]], r["mask"], p0, p1, bv, Q)
                try:
                    tlo, thi, n_it = tighten_box(rows, dlo, dhi, tau_loc, rem)
                    tb = np.maximum(np.abs(tlo), np.abs(thi))
                    BTa = sum(abs(w) * remainder_tight(C[tname], m, p0, p1, tb, Q) for m, w in terms)
                    G, h, c, B, iD = build_lp(gT, BTa, tau_loc, tlo, thi, rows)
                    infeasible = False
                except Infeasible:
                    for r in rows:
                        r["B"] = rem(r, bvec)
                    infeasible = True
                    tlo, thi = dlo, dhi
                A = np.array([r["g"] for r in rows]) if rows else np.zeros((0, 2 * Q))
                e0 = float(bvec @ np.abs(gT))
                # geometry at infinite shots: rows from the EXPECTED distribution
                # of each witness at these rates (sampled rows are generically
                # full rank, which would hide the blind region in shot noise)
                Ageo = np.array([gradient(apply_readout(expected[w["name"]], p0, p1, Q),
                                          m, p0, p1, Q) for w in wit for m in masks]) \
                    if wit else np.zeros((0, 2 * Q))
                blind_inf = shared_influence(Ageo, gT, bvec) / e0 if e0 > 0 else 0.0
                if rows:
                    S = A / np.array([r["tau"] for r in rows])[:, None]
                    sv = np.linalg.svd(S, compute_uv=False)
                    n_res = int((sv * eps >= 1.0).sum())
                else:
                    n_res = 0
                ent = dict(K=len(rows), blind_inf=blind_inf, resolvable=n_res,
                           needed=needed[tname],
                           max_res_over_tau=(max(abs(r["obs"]) / r["tau"] for r in rows)
                                             if rows else 0.0))
                try:
                    if infeasible:
                        raise Infeasible("box tightening found no feasible rates")
                    rho, lam, sg, x = certify(G, h, c, B)
                    ent.update(verdict="CERTIFIED", rho=rho,
                               exact=certify_exact(G, h, c, B, lam, sg),
                               box_after=float(np.maximum(np.abs(tlo), np.abs(thi)).max()))
                    ent["sound"] = bool(ent["exact"] >= rho - 1e-12)
                except Infeasible:
                    bad = [r["name"] for r in rows
                           if abs(r["obs"]) - float(np.abs(r["g"]) @ bvec) - r["B"] - tau_loc > r["tau"]]
                    ent.update(verdict="REJECTED", rho=float("nan"), exact=float("nan"),
                               sound=None, failing=bad)
                if ent["verdict"] == "CERTIFIED":
                    if blind_inf > 1e-3:
                        ent["triage"] = "GEOMETRY LIMITED"
                    elif n_res < needed[tname]:
                        ent["triage"] = "STATISTICS LIMITED"
                    else:
                        ent["triage"] = "MODEL LIMITED"
                row["arms"][arm] = ent
            box = row["arms"]["none"]["rho"]
            for arm, ent in row["arms"].items():
                ent["gain_vs_box"] = (1 - ent["rho"] / box) if ent["verdict"] == "CERTIFIED" else None
            if it.get("no_entangler"):
                # end-to-end check: a product state has no two-qubit gate, so
                # the mitigated value should sit within rho + shot noise + the
                # single-qubit gate term of the ideal value
                p_hi = noisy_probs(it, {q: e1.get(q, 1e-3) * (1 + rel_unc) for q in range(Q)}, {})
                gate_term = abs(term_value(p_hi, terms, Q) - ideal)
                row["coverage"] = {}
                for arm, ent in row["arms"].items():
                    if ent["verdict"] != "CERTIFIED":
                        continue
                    allow = ent["rho"] + statT + gate_term
                    row["coverage"][arm] = dict(error=muT - ideal, allowed=allow,
                                                covered=bool(abs(muT - ideal) <= allow))
            if mode == "fresh" and len(epochs) == 2:
                s0 = np.array(epochs[0]["p0"]); s1 = np.array(epochs[0]["p1"])
                t0 = np.array(epochs[1]["p0"]); t1 = np.array(epochs[1]["p1"])
                a_ = sum(w * mitigated(C[tname], m, s0, s1, Q) for m, w in terms)
                b_ = sum(w * mitigated(C[tname], m, t0, t1, Q) for m, w in terms)
                row["drift_shift"] = b_ - a_
            results.append(row)
    out["results"] = results

    # 5. tensor-product readout check (model-free, fresh calibration)
    p0, p1, plo, phi = modes["fresh"]
    rows = _rows_for(arms["explicit"], [full_mask(Q)], p0, p1, plo, phi, Q,
                     b_stat / max(len(arms["explicit"]), 1), bound, models)
    pv = _interleave(p0, p1)
    bvec = np.maximum(np.abs(pv - phi), np.abs(pv - plo))
    eps = float(bvec.max())
    readout_check = []
    for r in rows:
        reach = float(np.abs(r["g"]) @ bvec) + remainder_tight(C[r["name"]], full_mask(Q), p0, p1, bvec, Q) + tau_loc
        readout_check.append(dict(name=r["name"], residual=r["obs"], tau=r["tau"],
                                  reach=reach,
                                  consistent=bool(abs(r["obs"]) <= r["tau"] + reach)))
    out["readout_model_check"] = readout_check
    out["readout_context_test"] = context_test(C, items, Q, beta)

    # 6. attack demonstration on the data (calibration misreport)
    out["attacks"] = attack_demo(C, items, modes["fresh"], models, Q, eps_decl,
                                 b_stat, bound)

    # 7. fold probe
    folds = []
    for reps in (1, 3, 5):
        n = f"fold{reps}"
        if n in C:
            m = qmask(Q, (0, 1))
            val = mitigated(C[n], m, p0, p1, Q)
            tau, _ = tolerance(C[n], m, p0, p1, plo, phi, Q, 0.05 / 3, bound)
            folds.append(dict(reps=reps, value=val, halfwidth=tau,
                              twoq_compiled=out["twoq_compiled"].get(n)))
    variants = []
    for n, it in items.items():
        if it["role"] != "fold" or n not in C or it.get("method", "plain") == "plain":
            continue
        m = qmask(Q, (0, 1))
        val = mitigated(C[n], m, p0, p1, Q)
        tau, _ = tolerance(C[n], m, p0, p1, plo, phi, Q, 0.05 / 6, bound)
        tq = out["twoq_compiled"].get(n)
        variants.append(dict(name=n, method=it.get("method"), intended_2q=it.get("n2q"),
                             twoq_compiled=tq, value=val, halfwidth=tau,
                             survives=None if tq is None else bool(tq >= it.get("n2q", 0))))
    if variants:
        out["fold_variants"] = variants
    if len(folds) == 3:
        drop = folds[0]["value"] - folds[2]["value"]
        sig = drop > folds[0]["halfwidth"] + folds[2]["halfwidth"]
        tq = [f["twoq_compiled"] for f in folds]
        kept = None if any(t is None for t in tq) else (tq[2] > tq[0])
        if kept is True:
            verdict = ("compiled programs keep the folds (2q count grows with reps): ZNE is "
                       "possible on this path" + ("; decay is visible in the data" if sig else
                                                  "; decay is within shot noise at this budget"))
        elif kept is False:
            verdict = "the compiler removed the folds: ZNE through this path is NOT possible"
        else:
            verdict = ("no compiled programs; decay is visible, so the folds probably survive"
                       if sig else "no compiled programs and no visible decay: cannot tell, "
                                   "do not rely on folding through this path")
        out["fold_probe"] = dict(points=folds, decay=drop, decay_significant=bool(sig),
                                 compiled_twoq_grows=kept, verdict=verdict)
    if verbose:
        report(out)
    return out


def context_test(C, items, Q, beta=0.05):
    """Is readout a tensor product? For every basis-state circuit and every
    qubit r, the rate of misreading r should equal the calibration rate for the
    same prepared value, whatever the OTHER qubits hold. Each rate gets a
    Clopper-Pearson interval at beta/(2M) and a pair is flagged only if the
    witness interval misses the union of the start and end calibration
    intervals (so slow drift alone does not trigger it). Needs no gate model:
    this is the assumption the certificate rests on, tested directly."""
    cal = [(a, b) for a, b in (("cal0", "cal1"), ("cal0_end", "cal1_end")) if a in C and b in C]
    wits = [n for n, it in items.items() if it["role"] == "explicit" and n in C]
    M = len(wits) * Q * (len(cal) + 1)
    alpha = beta / max(M, 1)
    flagged, worst = [], 0.0
    rows = []
    for n in wits:
        bits = [0] * Q
        for g, qs, _ in items[n]["ops"]:
            if g == "x":
                bits[qs[0]] ^= 1
        cnt = C[n]
        N = cnt.sum()
        for r in range(Q):
            want = bits[r]
            k = sum(cnt[b] for b in range(2 ** Q) if ((b >> (Q - 1 - r)) & 1) != want)
            lo_w, hi_w = clopper_pearson(int(k), int(N), alpha)
            lo_c, hi_c = 1.0, 0.0
            rate_c = []
            for a, b in cal:
                cc = C[a] if want == 0 else C[b]
                kc = sum(cc[x] for x in range(2 ** Q) if ((x >> (Q - 1 - r)) & 1) != want)
                l, h = clopper_pearson(int(kc), int(cc.sum()), alpha)
                lo_c, hi_c = min(lo_c, l), max(hi_c, h)
                rate_c.append(kc / cc.sum())
            gap = max(lo_w - hi_c, lo_c - hi_w, 0.0)
            ctx = "".join(str(x) for i, x in enumerate(bits))
            rows.append(dict(state=n, prepared=ctx, qubit=r, rate=k / N,
                             cal_rates=rate_c, separated_by=gap))
            if gap > 0:
                flagged.append(f"{n}:q{r} rate {k / N:.4f} vs cal {np.round(rate_c, 4).tolist()}")
    return dict(flagged=flagged, tensor_product_ok=not flagged, rows=rows, alpha_each=alpha)


def attack_demo(C, items, fresh, models, Q, eps_att, b_stat, bound, margin=0.95):
    """A service that misreports the readout rates by d (|d_l| <= eps_att, the
    size of a plausible drift) to move a target as far as possible while every
    WORKLOAD witness still passes. Then: do the EXPLICIT witnesses notice?
    Everything is re-evaluated exactly (not linearised) at the misreported rates."""
    from scipy.optimize import linprog
    p0, p1, plo, phi = fresh
    pv = _interleave(p0, p1)
    out = []
    wl = [n for n, it in items.items() if it["role"] == "workload" and n in C]
    ex = [n for n, it in items.items() if it["role"] == "explicit" and n in C]
    for tname, it in items.items():
        if it["role"] != "target" or tname not in C:
            continue
        terms = [(int(m), float(w)) for m, w in it["terms"]]
        masks = [m for m, _ in terms]
        gT = sum(w * gradient(C[tname], m, p0, p1, Q) for m, w in terms)
        muT = sum(w * mitigated(C[tname], m, p0, p1, Q) for m, w in terms)

        def rows(names, pp0, pp1):
            K = len(names) * len(masks)
            rr = []
            for n in names:
                for m in masks:
                    ref, mtol = models[(n, m)]
                    tau, _ = tolerance(C[n], m, p0, p1, plo, phi, Q, b_stat / K, bound)
                    rr.append(dict(name=n, obs=mitigated(C[n], m, pp0, pp1, Q) - ref,
                                   g=gradient(C[n], m, pp0, pp1, Q), tau=tau + mtol))
            return rr

        R0 = rows(wl, p0, p1)
        if any(abs(r["obs"]) > margin * r["tau"] for r in R0):
            out.append(dict(target=tname, status="skipped: workload witnesses already "
                                                 "fail at the honest rates"))
            continue
        lo_ = np.maximum(-eps_att, -pv + 1e-4)
        hi_ = np.minimum(eps_att, 0.45 - pv)
        best = None
        for sg in (1.0, -1.0):
            A = [];  b = []
            for r in R0:
                A.append(r["g"]);  b.append(margin * r["tau"] - r["obs"])
                A.append(-r["g"]); b.append(margin * r["tau"] + r["obs"])
            res = linprog(-sg * gT, A_ub=np.array(A) if A else None,
                          b_ub=np.array(b) if b else None,
                          bounds=list(zip(lo_, hi_)), method="highs")
            if res.status != 0:
                continue
            for shrink in (1.0, 0.9, 0.8, 0.7, 0.6, 0.5):
                d = res.x * shrink
                q0, q1 = p0 + d[0::2], p1 + d[1::2]
                Rw = rows(wl, q0, q1)
                if all(abs(r["obs"]) <= r["tau"] for r in Rw):
                    shift = sum(w * mitigated(C[tname], m, q0, q1, Q) for m, w in terms) - muT
                    if best is None or abs(shift) > abs(best["shift"]):
                        Re = rows(ex, q0, q1)
                        best = dict(shift=shift, d=d.tolist(),
                                    workload_max_res_over_tau=max(abs(r["obs"]) / r["tau"] for r in Rw),
                                    explicit_max_res_over_tau=max(abs(r["obs"]) / r["tau"] for r in Re),
                                    explicit_flagged=sorted({r["name"] for r in Re if abs(r["obs"]) > r["tau"]}))
                    break
        if best is None:
            out.append(dict(target=tname, status="no stealthy misreport found"))
            continue
        statT = sum(abs(w) * tolerance(C[tname], m, p0, p1, plo, phi, Q, 0.05, bound)[0]
                    for m, w in terms)
        best.update(target=tname, status="ok", eps_att=eps_att,
                    shift_over_stat=abs(best["shift"]) / statT,
                    caught_by_explicit=bool(best["explicit_flagged"]))
        out.append(best)
    return out


def report(o):
    line = ""
    print("\n" + line)
    print(f"Q-MINT-W hardware analysis  v{o['version']}   device {o['device']}   chain {o['chain']}")
    print(line)
    print(f"placement          {o['placement']}")
    bm = o["bit_map"]
    print(f"bit map            key char of logical q = {bm['positions']}  "
          f"(documented little-endian: {bm['matches_little_endian']})")
    cal = o["calibration"]
    print(f"readout p0         {np.round(cal['p0'], 4).tolist()}")
    print(f"readout p1         {np.round(cal['p1'], 4).tolist()}")
    if len(cal["epochs"]) == 2:
        d0 = np.abs(np.subtract(cal["epochs"][1]["p0"], cal["epochs"][0]["p0"])).max()
        d1 = np.abs(np.subtract(cal["epochs"][1]["p1"], cal["epochs"][0]["p1"])).max()
        print(f"drift start->end   max |dp0| {d0:.4f}   max |dp1| {d1:.4f}")
    print(f"tolerance bound    {o['bound']}   beta {o['beta']}   tau_loc {o['tau_loc']}")
    ct = o.get("readout_context_test")
    if ct:
        print("\nreadout context test (is readout a tensor product?)  "
              + ("PASS" if ct["tensor_product_ok"] else f"FAIL: {len(ct['flagged'])} flagged"))
        for f in ct["flagged"][:8]:
            print(f"    {f}")
    if o.get("excluded_for_placement"):
        print(f"excluded (ran on other qubits): {o['excluded_for_placement']}")
    print("\nreadout model check (explicit witnesses, fresh calibration)")
    for r in o["readout_model_check"]:
        print(f"  {r['name']:>4}  residual {r['residual']:+.4f}   allowed +-{r['tau'] + r['reach']:.4f}"
              f"   {'ok' if r['consistent'] else 'VIOLATED'}")
    for res in o["results"]:
        print("\n" + "")
        print(f"{res['target']}  [{res['mode']} calibration]   ideal {res['ideal']:+.4f}   "
              f"raw {res['raw']:+.4f}   mitigated {res['mitigated']:+.4f}   "
              f"shot +-{res['stat_halfwidth']:.4f}")
        if "drift_shift" in res:
            print(f"  value moves by {res['drift_shift']:+.5f} between start and end calibration")
        print(f"  {'arm':<9}{'K':>3}  {'rho':>9} {'exact':>9} {'gain':>7}  "
              f"{'blind':>7} {'resolved':>9}  {'max|r|/tau':>10}  verdict")
        for arm, e in res["arms"].items():
            g = "" if e.get("gain_vs_box") is None else f"{100 * e['gain_vs_box']:.1f}%"
            v = e["verdict"] + ("" if e["verdict"] != "CERTIFIED" else f", {e['triage']}")
            if e["verdict"] == "REJECTED":
                v += f" (rows {e.get('failing')})"
            print(f"  {arm:<9}{e['K']:>3}  {e['rho']:9.5f} {e['exact']:9.5f} {g:>7}  "
                  f"{100 * e['blind_inf']:6.1f}% {e['resolvable']:>4} of {e['needed']:<2}  "
                  f"{e['max_res_over_tau']:10.3f}  {v}")
        if "coverage" in res:
            for arm, cv in res["coverage"].items():
                print(f"  coverage [{arm}]  |error| {abs(cv['error']):.4f} <= {cv['allowed']:.4f}: {cv['covered']}")
    if o.get("attacks"):
        print("\n" + "")
        print("calibration-misreport attack (fresh rates +- eps, every workload witness passes)")
        for a in o["attacks"]:
            if a["status"] != "ok":
                print(f"  {a['target']}: {a['status']}")
                continue
            print(f"  {a['target']}: shifts the target by {a['shift']:+.4f} "
                  f"({a['shift_over_stat']:.1f}x its shot noise); workload max|r|/tau "
                  f"{a['workload_max_res_over_tau']:.2f}; explicit max|r|/tau "
                  f"{a['explicit_max_res_over_tau']:.2f} -> "
                  f"{'CAUGHT by ' + ','.join(a['explicit_flagged']) if a['caught_by_explicit'] else 'not caught'}")
    if o.get("fold_probe"):
        fp = o["fold_probe"]
        print("\n" + "")
        print("fold probe  <Z0 Z1> after H, CX^reps")
        for p in fp["points"]:
            print(f"  reps {p['reps']}: {p['value']:+.4f} +-{p['halfwidth']:.4f}   compiled 2q gates: {p['twoq_compiled']}")
        print(f"  -> {fp['verdict']}")
    for v in o.get("fold_variants", []):
        print(f"  {v['name']:<18} intended 2q {v['intended_2q']:>3}  compiled {v['twoq_compiled']}  "
              f"<Z0Z1> {v['value']:+.4f} +-{v['halfwidth']:.4f}  "
              f"{'SURVIVES' if v['survives'] else ('cancelled' if v['survives'] is False else 'unknown')}")
    for w in o["warnings"]:
        print(f"WARNING: {w}")
    print(line)


def screen_report(raw, chain):
    Q = raw["meta"]["Q"]
    pos, L, doc = bit_map_from_probe(raw["counts"], Q)
    C = {n: to_logical(c, pos, Q) for n, c in raw["counts"].items() if c}
    items = {it["name"]: it for it in raw["meta"]["plan"]}
    ct = context_test(C, items, Q)
    comp = {n: parse_compiled(c.get("format"), c.get("data")) for n, c in raw.get("compiled", {}).items() if c}
    placed = all(set(i["physical"]) <= set(chain) for i in comp.values() if i and i["physical"])
    print(f"\nchain {chain}   placement {'OK' if placed and comp else 'CHECK'}   bit map {pos}")
    if ct["tensor_product_ok"]:
        print("CONTEXT TEST PASSED: readout is a tensor product on this chain at this budget.")
        print("Next: run --after-screen <this screen_jobs.json> --live  (reuses these 7 circuits)")
    else:
        print("CONTEXT TEST FAILED on this chain:")
        for f in ct["flagged"]:
            print("   ", f)
        print("Pick another chain: add the physical qubits involved to --avoid and screen again.")
    return dict(context=ct, placement_ok=placed, bit_map=pos)


def fold_report(raw):
    Q = raw["meta"]["Q"]
    items = {it["name"]: it for it in raw["meta"]["plan"]}
    pos = [Q - 1 - q for q in range(Q)]
    C = {n: to_logical(c, pos, Q) for n, c in raw["counts"].items() if c}
    if "cal0" not in C or "cal1" not in C:
        print("calibration circuits missing; cannot mitigate")
        return None
    k0, n0, k1, n1 = rates_from_cal(C["cal0"], C["cal1"], Q)
    p0, p1 = k0 / n0, k1 / n1
    m = qmask(Q, (0, 1))
    rows = []
    print(f"\n{'circuit':<18}{'intended 2q':>12}{'compiled 2q':>13}{'<Z0Z1>':>10}   verdict")
    for n, it in items.items():
        if it["role"] != "fold":
            continue
        if n in raw.get("rejected", {}):
            print(f"{n:<18}{it.get('n2q'):>12}{'-':>13}{'-':>10}   refused: {raw['rejected'][n][:60]}")
            rows.append(dict(name=n, refused=raw["rejected"][n])); continue
        if n not in C:
            print(f"{n:<18}  not finished"); continue
        cp = raw["compiled"].get(n)
        info = parse_compiled(cp.get("format"), cp.get("data")) if cp else None
        tq = None if info is None else info["twoq"]
        val = mitigated(C[n], m, p0, p1, Q)
        ok = None if tq is None else tq >= it.get("n2q", 0)
        print(f"{n:<18}{it.get('n2q'):>12}{str(tq):>13}{val:>+10.4f}   "
              f"{'SURVIVES' if ok else ('cancelled' if ok is False else 'unknown')}")
        rows.append(dict(name=n, method=it.get("method"), intended=it.get("n2q"),
                         compiled=tq, value=val, survives=ok))
    return rows


# qBraid plumbing
FAKE_JOBS = {}


def connect(device_id, api_key=None):
    if device_id.startswith("fake"):           # rehearsal of the qBraid code path
        dev = FakeDevice(device_id=device_id)
        return None, dev
    from qbraid.runtime import QbraidProvider
    key = api_key or os.environ.get("QBRAID_API_KEY")
    provider = QbraidProvider(api_key=key) if key else QbraidProvider()
    return provider, provider.get_device(device_id)


def published_calibration(device, chain):
    """Readout and gate errors for the chain from qBraid's live calibration."""
    if hasattr(device, "published"):            # the local fake device
        return device.published(chain)
    out = dict(readout_error=None, e1q={}, e2q={}, fetched=None)
    try:
        cal = device.get_calibrations()
    except Exception as err:
        out["error"] = str(err)
        return out
    if cal is None:
        return out
    out["fetched"] = getattr(cal, "fetched_at", None)
    out["last_calibrated"] = getattr(cal, "last_calibrated", None)
    qd = {int(k): v for k, v in cal.qubits.items()}
    out["readout_error"] = [getattr(qd.get(p), "readout_error", None) if p in qd else None
                            for p in chain]
    for i, p in enumerate(chain):
        ge = getattr(qd.get(p), "gate_error", None) if p in qd else None
        if ge:
            vals = [v for v in ge.values() if v is not None and 0 <= v <= 1]
            if vals:
                out["e1q"][str(i)] = float(max(vals))
    pos = {p: i for i, p in enumerate(chain)}
    for gate_map in cal.edges.values():
        for gname, entries in gate_map.items():
            for e in entries:
                if e.source in pos and e.target in pos:
                    v = float(e.value)
                    v = 1 - v if v > 0.5 else v          # some providers publish fidelity
                    a, b = sorted((pos[e.source], pos[e.target]))
                    key = f"{a},{b}"
                    out["e2q"][key] = min(out["e2q"].get(key, 1.0), v)
    return out


def price_of(device_id, device=None):
    prof = getattr(device, "profile", None)
    if prof is not None:
        for attr in ("pricing", "price"):
            p = prof.get(attr) if hasattr(prof, "get") else None
            if p:
                return p
    return PRICES.get(device_id)


def plan_cost(items, shots, cal_shots, device_id):
    fee, per = PRICES.get(device_id, (0.30, None))
    n_shots = sum(cal_shots if it["role"] == "cal" else shots for it in items)
    if per is None:
        return len(items), n_shots, None
    return len(items), n_shots, len(items) * fee + n_shots * per


def print_plan(items, chain, shots, cal_shots, device_id):
    roles = {}
    for it in items:
        roles.setdefault(it["role"], []).append(it["name"])
    print(f"device   {device_id}")
    print(f"chain    {chain}   (logical q -> physical chain[q])")
    for r, names in roles.items():
        print(f"  {r:<9} {len(names):>2}  {', '.join(names)}")
    ntask, nshot, usd = plan_cost(items, shots, cal_shots, device_id)
    print(f"tasks    {ntask}      shots {nshot:,}")
    if usd is not None:
        print(f"cost     about ${usd:,.2f}  = {usd * 100:,.0f} qBraid credits "
              "(Braket list price, check the qBraid catalog)")
    else:
        print("cost     unknown price for this device id")


def cost_matrix(Q, targets, fold, end_cal):
    items = build_plan(Q, targets=targets, fold_probe=fold, end_cal=end_cal)
    print(f"\nCost table for this plan ({len(items)} circuits, Q={Q}); USD, credits = USD*100")
    print(f"{'device':<34}" + "".join(f"{s:>12,}" for s in (2000, 4000, 10000, 20000)))
    for dev in PRICES:
        row = f"{dev:<34}"
        for s in (2000, 4000, 10000, 20000):
            _, _, usd = plan_cost(items, s, s, dev)
            row += f"{usd:>12,.0f}"
        print(row)


def to_qiskit(sp, chain, style="virtual"):
    """Fallback encoding: a Qiskit circuit, which qBraid converts itself."""
    from qiskit import QuantumCircuit
    Q = sp["Q"]
    if style == "logical":
        chain = list(range(Q))
    qc = QuantumCircuit(max(chain) + 1, Q)
    for g, qs, p in sp["ops"]:
        args = [chain[q] for q in qs]
        getattr(qc, g)(*([p] if p is not None else []), *args)
    for q in range(Q):
        qc.measure(chain[q], q)
    return qc


def encode(sp, chain, style, fmt):
    return to_qiskit(sp, chain, style) if fmt == "qiskit" else to_qasm3(sp, chain, style)


def submit(device, items, chain, style, shots, cal_shots, jobs_path, meta, fmt="qasm3"):
    ro = runtime_options_for(meta["device"], style)
    meta["runtime_options"] = ro
    jobs = {}
    groups = {}
    for it in items:
        groups.setdefault(cal_shots if it["role"] == "cal" else shots, []).append(it)
    record = dict(meta=meta, jobs=jobs)
    for n_sh, group in groups.items():
        progs = [encode(it, chain, style, fmt) for it in group]
        res = device.run(progs, shots=n_sh, runtime_options=dict(ro)) if ro else \
            device.run(progs, shots=n_sh)
        res = res if isinstance(res, list) else [res]
        for it, job in zip(group, res):
            jobs[it["name"]] = str(job.id)
        json.dump(record, open(jobs_path, "w"), indent=1)      # save at once
        print(f"  submitted {len(group)} circuits at {n_sh} shots; ids saved to {jobs_path}",
              flush=True)
    return record


def fetch(record, provider=None, timeout=None, loader=None):
    """Collect counts, compiled programs and timestamps for every saved job."""
    if loader is None:
        from qbraid.runtime import QbraidJob
        client = getattr(provider, "client", None)
        loader = (lambda jid: QbraidJob(jid, client=client)) if client else QbraidJob
    counts, compiled, stamps, status = {}, {}, {}, {}
    for name, jid in record["jobs"].items():
        job = loader(jid)
        try:
            job.wait_for_final_state(timeout=timeout)
        except Exception as err:
            status[name] = f"not finished: {err}"
            continue
        st = job.status()
        status[name] = str(getattr(st, "name", st))
        if status[name] != "COMPLETED":
            continue
        r = job.result()
        counts[name] = {str(k): int(v) for k, v in r.data.get_counts().items()}
        stamps[name] = str(getattr(r, "time_stamps", None) or getattr(r, "timeStamps", ""))
        try:
            cp = job.compiled_program()
            if isinstance(cp, list):
                cp = cp[0] if cp else None
            compiled[name] = None if cp is None else dict(format=str(getattr(cp, "format", "")),
                                                          data=str(getattr(cp, "data", cp)))
        except Exception as err:
            compiled[name] = None
            status[name] += f" (no compiled program: {type(err).__name__})"
    return dict(meta=record["meta"], counts=counts, compiled=compiled,
                timestamps=stamps, status=status)


# local fake device (sim)
class _FakeJob:
    def __init__(self, jid, counts, program):
        self.id, self._c, self._p = jid, counts, program

    def wait_for_final_state(self, timeout=None, poll_interval=5):
        return None

    def status(self):
        return "COMPLETED"

    def result(self):
        class _D:
            def __init__(s, c): s._c = c
            def get_counts(s): return dict(s._c)
        class _R:
            pass
        r = _R(); r.data = _D(self._c); r.time_stamps = None
        return r

    def compiled_program(self):
        class _CP:
            pass
        cp = _CP(); cp.format = "qasm3"
        cp.data = re.sub(r"q\[(\d+)\]", r"$\1", self._p)
        return cp


class FakeDevice:
    """Behaves like a qBraid device for this script. Parses the OpenQASM it is
    given (so the encoding is exercised), simulates the logical circuit with
    depolarising gate noise, applies a per-qubit readout channel that can drift
    linearly over the run and can carry nearest-neighbour crosstalk, and returns
    little-endian (or big-endian) count strings."""

    def __init__(self, device_id="local-sim", n_phys=12, seed=1, p2q=8e-3, p1q=8e-4,
                 drift=0.0, crosstalk=0.0, endian="little", replace_ent=None,
                 publish_scale=1.0):
        rng = np.random.default_rng(seed)
        self.id = device_id
        self.p0 = rng.uniform(0.01, 0.04, n_phys)
        self.p1 = rng.uniform(0.02, 0.07, n_phys)
        self.drift = drift
        self.crosstalk = crosstalk
        self.endian = endian
        self.p2q, self.p1q = p2q, p1q
        self.rng = rng
        self.n_done = 0
        self.total = 1
        self.replace_ent = replace_ent        # simulate wrong placement
        self.publish_scale = publish_scale

    def published(self, chain):
        avg = (self.p0 + self.p1) / 2
        return dict(readout_error=[float(avg[p]) for p in chain],
                    e1q={str(i): self.p1q * self.publish_scale for i in range(len(chain))},
                    e2q={f"{i},{i + 1}": self.p2q * self.publish_scale for i in range(len(chain) - 1)},
                    fetched="simulated")

    def _parse(self, prog):
        Q = int(re.search(r"(?m)^bit\[(\d+)\]", prog).group(1))
        meas = {}
        for c, ref in re.findall(r"c\[(\d+)\]\s*=\s*measure\s+(\S+?);", prog):
            meas[ref] = int(c)
        ops = []
        for line in prog.splitlines():
            m = re.match(r"^(\w+)(?:\(([^)]*)\))?\s+(.+);$", line.strip())
            if not m or m.group(1) in ("OPENQASM", "include", "qubit", "bit", "barrier"):
                continue
            g, par, args = m.groups()
            if "measure" in args or g == "c":
                continue
            refs = [a.strip() for a in args.split(",")]
            if par is not None and not re.fullmatch(r"[0-9eE.+\-*/ pi()]+", par):
                raise ValueError(f"unexpected parameter {par!r}")
            val = None if par is None else float(eval(par.replace("pi", repr(np.pi)),
                                                      {"__builtins__": {}}))
            ops.append([g, [meas[r] for r in refs], val])
        phys = {}
        for ref, c in meas.items():
            phys[c] = int(re.sub(r"\D", "", ref))
        return Q, ops, [phys[i] for i in range(Q)]

    def run(self, programs, shots=1000, runtime_options=None):
        programs = programs if isinstance(programs, list) else [programs]
        out = []
        for prog in programs:
            if not isinstance(prog, str):              # a Qiskit circuit
                from qiskit import qasm3
                prog = qasm3.dumps(prog)
            Q, ops, chain = self._parse(prog)
            sp = dict(Q=Q, ops=ops)
            ent = any(len(qs) == 2 for _, qs, _ in ops)
            if ent and self.replace_ent:
                chain = list(self.replace_ent)
            e1 = {q: self.p1q for q in range(Q)}
            e2 = {(q, q + 1): self.p2q for q in range(Q - 1)}
            pr = noisy_probs(sp, e1, e2)
            t = self.n_done / max(self.total - 1, 1)
            p0 = np.array([self.p0[p] for p in chain]) * (1 + self.drift * t)
            p1 = np.array([self.p1[p] for p in chain]) * (1 + self.drift * t)
            # readout: tensor product channel
            T = pr.reshape((2,) * Q)
            for q in range(Q):
                A = np.array([[1 - p0[q], p1[q]], [p0[q], 1 - p1[q]]])
                T = np.moveaxis(np.tensordot(A, T, axes=([1], [q])), 0, q)
            pr = T.reshape(-1)
            if self.crosstalk:
                # extra flip 0->1 on qubit q+1 when qubit q reads 1
                new = np.zeros_like(pr)
                for b in range(2 ** Q):
                    nb = b
                    moved = 0.0
                    for q in range(Q - 1):
                        if (b >> (Q - 1 - q)) & 1 and not (b >> (Q - 2 - q)) & 1:
                            nb2 = b | (1 << (Q - 2 - q))
                            new[nb2] += pr[b] * self.crosstalk
                            moved += self.crosstalk
                    new[b] += pr[b] * (1 - min(moved, 1.0))
                pr = new / new.sum()
            smp = self.rng.multinomial(shots, pr)
            cnt = {}
            for b, n in enumerate(smp):
                if n == 0:
                    continue
                s = format(b, f"0{Q}b")              # big-endian, qubit 0 first
                cnt[s[::-1] if self.endian == "little" else s] = int(n)
            prog_c = prog
            if ent and self.replace_ent:      # the compiled program shows where it really ran
                for c_, p_ in zip(self._parse(prog)[2], self.replace_ent):
                    prog_c = prog_c.replace(f"q[{c_}]", f"q[@{p_}]")
                prog_c = prog_c.replace("q[@", "q[")
            job = _FakeJob(f"fake-{len(FAKE_JOBS)}", cnt, prog_c)
            FAKE_JOBS[job.id] = job
            out.append(job)
            self.n_done += 1
        return out

    def best_qubits(self, n):
        return tuple(range(2, 2 + n))

    def status(self):
        return "ONLINE (local fake)"


def fetch_fake(record, jobs):
    counts, compiled = {}, {}
    for name, job in jobs.items():
        counts[name] = job.result().data.get_counts()
        cp = job.compiled_program()
        compiled[name] = dict(format=cp.format, data=cp.data)
    return dict(meta=record["meta"], counts=counts, compiled=compiled,
                timestamps={}, status={n: "COMPLETED" for n in jobs})


def simulate(args):
    dev = FakeDevice(seed=args.sim_seed, drift=args.sim_drift, crosstalk=args.sim_crosstalk,
                     endian=args.sim_endian, p2q=args.sim_p2q,
                     replace_ent=[int(x) for x in args.sim_misplace.split(",")] if args.sim_misplace else None,
                     publish_scale=args.sim_publish_scale)
    chain = [int(x) for x in args.chain.split(",")] if args.chain else [2, 3, 4, 5][:args.qubits]
    items = build_plan(args.qubits, seed=args.seed, targets=args.targets.split(","),
                       fold_probe=not args.no_fold, end_cal=not args.no_end_cal)
    dev.total = len(items)
    meta = dict(version=VERSION, device="local-sim", Q=args.qubits, chain=chain,
                style="virtual", shots=args.shots, cal_shots=args.cal_shots or args.shots,
                seed=args.seed, plan=items, published=dev.published(chain),
                submitted=datetime.now(timezone.utc).isoformat())
    jobs = {}
    for it in items:
        n = meta["cal_shots"] if it["role"] == "cal" else args.shots
        jobs[it["name"]] = dev.run([to_qasm3(it, chain, "virtual")], shots=n)[0]
    raw = fetch_fake(dict(meta=meta), jobs)
    path = Path(f"{args.out}_counts.json")
    json.dump(raw, open(path, "w"), indent=1)
    print(f"simulated counts saved to {path}")
    o = analyse(raw, bound=args.bound, beta=args.beta, tau_loc=args.tau_loc,
                eps_decl=args.eps_decl, rel_unc=args.rel_unc)
    json.dump(o, open(f"{args.out}_analysis.json", "w"), indent=1, default=float)
    return o


#  EDIT THIS BLOCK, THEN RUN:   python run_hardware.py
#  (command-line subcommands also work:  python run_hardware.py screen --live ...)
CONFIG = dict(
    API_KEY = "",            # leave "" and set QBRAID_API_KEY in the environment instead
    STEP    = "plan",        # simulate | plan | foldprobe | screen | run | fetch | analyse
    LIVE    = False,         # False = dry run, nothing is spent. True = submit and spend credits
    DEVICE  = "aws:rigetti:qpu:cepheus-1-108q",
    AVOID   = "90,99",       # physical qubits to keep out (run 1 found crosstalk between 99 and 90)
    CHAIN   = "",            # or force a chain, e.g. "10,11,12,13"
    SHOTS   = 4000,
    QUBITS  = 4,
    TARGETS = "product,vqe",
    FOLD_METHODS = "barrier,verbatim,relay",   # for foldprobe (and run, unless FOLD_PROBE False)
    FOLD_PROBE = False,      # fold circuits inside the main run; the separate foldprobe is cheaper
    AFTER_SCREEN = "qmintw_hw_screen_jobs.json",  # run reuses the screen's 7 circuits
    STYLE   = "virtual",
    FORMAT  = "qasm3",
    OUT     = "qmintw_hw",
)


def _argv_from_config(c):
    step = c["STEP"]
    key = ["--api-key", c["API_KEY"]] if c["API_KEY"] else []
    if step == "fetch":
        return ["fetch", "--jobs", f"{c['OUT']}_jobs.json"] + key
    if step == "analyse":
        return ["analyse", "--counts", f"{c['OUT']}_counts.json"]
    shots = 1000 if step == "foldprobe" else c["SHOTS"]
    a = [step, "--device", c["DEVICE"], "--qubits", str(c["QUBITS"]), "--shots", str(shots),
         "--targets", c["TARGETS"], "--style", c["STYLE"], "--format", c["FORMAT"], "--out", c["OUT"],
         "--fold-methods", c["FOLD_METHODS"]]
    if c["CHAIN"]:
        a += ["--chain", c["CHAIN"]]
    elif c["AVOID"]:
        a += ["--avoid", c["AVOID"]]
    if step in ("run", "plan"):
        if not c["FOLD_PROBE"]:
            a += ["--no-fold"]
        if step == "run" and c["AFTER_SCREEN"] and os.path.exists(c["AFTER_SCREEN"]):
            a += ["--after-screen", c["AFTER_SCREEN"]]
    if step != "simulate":
        a += key
    if c["LIVE"] and step in ("smoke", "run", "screen", "foldprobe"):
        a += ["--live"]
    if step == "run" and c["LIVE"]:
        a += ["--no-wait"]
    return a

# the CLI
def _chain_for(device, Q, manual, avoid=""):
    if manual:
        return [int(x) for x in manual.split(",")]
    bad = {int(x) for x in avoid.split(",") if x.strip()}
    if bad:
        if hasattr(device, "published"):            # local fake device
            return [q for q in range(2, 40) if q not in bad][:Q]
        from qbraid.runtime.native.calibrations import qubit_costs, edge_costs, best_chain
        cal = device.get_calibrations()
        nodes = {q: c for q, c in qubit_costs(cal).items() if q not in bad}
        edges = {e: c for e, c in edge_costs(cal).items() if e[0] not in bad and e[1] not in bad}
        ch = best_chain(nodes, edges, Q)
        if not ch:
            raise SystemExit("no connected chain avoids those qubits; pass --chain by hand")
        return [int(x) for x in ch]
    try:
        ch = device.best_qubits(Q)
    except Exception as err:
        raise SystemExit(f"could not pick qubits automatically ({err}); pass --chain a,b,c,d")
    if not ch:
        raise SystemExit("device publishes no calibration; pass --chain a,b,c,d")
    return [int(x) for x in ch]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("Safety")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--device", default="aws:rigetti:qpu:cepheus-1-108q")
        p.add_argument("--qubits", type=int, default=4)
        p.add_argument("--chain", default="", help="physical qubits, e.g. 10,11,12,13")
        p.add_argument("--style", default="virtual", choices=["virtual", "physical", "logical"],
                       help="how qubits are written in the OpenQASM (see the guide)")
        p.add_argument("--format", default="qasm3", choices=["qasm3", "qiskit"],
                       help="program type handed to qBraid (qasm3 string or Qiskit circuit)")
        p.add_argument("--shots", type=int, default=10000)
        p.add_argument("--cal-shots", type=int, default=0, help="default: same as --shots")
        p.add_argument("--seed", type=int, default=7)
        p.add_argument("--targets", default="product,ghz,vqe,vqe")
        p.add_argument("--no-fold", action="store_true", help="drop the 3 fold-probe circuits")
        p.add_argument("--no-end-cal", action="store_true", help="drop the end calibration pair")
        p.add_argument("--api-key", default="")
        p.add_argument("--out", default="qmintw_hw")
        p.add_argument("--avoid", default="", help="physical qubits to keep out of the chain, e.g. 90,99")
        p.add_argument("--fold-methods", default="plain",
                       help="comma list of plain,barrier,verbatim,relay (run and foldprobe)")

    def analysis_opts(p):
        p.add_argument("--bound", default="bernstein", choices=["bernstein", "hoeffding"])
        p.add_argument("--beta", type=float, default=0.05)
        p.add_argument("--tau-loc", type=float, default=2e-3)
        p.add_argument("--eps-decl", type=float, default=0.02,
                       help="declared drift box around the published readout error")
        p.add_argument("--rel-unc", type=float, default=1.0,
                       help="relative uncertainty on published gate errors (workload references)")

    p = sub.add_parser("plan", help="list circuits and cost; no account needed")
    common(p)
    p = sub.add_parser("smoke", help="2 tiny circuits to check qubit pinning and bit order")
    common(p)
    p.add_argument("--live", action="store_true")
    p = sub.add_parser("run", help="the full run (dry unless --live)")
    common(p)
    p.add_argument("--live", action="store_true")
    p.add_argument("--no-wait", action="store_true", help="submit and exit; fetch later")
    p.add_argument("--after-screen", default="",
                   help="screen jobs file: reuse its calibration and explicit circuits, submit the rest")
    analysis_opts(p)
    p = sub.add_parser("screen", help="calibration + explicit circuits only, then the context test")
    common(p)
    p.add_argument("--live", action="store_true")
    p = sub.add_parser("foldprobe", help="which noise-amplification method survives compilation")
    common(p)
    p.add_argument("--live", action="store_true")
    p = sub.add_parser("fetch", help="collect results for a saved jobs file")
    p.add_argument("--jobs", required=True)
    p.add_argument("--api-key", default="")
    p.add_argument("--timeout", type=int, default=None)
    analysis_opts(p)
    p = sub.add_parser("analyse", help="offline analysis of a saved counts file")
    p.add_argument("--counts", required=True)
    analysis_opts(p)
    p = sub.add_parser("simulate", help="whole pipeline on a local noisy simulator")
    common(p)
    analysis_opts(p)
    p.add_argument("--sim-seed", type=int, default=1)
    p.add_argument("--sim-drift", type=float, default=0.0, help="relative readout drift over the run")
    p.add_argument("--sim-crosstalk", type=float, default=0.0)
    p.add_argument("--sim-endian", default="little", choices=["little", "big"])
    p.add_argument("--sim-p2q", type=float, default=8e-3)
    p.add_argument("--sim-misplace", default="", help="run entangling circuits on these qubits")
    p.add_argument("--sim-publish-scale", type=float, default=1.0)

    a = ap.parse_args(argv)
    def akw(a):
        return dict(bound=a.bound, beta=a.beta, tau_loc=a.tau_loc, eps_decl=a.eps_decl,
                    rel_unc=a.rel_unc)

    if a.cmd == "analyse":
        raw = json.load(open(a.counts))
        o = analyse(raw, **akw(a))
        outp = a.counts.replace("_counts.json", "") + "_analysis.json"
        json.dump(o, open(outp, "w"), indent=1, default=float)
        print(f"analysis saved to {outp}")
        return o
    if a.cmd == "simulate":
        return simulate(a)
    if a.cmd == "fetch":
        rec = json.load(open(a.jobs))
        provider, _ = connect(rec["meta"]["device"], a.api_key or None)
        raw = fetch(rec, provider, timeout=a.timeout,
                    loader=FAKE_JOBS.get if rec["meta"]["device"].startswith("fake") else None)
        outp = a.jobs.replace("_jobs.json", "") + "_counts.json"
        json.dump(raw, open(outp, "w"), indent=1)
        print(f"counts saved to {outp}   status: {raw['status']}")
        if len(raw["counts"]) == len(rec["jobs"]):
            o = analyse(raw, **akw(a))
            json.dump(o, open(outp.replace("_counts.json", "_analysis.json"), "w"),
                      indent=1, default=float)
        else:
            print("some jobs are not finished; run fetch again later")
        return raw

    cal_shots = a.cal_shots or a.shots
    targets = a.targets.split(",")
    if a.cmd == "plan":
        chain = [int(x) for x in a.chain.split(",")] if a.chain else list(range(a.qubits))
        items = build_plan(a.qubits, seed=a.seed, targets=targets,
                           fold_probe=not a.no_fold, end_cal=not a.no_end_cal)
        print_plan(items, chain, a.shots, cal_shots, a.device)
        fee, per = PRICES.get(a.device, (0.30, None))
        if per is not None:
            fp = [it for it in items if it["role"] == "cal"][:2] + fold_items(
                a.qubits, [m for m in a.fold_methods.split(",") if m and m != "plain"])
            scr = [it for it in items if it["name"] in ("cal0", "cal1", "b0") or it["name"].startswith("e")]
            rest = [it for it in items if it not in scr]
            c = lambda xs, sh: len(xs) * fee + len(xs) * sh * per
            print("\nstaged budget (credits):")
            print(f"  foldprobe  {len(fp):>2} circuits at 1000 shots  ~{100 * c(fp, 1000):,.0f}")
            print(f"  screen     {len(scr):>2} circuits at {a.shots} shots  ~{100 * c(scr, a.shots):,.0f}")
            print(f"  rest       {len(rest):>2} circuits at {a.shots} shots  ~{100 * c(rest, a.shots):,.0f}")
        cost_matrix(a.qubits, targets, not a.no_fold, not a.no_end_cal)
        first_t = next(it for it in items if it["role"] == "target")
        print(f"\n({first_t['name']} as it will be sent)\n" + to_qasm3(first_t, chain, a.style))
        return items

    provider, device = connect(a.device, a.api_key or None)
    if a.cmd == "run" and a.after_screen:
        scr = json.load(open(a.after_screen))
        a.chain = ",".join(map(str, scr["meta"]["chain"]))
    chain = _chain_for(device, a.qubits, a.chain, a.avoid)
    print(f"device {a.device}: status {device.status()}, chain {chain}")
    pub = published_calibration(device, chain)
    print(f"published readout error on chain: {pub.get('readout_error')}")
    print(f"published 2q error on chain edges: {pub.get('e2q')}")
    pr = price_of(a.device, device)
    if pr:
        print(f"price info: {pr}")

    if a.cmd == "smoke":
        Q = a.qubits
        items = [basis_spec(Q, [1] + [0] * (Q - 1), "e0", "explicit"),
                 spec("ent", "smoke", Q, [("h", (0,), None)] +
                      [("cx", (q, q + 1), None) for q in range(Q - 1)], [(full_mask(Q), 1.0)])]
        for it in items:
            print(f"\n--- {it['name']} ---\n{to_qasm3(it, chain, a.style)}")
        fee, per = PRICES.get(a.device, (0.30, 0.0))
        print(f"cost about ${2 * fee + 2 * 200 * (per or 0):.2f}")
        if not a.live:
            print("DRY RUN. add --live to submit the two smoke circuits")
            return None
        meta = dict(version=VERSION, device=a.device, Q=Q, chain=chain, style=a.style,
                    shots=200, cal_shots=200, plan=items, published=pub,
                    submitted=datetime.now(timezone.utc).isoformat())
        rec = submit(device, items, chain, a.style, 200, 200, f"{a.out}_smoke_jobs.json", meta,
                     a.format)
        print("waiting for the two jobs (this can take a while in the queue) ...", flush=True)
        raw = fetch(rec, provider, loader=FAKE_JOBS.get if a.device.startswith("fake") else None)
        json.dump(raw, open(f"{a.out}_smoke_counts.json", "w"), indent=1)
        print(f"status {raw['status']}")
        for n, c in raw["counts"].items():
            print(f"{n}: {dict(sorted(c.items(), key=lambda kv: -kv[1])[:6])}")
        ok = True
        if "e0" in raw["counts"]:
            top = max(raw["counts"]["e0"], key=raw["counts"]["e0"].get).replace(" ", "")
            want = "0" * (Q - 1) + "1"
            print(f"e0 most frequent outcome {top}; documented convention expects {want}: "
                  f"{'OK' if top == want else 'DIFFERENT (the analysis adapts, but note it)'}")
        for n, cp in raw["compiled"].items():
            info = parse_compiled(cp.get("format"), cp.get("data")) if cp else None
            if info is None:
                print(f"{n}: no compiled program returned, placement cannot be verified")
                ok = False
                continue
            good = set(info["physical"]) <= set(chain) and info["physical"]
            print(f"{n}: compiled onto physical qubits {info['physical']} "
                  f"(asked {sorted(chain)}): {'OK' if good else 'NOT PINNED'}")
            ok = ok and bool(good)
        print("\nSMOKE " + ("PASSED: safe to do the full run with these settings"
                            if ok else "NOT PASSED: see the guide before spending more"))
        return raw

    loader = FAKE_JOBS.get if a.device.startswith("fake") else None
    if a.cmd == "screen":
        items = [it for it in build_plan(a.qubits, seed=a.seed, targets=(), fold_probe=False,
                                         end_cal=False) if it["role"] in ("cal", "explicit")]
        print_plan(items, chain, a.shots, cal_shots, a.device)
        if not a.live:
            print("\nDRY RUN. add --live to submit the screen")
            return None
        meta = dict(version=VERSION, device=a.device, Q=a.qubits, chain=chain, style=a.style,
                    format=a.format, shots=a.shots, cal_shots=cal_shots, seed=a.seed,
                    plan=items, published=pub, stage="screen",
                    submitted=datetime.now(timezone.utc).isoformat())
        rec = submit(device, items, chain, a.style, a.shots, cal_shots,
                     f"{a.out}_screen_jobs.json", meta, a.format)
        print("waiting for the screen (queue time varies) ...", flush=True)
        raw = fetch(rec, provider, loader=loader)
        json.dump(raw, open(f"{a.out}_screen_counts.json", "w"), indent=1)
        return screen_report(raw, chain)

    if a.cmd == "foldprobe":
        meths = [m for m in a.fold_methods.split(",") if m]
        items = [it for it in build_plan(a.qubits, seed=a.seed, targets=(), fold_probe=False,
                                         end_cal=False) if it["role"] == "cal"]
        items += fold_items(a.qubits, meths)
        print_plan(items, chain, a.shots, cal_shots, a.device)
        for it in items:
            if it["role"] == "fold":
                print(f"\n--- {it['name']} ---\n" + to_qasm3(it, chain, a.style))
        if not a.live:
            print("DRY RUN. add --live to submit the probe")
            return None
        meta = dict(version=VERSION, device=a.device, Q=a.qubits, chain=chain, style=a.style,
                    format=a.format, shots=a.shots, cal_shots=cal_shots, seed=a.seed,
                    plan=items, published=pub, stage="foldprobe",
                    submitted=datetime.now(timezone.utc).isoformat())
        jobs, ro = {}, runtime_options_for(a.device, a.style)
        rec = dict(meta=meta, jobs=jobs, rejected={})
        for it in items:            # one at a time: a refused program must not stop the rest
            try:
                n_sh = cal_shots if it["role"] == "cal" else a.shots
                prog = to_qasm3(it, chain, a.style)
                j = device.run([prog], shots=n_sh, runtime_options=dict(ro)) if ro else device.run([prog], shots=n_sh)
                jobs[it["name"]] = str((j if isinstance(j, list) else [j])[0].id)
            except Exception as err:
                rec["rejected"][it["name"]] = f"{type(err).__name__}: {err}"[:300]
                print(f"  {it['name']}: refused before submission ({type(err).__name__}); no charge")
            json.dump(rec, open(f"{a.out}_fold_jobs.json", "w"), indent=1)
        print("waiting for the probe ...", flush=True)
        raw = fetch(rec, provider, loader=loader)
        raw["rejected"] = rec["rejected"]
        json.dump(raw, open(f"{a.out}_fold_counts.json", "w"), indent=1)
        return fold_report(raw)

    # run
    items = build_plan(a.qubits, seed=a.seed, targets=targets,
                       fold_probe=False, end_cal=not a.no_end_cal)
    if not a.no_fold:
        tail = [it for it in items if it["name"].startswith("cal") and it["name"].endswith("_end")]
        items = [it for it in items if it not in tail] + \
            fold_items(a.qubits, [m for m in a.fold_methods.split(",") if m]) + tail
    reuse = {}
    if a.after_screen:
        scr = json.load(open(a.after_screen))
        reuse = scr["jobs"]
        print(f"reusing {len(reuse)} screen circuits: {sorted(reuse)}")
    print_plan(items, chain, a.shots, cal_shots, a.device)
    if not a.live:
        print("\nDRY RUN. Nothing submitted. Add --live to spend credits.")
        return None
    meta = dict(version=VERSION, device=a.device, Q=a.qubits, chain=chain, style=a.style,
                format=a.format,
                shots=a.shots, cal_shots=cal_shots, seed=a.seed, plan=items, published=pub,
                submitted=datetime.now(timezone.utc).isoformat())
    jobs_path = f"{a.out}_jobs.json"
    if a.device.startswith("fake"):
        device.total = len(items)
    todo = [it for it in items if it["name"] not in reuse]
    rec = submit(device, todo, chain, a.style, a.shots, cal_shots, jobs_path, meta, a.format)
    if reuse:
        rec["jobs"] = {**reuse, **rec["jobs"]}
        rec["meta"]["reused_from_screen"] = sorted(reuse)
        json.dump(rec, open(jobs_path, "w"), indent=1)
    if a.no_wait:
        print(f"submitted. later:  python {Path(__file__).name} fetch --jobs {jobs_path}")
        return rec
    print("waiting for results ...", flush=True)
    raw = fetch(rec, provider, loader=loader)
    cpath = f"{a.out}_counts.json"
    json.dump(raw, open(cpath, "w"), indent=1)
    print(f"raw counts saved to {cpath}")
    if len(raw["counts"]) < len(items):
        print("some jobs did not complete; run fetch again later")
        return raw
    o = analyse(raw, **akw(a))
    json.dump(o, open(f"{a.out}_analysis.json", "w"), indent=1, default=float)
    return o


if __name__ == "__main__":
    # no command-line arguments (or running inside a notebook): use CONFIG above
    if "ipykernel" in sys.modules or len(sys.argv) == 1:
        main(_argv_from_config(CONFIG))
    else:
        main()
