# Proof-Carrying Error Mitigation

Code, hardware data and paper for my master's thesis at Carnegie Mellon University
(Information Networking Institute), *Q-MINT-W: integrity certification for quantum
error mitigation*.

Cloud quantum services often apply error mitigation before returning a result, and
the user cannot see how it was done. This project makes the result carry its own
proof. Together with each mitigated value, the service returns an error bar and a
short dual certificate. The user checks the certificate in exact rational arithmetic
on an ordinary computer, without trusting the service, its software or its solver.

**Paper:** [paper/QMINTW_paper.pdf](paper/QMINTW_paper.pdf), in preparation for
submission to IEEE Quantum Week (QCE 2027).

## Main results

**Theory**

- The worst-case shift of a mitigated value under bounded pipeline errors is a linear
  program. Any non-negative dual vector gives a valid upper bound, so a wrong or
  dishonest solver can only make the error bar looser, never invalid.
- Readout visibility theorem. Under tensor-product readout, the first-order effect of
  the 2Q readout error rates on any mitigated parity lies in a fixed subspace of
  dimension Q+1. The other Q-1 directions cannot be seen by any test circuit and
  cannot move any result. The Q+1 basis states with at most one flipped qubit span
  the visible subspace, so they are the right test circuits, and circuits that imitate
  the target are not.

**Hardware (five runs, all numbers recomputed from saved raw counts)**

| Run | Device | Qubits | Outcome |
|---|---|---|---|
| A | Rigetti Cepheus-1-108Q | 4 | Readout crosstalk detected (one qubit misread 55% of the time when a neighbour was flipped, against 1.7% in calibration). The protocol refused to certify, as designed. |
| B | IBM ibm_fez | 4 | All four predictions fixed before the run held. Zero blind region against 0.6 to 28.7% for look-alike tests; error bars up to 57% tighter; a calibration misreport that shifted a GHZ value by 6.6 standard errors passed every look-alike test and was rejected by the basis-state tests. |
| C | IBM ibm_fez | 8, 12, 16 | Measured rank exactly Q+1 at every size. At 16 qubits, 17 test circuits replace the 65,536 a full calibration needs. |
| D1, D2 | IBM ibm_fez | 4 | Certified zero-noise extrapolation. Every certificate covered the true value. A bootstrap analysis showed the coverage relied on statistical slack, because the declared curve-fit bias was too small, and that a generic two-qubit alarm circuit stopped tracking the target after the device was recalibrated. |

## What is left

- Run the structure-matched alarm on hardware. Each target gets a known-answer copy
  with the same two-qubit gates on the same qubits, which sets the curve-fit bound from
  data instead of a declared value. It is implemented and tested in simulation, and the
  hardware job has been submitted and is waiting for compute time.
- Extend the certificate to correlated readout, which the current protocol detects but
  can only refuse.
- Repeat the runs over several days to measure stability.

## Repository layout

```
code/
  qmintw_hw.py        circuits, certificate and analysis
  run_ibm.py          one-file runner for IBM Quantum
  run_hardware.py     one-file runner for qBraid (used for run A)
  analysis/           scripts that recompute the hardware results
data/                 raw counts and analyses for every device run
  hw1/                run A (Rigetti)
  ibm_q4/             run B
  ibm_scale/          run C
  ibm_zne/            run D1
  ibm_zne100/         run D2
paper/                paper source, references and figures
  make_figs.py        regenerates every data figure from data/
```

## Reproducing the results

Requirements: Python 3.10 or newer, `numpy`, `scipy`, `matplotlib`, and `qiskit` with
`qiskit-ibm-runtime` for the IBM runner.

Recompute an IBM run from its saved counts:

```
python code/run_ibm.py analyse --counts data/ibm_q4/counts.json
python code/analysis/runD1_rederive.py
```

Regenerate the paper figures:

```
cd paper
python make_figs.py
```

Run the full pipeline on a simulated ibm_fez (no account needed):

```
python code/run_ibm.py zne --device ibm:fake_fez --chain 121,122,123,124 --live
```

To run on hardware, set `QISKIT_IBM_TOKEN` in the environment and replace
`ibm:fake_fez` with `ibm:ibm_fez`. Every command is a dry run until `--live` is added.

## Contact

Shreya Savadatti, Carnegie Mellon University. [shreyasavadatti.github.io](https://shreyasavadatti.github.io)
