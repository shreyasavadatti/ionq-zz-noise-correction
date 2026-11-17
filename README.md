# Learning and inverting the error of a trapped-ion ZZ gate

This repository contains the code, data and write-up for a noise-aware observable correction
designed for the native two-qubit gate of IonQ's trapped-ion processors,
ZZ(θ) = exp(−iπθ Z⊗Z). The write-up is available as [paper/writeup.pdf](paper/writeup.pdf).

## Overview

Noise in a quantum circuit shifts measured expectation values away from their ideal values.
This project asks how cheaply that shift can be removed when the physics of the hardware gate
is known.

In a physically motivated model of the trapped-ion ZZ gate, the main sources of error commute
with the gate. These are dephasing of each ion, dephasing of the ion pair, a miscalibrated
rotation angle and a small depolarizing component. Two consequences follow from this
structure.

First, the error model is small enough to be learned without twirling. It has four parameters
per gate angle, and three short families of two-qubit circuits, each applying the gate k
times, isolate all four of them in closed form. The coherent angle error appears directly as a
phase slope, rather than being converted into incoherent noise as it would be under Pauli
twirling.

Second, the resulting bias can be removed by measuring a modified observable. A first-order
expansion of the noisy circuit yields an operator H_eff whose expectation on the noisy state
equals the ideal ⟨H⟩ up to second-order terms. This operator is measured on the unchanged
circuit, using a small number of additional measurement bases.

## Results to date

### On IonQ Forte

I ran the method on IonQ Forte (`qpu.forte-1`) on 17 November 2026.

The learning circuits showed that ZZ(0.1) over-rotates by about 4% per gate, roughly 0.0039
turns. The incoherent error is small and grows with the angle, about 0.20% per gate at
θ = 0.1 and 0.45% at θ = 0.2, and dephasing is consistent with zero. The details are in
[results/forte1_zzchar_2026-11-17.md](results/forte1_zzchar_2026-11-17.md).

I then ran an 8-layer, 5-qubit TFIM circuit with 32 ZZ(0.1) gates:

| Estimator | Bias against the exact energy |
|---|---|
| raw | −0.390 ± 0.041 |
| raw + readout mitigation | −0.348 ± 0.041 |
| ZNE + readout mitigation | −0.184 ± 0.065 |
| corrected observable + readout mitigation | −0.170 ± 0.045 |

The correction moved the energy by almost exactly the amount its model predicted and halved
the bias, which matches ZNE with a smaller error bar. However, the circuit had about twice as
much error as the model predicted, so about half of the error is not described by a model
learned on one ion pair. The details are in
[results/forte1_demo_2026-11-17.md](results/forte1_demo_2026-11-17.md).

### What I am working on now

I am trying to find where the rest of the error comes from. The four explanations I am testing
are different errors on the other ion pairs, crosstalk onto neighbouring ions, single-qubit
gate error above the published value, and drift between the morning and afternoon runs. The
first step is to run short learning circuits on every ion pair inside a 5-qubit circuit, and
then to recompute the correction for the demonstration data I already have. Section 7.3 of the
write-up describes the plan.

### In simulation

The learning procedure recovers the error parameters without bias. Across 40 simulated
repetitions of the 20-circuit learning experiment, every parameter is recovered to within
roughly 15 to 30% of its value, and a coherent over-rotation of 1% is resolved at about five
standard deviations. These results are recorded in
[results/learner_check.txt](results/learner_check.txt).

In shallow circuits the correction performs comparably to zero-noise extrapolation, and in
deeper circuits it performs better. On 5-qubit circuits with learned error parameters, the
corrected observable has 6 to 15 times less bias than the raw measurement. At 40 ZZ gates its
median bias is between 1.7 and 4 times smaller than that of zero-noise extrapolation, and this
holds on every circuit tested.

The correction also continues to work when the gate is miscalibrated. Gate folding cannot
amplify a coherent over-rotation, so zero-noise extrapolation degrades as the over-rotation
grows and eventually performs worse than applying no mitigation at all. The correction avoids
this problem because it inverts the learned shift directly.

Before using hardware, I ran the learning experiment through IonQ's cloud simulator with the
`forte-1` noise model. The learner correctly found a purely depolarizing error of about 1.2%
per gate that did not change with the gate angle. Real Forte turned out to be quite
different. The details are in
[results/ionq_simulator_zzchar.md](results/ionq_simulator_zzchar.md).

<p align="center">
  <img src="paper/figures/fig_depth.png" width="45%">
  <img src="paper/figures/fig_coherent.png" width="45%">
</p>

## Repository layout

| Path | Contents |
|---|---|
| `zzchar.py` | The learning experiment, which builds, submits and fits the three circuit families and writes `zz_channel.json`. |
| `rehearsal.py` | The 5-qubit demonstration, comparing raw, readout-mitigated, ZNE and corrected estimates against the exact energy. It reads `zz_channel.json` if that file is present. |
| `zzmodel_sim.py` | An exact density-matrix study of the method on 5 qubits using learned parameters. |
| `check_learner.py` | Repeated simulated learning experiments on a known channel. |
| `make_figures.py` | Produces every figure in the write-up, together with `results/simulation_summary.json`. |
| `paper/` | The LaTeX source, PDF and figures of the write-up. |
| `results/` | IonQ simulator results with their job identifiers, and the saved outputs of the simulation scripts. |
| `archive/` | Scripts from earlier stages of the project, including those behind results that were later retracted. |

## Running the code

```bash
pip install -r requirements.txt

# Local checks, which need no account
python3 zzchar.py plan
python3 check_learner.py
python3 zzmodel_sim.py --seeds 12
python3 make_figures.py

# IonQ's cloud simulator, which is free but needs an API key
export IONQ_API_KEY=...
python3 zzchar.py submit
python3 zzchar.py collect
python3 rehearsal.py plan --only-zz --zz-angle 0.1 --layers 8
python3 rehearsal.py submit --only-zz --zz-angle 0.1 --layers 8 --total 9000
python3 rehearsal.py collect
```

If a job fails, for example with `TooManyShots`, `python3 rehearsal.py resubmit` sends it
again in smaller pieces, and `collect` combines the pieces.

To run on hardware, add `--backend qpu.forte-1` to the two `submit` commands. Both scripts
print the expected cost and ask for confirmation before submitting anything. The learning
experiment and the demonstration should be run on the same day, so that the learned parameters
describe the state of the device at the time of the demonstration.

## Cost

The learning experiment uses 20 circuits and costs about $560. The 8-layer demonstration used
11 jobs and about 22,000 shots. These figures assume IonQ's minimum charge of $25.79 per
circuit with debiasing off, together with estimated per-gate rates. Both scripts print their
estimate before submitting, and the total should be checked against IonQ's resource
estimator. Because hardware support for
negative ZZ angles has not yet been confirmed, each ZZ(−θ) is sent as GPI(0) ZZ(θ) GPI(0) on
one of the two ions, which is an exact identity; the `--allow-negative-zz` flag turns this
off.

## Limitations

The correction is first order in the gate error, and it remains accurate up to a few tens of
two-qubit gates at error rates near 1%. The error model assumes that the dominant errors
commute with the gate, remain on the two target ions and are stable over the course of an
experiment. The first hardware demonstration suggests that at least one of these assumptions
does not hold in a 5-qubit circuit. A direct comparison
with tensor-network error mitigation on the same circuits has not yet been carried out. These
points are discussed further in Section 8 of the write-up.

## Acknowledgments

I thank IonQ for research credits provided through the IonQ research credits program, and
Dr. Vadim Karpusenko of IonQ for his help with the allocation and for his feedback on an
earlier report on this work.

## License

This project is released under the MIT License. See [LICENSE](LICENSE).
