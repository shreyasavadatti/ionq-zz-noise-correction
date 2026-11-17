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

All of the results below come from local simulation or from IonQ's cloud simulator. Hardware
runs on IonQ Forte have been prepared and costed within the project's research-credit
allocation.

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

Finally, the learning experiment has been run end to end through IonQ's cloud service using
the `forte-1` noise model. The learner correctly identified a purely depolarizing error of
about 1.2% per gate that did not vary with the gate angle. The details are in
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
python3 rehearsal.py plan --only-zz --keep-zz 16
python3 rehearsal.py submit --only-zz --keep-zz 16 --total 13000
python3 rehearsal.py collect
```

To run on hardware, add `--backend qpu.forte-1` to the two `submit` commands. Both scripts
print the expected cost and ask for confirmation before submitting anything. The learning
experiment and the demonstration should be run on the same day, so that the learned parameters
describe the state of the device at the time of the demonstration.

## Hardware plan

| Experiment | Circuits | Approximate cost |
|---|---|---|
| ZZ-gate learning at θ = 0.1 and 0.2 turns | 20 | about $560 |
| 5-qubit demonstration, with the raw bias resolved at five standard errors | 12 | about $1,000 to $1,750 |

These costs assume IonQ's minimum charge of $25.79 per circuit with debiasing off, together
with estimated per-gate rates. Both scripts print their estimate before submitting, and the
total should be checked against IonQ's resource estimator. Because hardware support for
negative ZZ angles has not yet been confirmed, each ZZ(−θ) is sent as GPI(0) ZZ(θ) GPI(0) on
one of the two ions, which is an exact identity; the `--allow-negative-zz` flag turns this
off.

## Limitations

The correction is first order in the gate error, and it remains accurate up to a few tens of
two-qubit gates at error rates near 1%. The error model assumes that the dominant errors
commute with the gate, remain on the two target ions and are stable over the course of an
experiment, and the hardware run is designed to test these assumptions. A direct comparison
with tensor-network error mitigation on the same circuits has not yet been carried out. These
points are discussed further in Section 8 of the write-up.

## Acknowledgments

I thank IonQ for research credits provided through the IonQ research credits program, and
Dr. Vadim Karpusenko of IonQ for his help with the allocation and for his feedback on an
earlier report on this work.

## License

This project is released under the MIT License. See [LICENSE](LICENSE).
