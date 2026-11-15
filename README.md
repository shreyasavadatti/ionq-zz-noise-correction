# Learning and inverting the error of a trapped-ion ZZ gate

This repository contains the code, data and write-up for a noise-aware observable
correction designed for the native two-qubit gate of IonQ's trapped-ion processors,
ZZ(θ) = exp(−iπθ Z⊗Z).

**Write-up:** [paper/writeup.pdf](paper/writeup.pdf)

## The idea in brief

Noise in a quantum circuit shifts measured expectation values away from their ideal
values. This project asks how cheap it can be to remove that shift when the physics of
the hardware gate is known.

In a physically motivated model of the trapped-ion ZZ gate, the main errors (dephasing of
each ion, dephasing of the ion pair, a miscalibrated rotation angle and a small
depolarizing part) all commute with the gate. Two consequences follow.

1. **The error model is small and can be learned without twirling.** It has four
   parameters per gate angle. Three short families of two-qubit circuits, each applying
   the gate k times, isolate all four in closed form. The coherent angle error appears
   directly as a phase slope, rather than being converted into incoherent noise as it
   would be under Pauli twirling.
2. **The bias can be removed with a modified observable.** A first-order expansion of
   the noisy circuit gives an operator H_eff whose expectation on the noisy state equals
   the ideal ⟨H⟩ up to second-order terms. It is measured on the unchanged circuit, in a
   few additional measurement bases.

## Results so far

All results below are from simulation or from IonQ's cloud simulator. Hardware runs on
IonQ Forte are prepared and costed, and will start once the project's spending limit is
activated.

- **Learning works and is unbiased.** In 40 simulated repetitions of the 32-circuit
  learning experiment, every parameter is recovered without bias, to 20 to 30% of its
  value, and a 1% coherent over-rotation is resolved at about five standard deviations
  ([results/learner_check.txt](results/learner_check.txt)).
- **The correction matches ZNE in shallow circuits and beats it in deeper ones.** On
  5-qubit circuits with learned error parameters, the corrected observable has 6 to 15
  times less bias than raw measurement. At 40 ZZ gates its median bias is 1.7 to 4 times
  smaller than that of zero-noise extrapolation, on every circuit tested.
- **It keeps working when the gate is miscalibrated.** Gate folding cannot amplify a
  coherent over-rotation, so ZNE degrades and eventually does worse than no mitigation.
  The correction inverts the learned shift directly.
- **End to end on IonQ's simulator.** The learning experiment ran through IonQ's cloud
  service with the `forte-1` noise model. The learner correctly reported a purely
  depolarizing error of about 1.2% per gate, constant across gate angles
  ([results/ionq_simulator_zzchar.md](results/ionq_simulator_zzchar.md)).

<p align="center">
  <img src="paper/figures/fig_depth.png" width="45%">
  <img src="paper/figures/fig_coherent.png" width="45%">
</p>

## Repository layout

| Path | Contents |
|---|---|
| `zzchar.py` | The learning experiment: builds, submits and fits the three circuit families. Writes `zz_channel.json`. |
| `rehearsal.py` | The 5-qubit demonstration: raw, readout-mitigated, ZNE and corrected estimates against the exact energy. Reads `zz_channel.json` if present. |
| `zzmodel_sim.py` | Exact density-matrix study of the method on 5 qubits, with learned parameters. |
| `check_learner.py` | Repeated simulated learning experiments on a known channel. |
| `make_figures.py` | Produces every figure in the write-up and `results/simulation_summary.json`. |
| `paper/` | LaTeX source, PDF and figures of the write-up. |
| `results/` | IonQ simulator results with job identifiers, and the saved outputs of the simulation scripts. |
| `archive/` | Scripts from earlier stages of the project, including the results that were later retracted. |

## Running it

```bash
pip install -r requirements.txt

# Local checks, no account needed
python3 zzchar.py plan
python3 check_learner.py
python3 zzmodel_sim.py --seeds 12
python3 make_figures.py

# On IonQ's cloud simulator (free); needs an API key
export IONQ_API_KEY=...
python3 zzchar.py submit
python3 zzchar.py collect
python3 rehearsal.py plan --only-zz --keep-zz 16
python3 rehearsal.py submit --only-zz --keep-zz 16 --total 13000
python3 rehearsal.py collect
```

To run on hardware, add `--backend qpu.forte-1` to the two `submit` commands. Both
scripts print the expected cost and ask for confirmation before submitting. Run the
learning experiment and the demonstration on the same day, so that the learned
parameters describe the device at the time of the demonstration.

## Hardware plan

| Experiment | Circuits | Approximate cost |
|---|---|---|
| ZZ-gate learning at θ = 0.1 and 0.2 turns | 32 | $400 |
| 5-qubit demonstration, raw bias resolved at five standard errors | 12 | $800 to $1,400 |

## Limitations

The correction is first order in the gate error and is accurate up to a few tens of
two-qubit gates at error rates near 1%. The error model assumes that the dominant errors
commute with the gate, stay on the two target ions and are stable during an experiment;
the hardware run is designed to test this. A direct comparison with tensor-network error
mitigation on the same circuits is still to be done. These points are discussed in
Section 8 of the write-up.

## Acknowledgments

I thank IonQ for research credits provided through the IonQ research credits program, and
Dr. Vadim Karpusenko of IonQ for his help with the allocation and for his feedback on an
earlier report on this work.

## License

MIT. See [LICENSE](LICENSE).
