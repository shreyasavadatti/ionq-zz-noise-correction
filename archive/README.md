# Earlier scripts

The scripts in this directory come from the earlier stages of the project described in
Section 2 of the write-up. They are kept so that the history of the work can be checked,
including the results that did not hold up, but they are not needed to run the current
method.

The `qgt_*.py` scripts test the original idea of a noise-deformed quantum geometric tensor.
They include the argument that the quantum Fisher information is not differentiable in this
setting, and the noise-aware natural gradient optimizer, which did not outperform standard
methods.

`verify_A.py`, `verify_CD.py`, `verify_E.py`, `verify_drift.py`, `seed_check.py`,
`scale_check.py`, `depth_check.py`, `trunc_energy.py`, `calib_sensitivity.py` and
`final_check.py` validate the first-order observable correction for the Mølmer-Sørensen gate
across seeds, Hamiltonians, system sizes, circuit depths and calibration errors.

`fastsim.py`, `fullphys.py`, `mixed_noise.py` and `forte_calibrated.py` are the density-matrix
simulators and noise models used in those studies.

`vd_control.py`, `vd_diagnose.py` and `verify_mitigation.py` compare the method with virtual
distillation and related techniques. They include the checks that led to the retraction of an
earlier claim about virtual distillation under dephasing.

`channel.py` fits the documented depolarizing model to an earlier 5-qubit run on IonQ's
simulator. Because it imports `rehearsal.py`, it should be run from the repository root with
`PYTHONPATH=. python3 archive/channel.py`.
