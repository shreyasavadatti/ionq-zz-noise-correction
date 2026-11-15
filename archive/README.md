# Earlier scripts

These scripts come from the earlier stages of the project described in Section 2 of the
write-up. They are kept so that the history of the work, including the results that did
not survive, can be checked. They are not needed to run the current method.

- `qgt_*.py`: tests of the original noise-deformed quantum geometric tensor idea, including
  the non-differentiability argument for the quantum Fisher information and the
  noise-aware natural gradient optimizer that did not outperform standard methods.
- `verify_A.py`, `verify_CD.py`, `verify_E.py`, `verify_drift.py`, `seed_check.py`, `scale_check.py`, `depth_check.py`, `trunc_energy.py`,
  `calib_sensitivity.py`, `final_check.py`: validation of the first-order observable
  correction for the Mølmer-Sørensen gate across seeds, Hamiltonians, system sizes,
  depths and calibration errors.
- `fastsim.py`, `fullphys.py`, `mixed_noise.py`, `forte_calibrated.py`: density-matrix
  simulators and noise models used in those studies.
- `vd_control.py`, `vd_diagnose.py`, `verify_mitigation.py`: comparisons with virtual
  distillation and related methods, including the checks that led to the retraction of an
  earlier claim about virtual distillation under dephasing.
- `channel.py`: fit of the documented depolarizing model to an earlier 5-qubit run on
  IonQ's simulator. It imports `rehearsal.py`, so run it from the repository root with
  `PYTHONPATH=. python3 archive/channel.py`.
