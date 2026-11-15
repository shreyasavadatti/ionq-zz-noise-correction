"""
The analytic correction needs the noise strength s. On hardware s comes from
calibration and will be wrong by some percentage. How fragile is it?

Correction:  H_eff(s_assumed) = H + (s_assumed/2) sum_i [Jt_i,[Jt_i,H]]
State evolved with the TRUE s. Sweep the calibration error.
"""
import numpy as np
from qgt_analytic import op_on, expm_pauli, X, Z
from final_check import build, evolve, jz_diag, jts, n, d, H

theta = np.random.default_rng(11).uniform(0, 2*np.pi, sum(
    1 for o in build('MS')[0] if o[0] == 'u'))
ops, npar = build('MS')
theta = np.random.default_rng(11).uniform(0, 2*np.pi, npar)
JZ = jz_diag()
Jt = jts(theta, ops)
S = sum(A @ A @ H - 2*A @ H @ A + H @ A @ A for A in Jt)

print("=" * 78)
print("Sensitivity of the analytic correction to calibration error in s")
print("=" * 78)
for s_true in [0.005, 0.02]:
    rho, rho0 = evolve('MS', ops, theta, 'deph', s_true)
    E0 = float(np.real(np.trace(H @ rho0)))
    raw = float(np.real(np.trace(H @ rho))) - E0
    r2 = rho @ rho
    vd = float(np.real(np.trace(H @ r2)/np.trace(r2))) - E0
    print(f"\n  true s = {s_true},  1-lam = {1-np.linalg.eigvalsh(rho).max():.4f}")
    print(f"  unmitigated bias = {raw:+.3e}   ESD/VD bias = {vd:+.3e}")
    print(f"  {'calib error':>12} {'s assumed':>10} {'corrected bias':>16} "
          f"{'vs unmitigated':>16}")
    for f in [0.5, 0.8, 0.9, 1.0, 1.1, 1.2, 1.5, 2.0]:
        sa = s_true * f
        Heff = H + (sa/2) * S
        b = float(np.real(np.trace(Heff @ rho))) - E0
        print(f"  {100*(f-1):+11.0f}% {sa:10.4f} {b:+16.3e} "
              f"{abs(raw)/abs(b):15.1f}x")
print("\n  'vs unmitigated' > 1 means the correction still helps.")
