"""
Depth is the binding constraint, not qubit count: the correction is O(s) exact,
so the residual grows as (total accumulated error)^2. Find the usable depth.
"""
import numpy as np
import scale_check as S   # reuses calibration + machinery
from qgt_analytic import op_on, expm_pauli, X, Y, Z

n = 5


def setup_L(n, layers):
    d = 2 ** n
    edges = [(i, i + 1) for i in range(n - 1)]
    ops, p = [], 0
    for _ in range(layers):
        for q in range(n):
            for P in (X, Z):
                ops.append(('u', op_on(n, {q: P}), p)); p += 1
        for (a, b) in edges:
            ops.append(('u', op_on(n, {a: X, b: X}), p)); p += 1
            ops.append(('noise', a, b))
    _, _, _, _, ch = S.setup(n)
    return d, edges, ops, p, ch


print("=" * 82)
print(f"n={n}, TFIM, 4 seeds. MS gates = 4 x layers. Usable depth for an O(s) correction.")
print("=" * 82)
print(f"  {'layers':>7} {'MS gates':>9} {'1-lam':>8} {'raw':>10} {'VD':>10} "
      f"{'analytic':>10} {'gain':>7} {'best/4':>7}")
for L in [1, 2, 3, 4, 6, 8]:
    d, edges, ops, npar, ch = setup_L(n, L)
    H = S.hams(n, edges)['TFIM']
    rows, best = [], 0
    for s in range(4):
        th = np.random.default_rng(500 + 31*L + s).uniform(0, 2*np.pi, npar)
        rho, rho0 = S.evolve(n, d, ops, ch, th)
        E0 = float(np.real(np.trace(H @ rho0)))
        raw = abs(float(np.real(np.trace(H @ rho))) - E0)
        r2 = rho @ rho
        vd = abs(float(np.real(np.trace(H @ r2)/np.trace(r2))) - E0)
        an = abs(float(np.real(np.trace(S.heff(n, d, ops, ch, th, H) @ rho))) - E0)
        rows.append((1-np.linalg.eigvalsh(rho).max(), raw, vd, an))
        best += int(an < raw and an < vd)
    R = np.array(rows)
    print(f"  {L:>7} {4*L:>9} {R[:,0].mean():8.4f} {R[:,1].mean():10.2e} "
          f"{R[:,2].mean():10.2e} {R[:,3].mean():10.2e} "
          f"{np.median(R[:,1]/R[:,3]):7.0f}x {best:>5}/4")
print("\n  gain falls as accumulated error grows -- this sets the hardware envelope.")
