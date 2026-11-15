"""Is the calibrated-channel result seed- and Hamiltonian-independent?"""
import numpy as np
import forte_calibrated as F
from qgt_analytic import op_on, expm_pauli, X, Y, Z

n, d, edges, ops = F.n, F.d, F.edges, F.ops


def run(theta, H):
    F.theta = theta
    F.CJ = F.conj_ops()
    rho, rho0 = F.evolve(('X', 'Z', 'D'), 1.0)
    E0 = float(np.real(np.trace(H @ rho0)))
    raw = abs(float(np.real(np.trace(H @ rho))) - E0)
    r2 = rho @ rho
    vd = abs(float(np.real(np.trace(H @ r2) / np.trace(r2))) - E0)
    Heff = F.heff(('X', 'Z', 'D'), 1.0)
    # heff uses H from the module; rebuild for a custom H
    O = H.copy()
    for (Gx, Gz, Ps) in F.CJ:
        O = O + (F.par['X']/8)*(Gx@Gx@H - 2*Gx@H@Gx + H@Gx@Gx)
        O = O + (F.par['Z']/8)*(Gz@Gz@H - 2*Gz@H@Gz + H@Gz@Gz)
        for q in range(2):
            O = O - (F.par['D']/3)*sum(A@H@A - H for A in Ps[q])
    an = abs(float(np.real(np.trace(O @ rho))) - E0)
    lam = np.linalg.eigvalsh(rho).max()
    return 1-lam, raw, vd, an


H_tfim = F.H
H_heis = (sum(op_on(n, {i: P, i+1: P}) for i, _ in enumerate(edges)
              for P in (X, Y, Z))).astype(complex)
H_z = (-sum(op_on(n, {i: Z, i+1: Z}) for i, _ in enumerate(edges))).astype(complex)

print("=" * 78)
print("Seed and Hamiltonian robustness, calibrated Forte channel (scale 1.0)")
print("=" * 78)
for name, H in [('TFIM', H_tfim), ('Heisenberg', H_heis), ('diagonal ZZ', H_z)]:
    vds, ans = [], []
    print(f"\n  {name}")
    print(f"  {'seed':>5} {'1-lam':>8} {'|raw|':>10} {'|VD|':>10} {'|analytic|':>11} "
          f"{'VD gain':>8} {'an gain':>8}")
    for s in range(6):
        th = np.random.default_rng(100+s).uniform(0, 2*np.pi, len(
            [o for o in ops if o[0] == 'u']))
        il, raw, vd, an = run(th, H)
        vds.append(raw/vd); ans.append(raw/an)
        print(f"  {s:>5} {il:8.5f} {raw:10.3e} {vd:10.3e} {an:11.3e} "
              f"{raw/vd:8.2f} {raw/an:8.1f}")
    vds, ans = np.array(vds), np.array(ans)
    print(f"  VD gain  mean {vds.mean():.2f} +- {vds.std():.2f}   "
          f"hurts in {(vds<1).sum()}/{len(vds)} seeds")
    print(f"  analytic mean {ans.mean():.1f} +- {ans.std():.1f}   "
          f"helps in {(ans>1).sum()}/{len(ans)} seeds")
