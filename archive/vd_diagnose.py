"""
Is VD failing, or faithfully converging to a biased target?

VD estimates <H> in the DOMINANT EIGENVECTOR. Decisive check:
   does  Tr[H rho^2]/Tr[rho^2]  equal  <v1|H|v1> ?
If yes, VD works as designed and the bias is genuine coherent mismatch,
i.e. the dominant eigenvector's energy is worse than the raw noisy average
because the mixture term partially CANCELS the eigenvector shift.

Also test the Hahn et al. mechanism: Z errors commute through ZZ gates
(QAOA-like) but anticommute with XX (MS-like). Compare both ansaetze,
and a diagonal vs non-diagonal observable.
"""
import numpy as np
from qgt_analytic import op_on, expm_pauli, X, Y, Z

n = 5
d = 2 ** n
rng = np.random.default_rng(11)
Zs = [op_on(n, {q: Z}) for q in range(n)]
Paulis = {q: [op_on(n, {q: P}) for P in (X, Y, Z)] for q in range(n)}


def ansatz(kind):
    ops, p = [], 0
    pairs = [(i, i + 1) for i in range(n - 1)]
    if kind == 'MS':                       # XX entanglers, X and Z rotations
        for q in range(n):
            for P in (X, Z):
                ops.append(('u', op_on(n, {q: P}), p)); p += 1
        for (a, b) in pairs:
            ops.append(('u', op_on(n, {a: X, b: X}), p)); p += 1
            ops.append(('noise',))
    else:                                  # QAOA-like: ZZ entanglers, X mixer
        for (a, b) in pairs:
            ops.append(('u', op_on(n, {a: Z, b: Z}), p)); p += 1
            ops.append(('noise',))
        for q in range(n):
            ops.append(('u', op_on(n, {q: X}), p)); p += 1
    return ops, p


def evolve(ops, theta, noise, s):
    rho = np.zeros((d, d), dtype=complex); rho[0, 0] = 1.0
    rho0 = rho.copy()
    for op in ops:
        if op[0] == 'u':
            U = expm_pauli(op[1], theta[op[2]])
            rho = U @ rho @ U.conj().T; rho0 = U @ rho0 @ U.conj().T
        else:
            if noise == 'deph':
                for Zq in Zs:
                    rho = (1 - s / 2) * rho + (s / 2) * (Zq @ rho @ Zq)
            else:
                for q in range(n):
                    rho = (1 - s) * rho + (s / 3) * sum(P @ rho @ P
                                                        for P in Paulis[q])
    return rho, rho0


def obs(kind):
    H = np.zeros((d, d), dtype=complex)
    for i in range(n - 1):
        H -= op_on(n, {i: Z, i + 1: Z})
    if kind == 'nondiag':
        for i in range(n):
            H -= op_on(n, {i: X})
    return H


print("=" * 96)
print("Is VD converging to <v1|H|v1>?  (if yes, VD is fine and the target is biased)")
print("=" * 96)
print(f"{'ansatz':>7} {'obs':>8} {'noise':>6} {'|raw err|':>11} {'|VD err|':>11} "
      f"{'|<v1|H|v1> err|':>16} {'VD == v1?':>11} {'gain':>7}")

for akind in ['MS', 'QAOA']:
    ops, npar = ansatz(akind)
    theta = rng.uniform(0, 2 * np.pi, npar)
    for okind in ['diag', 'nondiag']:
        H = obs(okind)
        for noise in ['deph', 'depol']:
            s = 0.03
            rho, rho0 = evolve(ops, theta, noise, s)
            E0 = float(np.real(np.trace(H @ rho0)))
            w, V = np.linalg.eigh(rho)
            v1 = V[:, np.argmax(w)]
            E_v1 = float(np.real(v1.conj() @ H @ v1))
            r2 = rho @ rho
            E_vd = float(np.real(np.trace(H @ r2) / np.trace(r2)))
            raw = abs(float(np.real(np.trace(H @ rho))) - E0)
            print(f"{akind:>7} {okind:>8} {noise:>6} {raw:11.3e} "
                  f"{abs(E_vd-E0):11.3e} {abs(E_v1-E0):16.3e} "
                  f"{abs(E_vd-E_v1):11.2e} {raw/abs(E_vd-E0):7.2f}")

print("\n  'VD == v1?' is |VD estimate - <v1|H|v1>|. Small => VD works as designed.")
print("  'gain' > 1 means VD helps; < 1 means VD makes the estimate worse.")
