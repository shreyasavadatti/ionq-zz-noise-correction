"""
CROSSOVER TEST. Real hardware noise is a mixture.

Pauli channel per qubit per noise point, total error probability p held FIXED,
with fraction f of that error depolarising and (1-f) pure dephasing:
    p_X = p_Y = p*f/3,    p_Z = p*f/3 + p*(1-f)
f=0 -> pure dephasing.  f=1 -> uniform depolarising.  Total error rate = p always.

Question: at what f does VD stop hurting?

Also generalises the analytic correction to ANY Pauli noise:
    rho ~= rho0 + sum_{i,k} p_k (Pt_ik rho0 Pt_ik - rho0),   Pt_ik = U_{>i} P_k U_{>i}^dag
and since Pauli conjugation is self-adjoint,
    H_eff = H - sum_{i,k} p_k (Pt_ik H Pt_ik - H)      [single copy, modified observable]
"""
import numpy as np
from qgt_analytic import op_on, expm_pauli, X, Y, Z

n, d = 5, 32
edges = [(i, i + 1) for i in range(n - 1)]
PAULI = [X, Y, Z]


def build(layers=2):
    ops, p = [], 0
    for _ in range(layers):
        for q in range(n):
            for P in (X, Z):
                ops.append(('u', op_on(n, {q: P}), p)); p += 1
        for (a, b) in edges:
            ops.append(('u', op_on(n, {a: X, b: X}), p)); p += 1
            ops.append(('noise',))
    return ops, p


ops, npar = build()
theta = np.random.default_rng(11).uniform(0, 2 * np.pi, npar)
H = (-sum(op_on(n, {i: Z, i + 1: Z}) for i, _ in enumerate(edges))
     - sum(op_on(n, {i: X}) for i in range(n))).astype(complex)
LOC = [[op_on(n, {q: P}) for P in PAULI] for q in range(n)]


def probs(p, f):
    return [p * f / 3, p * f / 3, p * f / 3 + p * (1 - f)]   # X, Y, Z


def evolve(p, f):
    px, py, pz = probs(p, f)
    pk = [px, py, pz]
    rho = np.zeros((d, d), dtype=complex); rho[0, 0] = 1.0
    rho0 = rho.copy()
    for op in ops:
        if op[0] == 'u':
            U = expm_pauli(op[1], theta[op[2]])
            rho = U @ rho @ U.conj().T; rho0 = U @ rho0 @ U.conj().T
        else:
            for q in range(n):
                new = (1 - sum(pk)) * rho
                for k in range(3):
                    new = new + pk[k] * (LOC[q][k] @ rho @ LOC[q][k])
                rho = new
    return rho, rho0


def conj_paulis():
    """Pt_ik = U_{>i} P_k U_{>i}^dag for every noise point i, qubit q, Pauli k."""
    Us, out = [], []
    for op in ops:
        if op[0] == 'u':
            U = expm_pauli(op[1], theta[op[2]])
            for j in range(len(Us)):
                Us[j] = U @ Us[j]
        else:
            Us.append(np.eye(d, dtype=complex))
    for Ui in Us:
        out.append([[Ui @ LOC[q][k] @ Ui.conj().T for k in range(3)]
                    for q in range(n)])
    return out


PT = conj_paulis()


def h_eff(p, f):
    pk = probs(p, f)
    S = np.zeros((d, d), dtype=complex)
    for pt in PT:
        for q in range(n):
            for k in range(3):
                A = pt[q][k]
                S = S + pk[k] * (A @ H @ A - H)
    return H - S


print("=" * 86)
print("Crossover: at what depolarising fraction does VD stop hurting?")
print("total per-qubit error probability held fixed")
print("=" * 86)
for p in [0.004, 0.01]:
    print(f"\n### p = {p} per qubit per noise point")
    print(f"  {'f (depol)':>10} {'1-lam':>8} {'|raw|':>10} {'|VD|':>10} "
          f"{'|analytic|':>11} {'VD gain':>9} {'an. gain':>9}")
    prev = None
    for f in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
        rho, rho0 = evolve(p, f)
        E0 = float(np.real(np.trace(H @ rho0)))
        lam = np.linalg.eigvalsh(rho).max()
        raw = abs(float(np.real(np.trace(H @ rho))) - E0)
        r2 = rho @ rho
        vd = abs(float(np.real(np.trace(H @ r2) / np.trace(r2))) - E0)
        an = abs(float(np.real(np.trace(h_eff(p, f) @ rho))) - E0)
        g = raw / vd
        print(f"  {f:10.1f} {1-lam:8.4f} {raw:10.3e} {vd:10.3e} {an:11.3e} "
              f"{g:9.2f} {raw/an:9.1f}")
        if prev is not None and (prev - 1) * (g - 1) < 0:
            fx = f - 0.1 * (g - 1) / (g - prev)
            print(f"  {'':>10} --- VD crosses gain = 1 near f = {fx:.2f} ---")
        prev = g

print("\n  VD gain > 1: VD helps.  < 1: VD makes the estimate worse.")
print("  'an. gain' = unmitigated error / analytic-correction error.")
