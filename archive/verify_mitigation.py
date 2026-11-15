"""
Does knowing the error subspace buy anything over ESD/VD?

TEST A (symmetry verification): collective dephasing is DIAGONAL in J_z, so it
commutes with J_z. If so it cannot change the J_z sector populations, and
J_z symmetry verification / postselection detects exactly nothing.

TEST B (analytic first-order correction vs ESD/VD):
  rho_noisy ~= rho0 - (s/2) sum_i [Jt_i,[Jt_i, rho0]],  Jt_i = U_{>i} Jz U_{>i}^dag
  => corrected  rho_hat = rho_noisy + (s/2) sum_i [Jt_i,[Jt_i, rho_noisy]]  + O(s^2)
Compare energy error of:
   (1) unmitigated      Tr[H rho_noisy]
   (2) ESD/VD           Tr[H rho^2]/Tr[rho^2]        (2 copies, O(lam^-4) shots)
   (3) analytic         Tr[H rho_hat]                (needs Jt_i, i.e. the circuit)
   (4) both combined
"""
import numpy as np
from qgt_analytic import op_on, expm_pauli, X, Z


def jz_vec(n):
    idx = np.arange(2 ** n)
    b = ((idx[:, None] >> np.arange(n - 1, -1, -1)) & 1)
    return (n - 2 * b.sum(1)) / 2.0


def make_ops(n, layers, pairs):
    ops, p = [], 0
    for _ in range(layers):
        for q in range(n):
            for P in (X, Z):
                ops.append(('u', op_on(n, {q: P}), p)); p += 1
        for (a, b) in pairs:
            ops.append(('u', op_on(n, {a: X, b: X}), p)); p += 1
            ops.append(('noise',))
    return ops, p


def tfim(n, h=1.0):
    d = 2 ** n
    H = np.zeros((d, d), dtype=complex)
    for i in range(n - 1):
        H -= op_on(n, {i: Z, i + 1: Z})
    for i in range(n):
        H -= h * op_on(n, {i: X})
    return H


def run(n, ops, theta, s, JZ, exact_gauss=True):
    """Returns noisy rho, ideal rho0, and the list of Jt_i operators."""
    d = 2 ** n
    dj = JZ[:, None] - JZ[None, :]
    damp = np.exp(-0.5 * s * dj ** 2)
    Jz = np.diag(JZ).astype(complex)

    rho = np.zeros((d, d), dtype=complex); rho[0, 0] = 1.0
    rho0 = rho.copy()
    suffix = []            # (index of noise point, running unitary AFTER it)
    Us = []
    for op in ops:
        if op[0] == 'u':
            U = expm_pauli(op[1], theta[op[2]])
            rho = U @ rho @ U.conj().T
            rho0 = U @ rho0 @ U.conj().T
            for k in range(len(Us)):
                Us[k] = U @ Us[k]
        else:
            rho = rho * damp if exact_gauss else rho
            Us.append(np.eye(d, dtype=complex))
    Jts = [Uk @ Jz @ Uk.conj().T for Uk in Us]
    return rho, rho0, Jts


def dbl_comm(A, R):
    return A @ A @ R - 2 * A @ R @ A + R @ A @ A


n, layers = 5, 1
pairs = [(i, i + 1) for i in range(n - 1)]
ops, npar = make_ops(n, layers, pairs)
JZ = jz_vec(n)
H = tfim(n)
rng = np.random.default_rng(11)
theta = rng.uniform(0, 2 * np.pi, npar)

print("=" * 84)
print("TEST A: does collective dephasing change the J_z sector populations?")
print("=" * 84)
rho, rho0, Jts = run(n, ops, theta, 0.05, JZ)
sectors = sorted(set(JZ))
print(f"  {'J_z':>6} {'ideal pop':>12} {'noisy pop':>12} {'difference':>13}")
maxd = 0.0
for J in sectors:
    m = (JZ == J)
    pi_, pn = float(np.real(np.trace(rho0[np.ix_(m, m)]))), \
              float(np.real(np.trace(rho[np.ix_(m, m)])))
    maxd = max(maxd, abs(pi_ - pn))
    print(f"  {J:6.1f} {pi_:12.8f} {pn:12.8f} {pi_-pn:13.3e}")
print(f"\n  max population change = {maxd:.3e}")
print("  => J_z symmetry verification detects "
      f"{'NOTHING' if maxd < 1e-12 else 'something'}: the noise commutes with J_z.")

print("\n" + "=" * 84)
print("TEST B: analytic subspace correction vs ESD/VD")
print("=" * 84)
E0 = float(np.real(np.trace(H @ rho0)))
print(f"  ideal energy = {E0:.8f}\n")
print(f"  {'s':>7} {'1-lam':>8} {'unmitigated':>13} {'ESD/VD':>13} "
      f"{'analytic':>13} {'combined':>13}")
for s in [0.005, 0.01, 0.02, 0.05, 0.10]:
    rho, rho0, Jts = run(n, ops, theta, s, JZ)
    w = np.linalg.eigvalsh(rho)
    lam = w.max()
    e_raw = float(np.real(np.trace(H @ rho))) - E0
    r2 = rho @ rho
    e_vd = float(np.real(np.trace(H @ r2) / np.trace(r2))) - E0
    # analytic correction applied to the NOISY state (no ideal-state cheating)
    corr = rho + (s / 2) * sum(dbl_comm(J, rho) for J in Jts)
    corr = corr / np.trace(corr)
    e_an = float(np.real(np.trace(H @ corr))) - E0
    c2 = corr @ corr
    e_cb = float(np.real(np.trace(H @ c2) / np.trace(c2))) - E0
    print(f"  {s:7.3f} {1-lam:8.4f} {e_raw:13.2e} {e_vd:13.2e} "
          f"{e_an:13.2e} {e_cb:13.2e}")

print("\n  (values are signed energy error; closer to 0 is better)")
