"""
Tests the STRUCTURE of the claimed formula:
    Q^noisy = Q^ideal - sum_i lambda_i * M^(i) + O(lambda^2)

Three questions, independent of how S and C are defined:
  (1) Code validation: with noise ONLY at the end of the circuit, the
      data-processing inequality forces the correction to be negative
      semidefinite. If it isn't, the simulator is wrong.
  (2) Additivity: is M(all gates noisy) = sum_i M(only gate i noisy)?
      This is exactly the "sum over i" in the proposal.
  (3) Rank: is each per-gate M^(i) rank-1? Only then can it be written
      as an outer product S_ij C_ik.
"""
import numpy as np
from qgt_lambda_test import (op_on, expm_pauli, sld_qfi, X, Z, I2)


def build(n, layers, pairs, noise_gate_ids=None, noise_at_end_only=False):
    """noise_gate_ids: set of MS-gate indices that carry dephasing (None = all)."""
    ops, p, ms_id = [], 0, 0
    for L in range(layers):
        for q in range(n):
            for P in (X, Z):
                ops.append(('u', op_on(n, {q: P}), p)); p += 1
        for (a, b) in pairs:
            ops.append(('u', op_on(n, {a: X, b: X}), p)); p += 1
            if not noise_at_end_only:
                if noise_gate_ids is None or ms_id in noise_gate_ids:
                    ops.append(('deph', (a, b)))
            ms_id += 1
    if noise_at_end_only:
        ops.append(('deph', tuple(range(n))))
    return ops, p, ms_id


def run(n, ops, nparams, theta, lam):
    d = 2 ** n
    rho = np.zeros((d, d), dtype=complex); rho[0, 0] = 1.0
    drho = [np.zeros((d, d), dtype=complex) for _ in range(nparams)]
    for op in ops:
        if op[0] == 'u':
            _, G, idx = op
            U = expm_pauli(G, theta[idx]); Ud = U.conj().T
            rho = U @ rho @ Ud
            for j in range(nparams):
                drho[j] = U @ drho[j] @ Ud
            drho[idx] = drho[idx] + (-0.5j) * (G @ rho - rho @ G)
        else:
            if lam <= 0:
                continue
            pz = lam / 2.0
            for q in op[1]:
                K0 = np.sqrt(1 - pz) * np.eye(d, dtype=complex)
                K1 = np.sqrt(pz) * op_on(n, {q: Z})
                rho = K0 @ rho @ K0.conj().T + K1 @ rho @ K1.conj().T
                for j in range(nparams):
                    drho[j] = K0 @ drho[j] @ K0.conj().T + K1 @ drho[j] @ K1.conj().T
    return rho, drho


def correction(n, ops, nparams, theta, F0, lam=1e-5):
    """M = -(F(lam) - F(0)) / lam, the first-order deformation."""
    rho, drho = run(n, ops, nparams, theta, lam)
    return -(sld_qfi(rho, drho) - F0) / lam


def main():
    rng = np.random.default_rng(7)
    n, layers = 4, 2
    pairs = [(0, 1), (2, 3), (1, 2)]

    ops_all, nparams, n_ms = build(n, layers, pairs)
    theta = rng.uniform(0, 2 * np.pi, nparams)
    rho0, drho0 = run(n, ops_all, nparams, theta, 0.0)
    F0 = sld_qfi(rho0, drho0)

    # ---- (1) code validation: noise only at the end must give NSD correction
    ops_end, _, _ = build(n, layers, pairs, noise_at_end_only=True)
    M_end = correction(n, ops_end, nparams, theta, F0)
    ev = np.linalg.eigvalsh((M_end + M_end.T) / 2)
    print("(1) noise at END only  -> M must be POSITIVE semidef (since Q loses)")
    print(f"    min eig of M_end = {ev.min():.4e}   "
          f"{'PASS (DPI respected)' if ev.min() > -1e-6 else 'FAIL'}\n")

    # ---- (2) additivity of per-gate corrections
    M_all = correction(n, ops_all, nparams, theta, F0)
    M_sum = np.zeros_like(M_all)
    per_gate = []
    for i in range(n_ms):
        ops_i, _, _ = build(n, layers, pairs, noise_gate_ids={i})
        Mi = correction(n, ops_i, nparams, theta, F0)
        per_gate.append(Mi)
        M_sum += Mi
    rel = np.linalg.norm(M_all - M_sum) / np.linalg.norm(M_all)
    print("(2) additivity  M(all gates) =?= sum_i M(gate i)")
    print(f"    ||M_all||       = {np.linalg.norm(M_all):.6f}")
    print(f"    ||sum_i M_i||   = {np.linalg.norm(M_sum):.6f}")
    print(f"    relative error  = {rel:.3e}   "
          f"{'PASS' if rel < 1e-3 else 'FAIL'}\n")

    # ---- (3) rank of each per-gate correction
    print("(3) rank structure of each per-gate M^(i)  (rank 1 => S_ij C_ik form)")
    print(f"    {'gate':>5} {'||M_i||':>10} {'min eig':>12} "
          f"{'top-1 frac':>11} {'eff. rank':>10}")
    for i, Mi in enumerate(per_gate):
        w = np.linalg.eigvalsh((Mi + Mi.T) / 2)
        aw = np.sort(np.abs(w))[::-1]
        top1 = aw[0] / aw.sum()
        eff = int((aw > 1e-6 * aw[0]).sum())
        print(f"    {i:>5} {np.linalg.norm(Mi):10.5f} {w.min():12.3e} "
              f"{top1:11.3f} {eff:10d}")

    print("\n(4) sign structure of the full correction")
    w = np.linalg.eigvalsh((M_all + M_all.T) / 2)
    print(f"    eigenvalues of M_all: min={w.min():.4e}  max={w.max():.4e}")
    print(f"    number of negative eigenvalues: {(w < -1e-6).sum()} / {len(w)}")
    print("    (negative eigenvalue of M = dephasing INCREASES the metric "
          "in that direction)")


if __name__ == "__main__":
    main()
