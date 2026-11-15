"""
Why does the per-gate sum fail for the SLD QFI, and does a different
(measurable) metric fix it?

Hypothesis: the SLD QFI has denominators (p_m + p_n) with eigenvalues
p ~ O(lambda). That produces terms like lam_i*lam_j/(lam_i+lam_j), which are
homogeneous of degree 1 in lambda (so a uniform sweep looks linear) but are
NOT additive over gates. If so, the SLD QFI is O(lambda)-homogeneous but not
differentiable at lambda = 0, and "sum_i lambda_i M^(i)" cannot exist.

The Hilbert-Schmidt / overlap metric  g_jk = Tr[d_j rho  d_k rho]  is a
polynomial in rho, hence analytic in lambda, and is what an overlap-based
(SWAP-test / randomized-measurement) QNG protocol actually estimates.
"""
import numpy as np
from qgt_lambda_test import op_on, expm_pauli, sld_qfi, X, Z
from qgt_structure_test import build, run


def hs_metric(rho, drho):
    n = len(drho)
    g = np.zeros((n, n))
    for j in range(n):
        for k in range(j, n):
            g[j, k] = g[k, j] = np.real(np.trace(drho[j] @ drho[k]))
    return g


def corr(n, ops, npar, theta, base, metric, lam=1e-5):
    rho, drho = run(n, ops, npar, theta, lam)
    return -(metric(rho, drho) - base) / lam


def additivity(n, layers, pairs, theta, metric, label, lam=1e-5):
    ops_all, npar, n_ms = build(n, layers, pairs)
    rho0, drho0 = run(n, ops_all, npar, theta, 0.0)
    base = metric(rho0, drho0)
    M_all = corr(n, ops_all, npar, theta, base, metric, lam)
    M_sum = np.zeros_like(M_all)
    ranks = []
    for i in range(n_ms):
        ops_i, _, _ = build(n, layers, pairs, noise_gate_ids={i})
        Mi = corr(n, ops_i, npar, theta, base, metric, lam)
        M_sum += Mi
        w = np.sort(np.abs(np.linalg.eigvalsh((Mi + Mi.T) / 2)))[::-1]
        ranks.append((int((w > 1e-6 * w[0]).sum()), w[0] / w.sum()))
    rel = np.linalg.norm(M_all - M_sum) / np.linalg.norm(M_all)
    ev = np.linalg.eigvalsh((M_all + M_all.T) / 2)
    print(f"  {label}")
    print(f"    ||M_all|| = {np.linalg.norm(M_all):.6f}   "
          f"||sum_i M_i|| = {np.linalg.norm(M_sum):.6f}")
    print(f"    additivity rel. error = {rel:.3e}  "
          f"{'PASS' if rel < 1e-3 else 'FAIL'}")
    print(f"    M_all eigenvalues: min={ev.min():.3e} max={ev.max():.3e}  "
          f"({(ev < -1e-6).sum()} negative)")
    print(f"    per-gate effective ranks: {[r[0] for r in ranks]}")
    print(f"    per-gate top-eigenvalue fraction: "
          f"{[round(r[1],3) for r in ranks]}")
    return rel


def main():
    rng = np.random.default_rng(7)
    n, layers = 4, 2
    pairs = [(0, 1), (2, 3), (1, 2)]
    ops_all, npar, n_ms = build(n, layers, pairs)
    theta = rng.uniform(0, 2 * np.pi, npar)

    print("=== additivity of the O(lambda) correction, two metric choices ===\n")
    additivity(n, layers, pairs, theta, sld_qfi, "SLD quantum Fisher information")
    print()
    additivity(n, layers, pairs, theta, hs_metric,
               "Hilbert-Schmidt overlap metric  Tr[d_j rho d_k rho]")

    print("\n=== homogeneity vs additivity for the SLD QFI ===")
    print("If SLD correction contains lam_i*lam_j/(lam_i+lam_j) terms, then")
    print("scaling ALL lambdas by c scales M by c^0 (looks like a clean")
    print("derivative) but zeroing one lambda changes the others' contribution.\n")
    rho0, drho0 = run(n, ops_all, npar, theta, 0.0)
    base = sld_qfi(rho0, drho0)
    ops_2, _, _ = build(n, layers, pairs, noise_gate_ids={0, 1})
    M_01 = corr(n, ops_2, npar, theta, base, sld_qfi)
    M_0 = corr(n, build(n, layers, pairs, noise_gate_ids={0})[0], npar, theta,
               base, sld_qfi)
    M_1 = corr(n, build(n, layers, pairs, noise_gate_ids={1})[0], npar, theta,
               base, sld_qfi)
    print(f"  ||M(gates 0,1)||      = {np.linalg.norm(M_01):.6f}")
    print(f"  ||M(gate 0)+M(gate 1)|| = {np.linalg.norm(M_0 + M_1):.6f}")
    print(f"  pairwise additivity error = "
          f"{np.linalg.norm(M_01 - M_0 - M_1)/np.linalg.norm(M_01):.3e}")

    print("\n=== same check for Hilbert-Schmidt ===")
    baseH = hs_metric(rho0, drho0)
    H_01 = corr(n, ops_2, npar, theta, baseH, hs_metric)
    H_0 = corr(n, build(n, layers, pairs, noise_gate_ids={0})[0], npar, theta,
               baseH, hs_metric)
    H_1 = corr(n, build(n, layers, pairs, noise_gate_ids={1})[0], npar, theta,
               baseH, hs_metric)
    print(f"  pairwise additivity error = "
          f"{np.linalg.norm(H_01 - H_0 - H_1)/np.linalg.norm(H_01):.3e}")


if __name__ == "__main__":
    main()
