"""Batched version of the exact simulator: derivatives propagated as a stack."""
import numpy as np
from qgt_analytic import build, op_on, expm_pauli, Z


def fforward(n, ops, npar, theta, lam=0.0, z_at=None):
    d = 2 ** n
    rho = np.zeros((d, d), dtype=complex); rho[0, 0] = 1.0
    D = np.zeros((npar, d, d), dtype=complex)
    for idx, op in enumerate(ops):
        if op[0] == 'u':
            _, G, k = op
            U = expm_pauli(G, theta[k]); Ud = U.conj().T
            rho = U @ rho @ Ud
            D = U @ D @ Ud
            D[k] += (-0.5j) * (G @ rho - rho @ G)
        else:
            q = op[1]
            Zq = op_on(n, {q: Z})
            if z_at is not None and idx == z_at:
                rho = Zq @ rho @ Zq
                D = Zq @ D @ Zq
            elif lam > 0:
                p = lam / 2.0
                rho = (1 - p) * rho + p * (Zq @ rho @ Zq)
                D = (1 - p) * D + p * (Zq @ D @ Zq)
    return rho, D


def fmetric(D):
    return np.real(np.einsum('jab,kba->jk', D, D))


def fM_total(n, ops, npar, theta):
    _, D0 = fforward(n, ops, npar, theta)
    M = np.zeros((npar, npar))
    for i, o in enumerate(ops):
        if o[0] != 'noise':
            continue
        _, DZ = fforward(n, ops, npar, theta, z_at=i)
        dD = DZ - D0
        C = np.real(np.einsum('jab,kba->jk', D0, dD))
        M += -0.5 * (C + C.T)
    return M


if __name__ == "__main__":
    # correctness check against the unbatched reference
    from qgt_analytic import forward, overlap_metric, M_analytic
    rng = np.random.default_rng(7)
    n, layers = 4, 2
    pairs = [(0, 1), (2, 3), (1, 2)]
    ops, npar = build(n, layers, pairs)
    th = rng.uniform(0, 2 * np.pi, npar)

    _, D = fforward(n, ops, npar, th, lam=0.01)
    _, dref = forward(n, ops, npar, th, lam=0.01)
    print("state derivative match :",
          np.abs(D - np.array(dref)).max())
    print("metric match           :",
          np.abs(fmetric(D) - overlap_metric(dref)).max())
    Ma, _, _ = M_analytic(n, ops, npar, th)
    print("M_total match          :", np.abs(fM_total(n, ops, npar, th) - Ma).max())

    import time
    t0 = time.time()
    for _ in range(5):
        fM_total(n, ops, npar, th)
    print(f"fM_total: {(time.time()-t0)/5*1000:.1f} ms per call")
