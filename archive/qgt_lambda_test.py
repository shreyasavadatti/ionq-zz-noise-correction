"""
Test whether Q^noisy = Q^ideal - lambda * M + O(lambda^2) is well-posed
for MS-gate circuits under dephasing.

Ground truth: exact SLD quantum Fisher information matrix computed by
density-matrix simulation, no perturbation theory anywhere.

If the proposal's premise holds, D(lambda) = F(lambda) - F(0) should satisfy:
  (a) D negative semidefinite (required by data-processing inequality)
  (b) D(lambda)/lambda -> finite limit M as lambda -> 0
  (c) ||D(lambda)/lambda - M|| ~ O(lambda)   [slope 1 on log-log]
"""
import numpy as np

I2 = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)


def op_on(n, ops):
    """ops: dict qubit->2x2. Kronecker into full n-qubit operator."""
    M = np.array([[1]], dtype=complex)
    for q in range(n):
        M = np.kron(M, ops.get(q, I2))
    return M


def expm_pauli(G, theta):
    """exp(-i theta G / 2) for G with G^2 = I."""
    d = G.shape[0]
    return np.cos(theta / 2) * np.eye(d, dtype=complex) - 1j * np.sin(theta / 2) * G


def build_circuit(n, layers, pairs, rng):
    """
    IonQ-flavoured ansatz: single-qubit GPI2-like rotations + MS(XX) gates,
    dephasing inserted after each MS gate.
    Returns list of ops and the number of variational parameters.
    """
    ops = []
    p = 0
    for L in range(layers):
        for q in range(n):                       # single-qubit layer
            for P in (X, Z):
                ops.append(('u', op_on(n, {q: P}), p))
                p += 1
        for (a, b) in pairs:                     # MS layer
            G = op_on(n, {a: X, b: X})
            ops.append(('u', G, p))
            p += 1
            ops.append(('deph', (a, b)))
    return ops, p


def kraus_dephasing(n, qubits, lam):
    """Per-qubit dephasing: off-diagonals damped by (1-lam) per qubit."""
    if lam <= 0:
        return None
    pz = (1 - np.sqrt(max(0.0, 1 - 2 * lam))) / 2  # so that 1-2pz = sqrt(1-2lam)... use simple form
    pz = lam / 2.0
    Ks = []
    for q in qubits:
        K0 = np.sqrt(1 - pz) * np.eye(2 ** n, dtype=complex)
        K1 = np.sqrt(pz) * op_on(n, {q: Z})
        Ks.append((K0, K1))
    return Ks


def run(n, ops, nparams, theta, lam):
    """Forward-propagate rho and all d rho / d theta_j exactly."""
    d = 2 ** n
    rho = np.zeros((d, d), dtype=complex)
    rho[0, 0] = 1.0
    drho = [np.zeros((d, d), dtype=complex) for _ in range(nparams)]

    for op in ops:
        if op[0] == 'u':
            _, G, idx = op
            U = expm_pauli(G, theta[idx])
            Ud = U.conj().T
            rho = U @ rho @ Ud
            for j in range(nparams):
                drho[j] = U @ drho[j] @ Ud
            # generator term for the matching parameter
            comm = G @ rho - rho @ G
            drho[idx] = drho[idx] + (-0.5j) * comm
        elif op[0] == 'deph':
            Ks = kraus_dephasing(n, op[1], lam)
            if Ks is None:
                continue
            for (K0, K1) in Ks:
                rho = K0 @ rho @ K0.conj().T + K1 @ rho @ K1.conj().T
                for j in range(nparams):
                    drho[j] = K0 @ drho[j] @ K0.conj().T + K1 @ drho[j] @ K1.conj().T
    return rho, drho


def sld_qfi(rho, drho, cutoff=1e-12):
    """F_jk = 2 sum_{mn} Re[<m|d_j rho|n><n|d_k rho|m>] / (p_m + p_n)."""
    p, V = np.linalg.eigh(rho)
    p = np.clip(p, 0, None)
    nparams = len(drho)
    A = [V.conj().T @ D @ V for D in drho]       # derivatives in eigenbasis
    denom = p[:, None] + p[None, :]
    mask = denom > cutoff
    W = np.zeros_like(denom)
    W[mask] = 2.0 / denom[mask]
    F = np.zeros((nparams, nparams))
    for j in range(nparams):
        for k in range(j, nparams):
            val = np.sum(W * np.real(A[j] * A[k].T))
            F[j, k] = F[k, j] = val
    return F


def main():
    rng = np.random.default_rng(7)
    n = 4
    layers = 2
    pairs = [(0, 1), (2, 3), (1, 2)]
    ops, nparams = build_circuit(n, layers, pairs, rng)
    theta = rng.uniform(0, 2 * np.pi, nparams)
    print(f"qubits={n} layers={layers} MS gates={layers*len(pairs)} params={nparams}\n")

    rho0, drho0 = run(n, ops, nparams, theta, 0.0)
    F0 = sld_qfi(rho0, drho0)
    print(f"||F_ideal||_F = {np.linalg.norm(F0):.6f}")
    print(f"F_ideal eigenvalue range: [{np.linalg.eigvalsh(F0).min():.4e}, "
          f"{np.linalg.eigvalsh(F0).max():.4e}]\n")

    lams = np.logspace(-6, -1.5, 10)
    Ds = {}
    print(f"{'lambda':>10} {'||D||_F':>12} {'||D||/lam':>12} {'max eig D':>12} "
          f"{'PSD ok?':>8}")
    for lam in lams:
        rho, drho = run(n, ops, nparams, theta, lam)
        F = sld_qfi(rho, drho)
        D = F - F0
        Ds[lam] = D
        ev = np.linalg.eigvalsh((D + D.T) / 2)
        print(f"{lam:10.2e} {np.linalg.norm(D):12.5e} "
              f"{np.linalg.norm(D)/lam:12.5e} {ev.max():12.4e} "
              f"{'yes' if ev.max() < 1e-9 else 'NO':>8}")

    print("\n--- convergence of D(lambda)/lambda ---")
    Ms = {lam: Ds[lam] / lam for lam in lams}
    ref = Ms[lams[0]]
    print(f"{'lambda':>10} {'||D/lam - D_min/lam_min||':>28}")
    for lam in lams:
        print(f"{lam:10.2e} {np.linalg.norm(Ms[lam] - ref):28.5e}")

    print("\n--- successive-ratio test (should -> 1 if limit exists) ---")
    ks = list(lams)
    for a, b in zip(ks[:-1], ks[1:]):
        r = np.linalg.norm(Ms[b]) / np.linalg.norm(Ms[a])
        print(f"lam {a:.2e} -> {b:.2e} : ||M(b)||/||M(a)|| = {r:.4f}")


if __name__ == "__main__":
    main()
