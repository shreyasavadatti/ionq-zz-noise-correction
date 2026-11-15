"""
Analytic noise-deformed overlap metric for MS-gate circuits under dephasing.

Claim to verify:
    g(lambda) = g^(0) - sum_i lambda_i M^(i) + O(lambda^2)
    M^(i)_jk  = -(1/2)[ Tr(d_j rho0 . d_k Delta_i) + Tr(d_j Delta_i . d_k rho0) ]
    Delta_i   = Ztilde_i rho0 Ztilde_i - rho0
    Ztilde_i  = U_{>i} Z_q U_{>i}^dagger

Every quantity on the right-hand side is an IDEAL-circuit object. Delta_i is
computed by running the noiseless circuit with a single Z inserted at point i,
which is why this is measurable rather than merely formal.

Verification: compare M_analytic against M extracted from an exact noisy
density-matrix simulation at small lambda.
"""
import numpy as np

I2 = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)


def op_on(n, ops):
    M = np.array([[1]], dtype=complex)
    for q in range(n):
        M = np.kron(M, ops.get(q, I2))
    return M


def expm_pauli(G, t):
    d = G.shape[0]
    return np.cos(t / 2) * np.eye(d, dtype=complex) - 1j * np.sin(t / 2) * G


def build(n, layers, pairs):
    """ops: ('u', G, param_idx) or ('noise', qubit). Two noise points per MS gate."""
    ops, p = [], 0
    for _ in range(layers):
        for q in range(n):
            for P in (X, Z):
                ops.append(('u', op_on(n, {q: P}), p)); p += 1
        for (a, b) in pairs:
            ops.append(('u', op_on(n, {a: X, b: X}), p)); p += 1
            ops.append(('noise', a))
            ops.append(('noise', b))
    return ops, p


def forward(n, ops, npar, theta, lam=0.0, z_at=None):
    """
    Propagate rho and all d rho / d theta_j exactly.
      lam  > 0  : apply real dephasing at every ('noise', q) op
      z_at      : index into ops; apply a hard Z at that noise point instead
                  (used to build Delta_i from the ideal circuit)
    """
    d = 2 ** n
    rho = np.zeros((d, d), dtype=complex); rho[0, 0] = 1.0
    drho = [np.zeros((d, d), dtype=complex) for _ in range(npar)]
    for idx, op in enumerate(ops):
        if op[0] == 'u':
            _, G, k = op
            U = expm_pauli(G, theta[k]); Ud = U.conj().T
            rho = U @ rho @ Ud
            for j in range(npar):
                drho[j] = U @ drho[j] @ Ud
            drho[k] = drho[k] + (-0.5j) * (G @ rho - rho @ G)
        else:
            q = op[1]
            if z_at is not None and idx == z_at:
                Zq = op_on(n, {q: Z})
                rho = Zq @ rho @ Zq
                for j in range(npar):
                    drho[j] = Zq @ drho[j] @ Zq
            elif lam > 0:
                pz = lam / 2.0
                Zq = op_on(n, {q: Z})
                K0 = np.sqrt(1 - pz) * np.eye(d, dtype=complex)
                K1 = np.sqrt(pz) * Zq
                rho = K0 @ rho @ K0.conj().T + K1 @ rho @ K1.conj().T
                for j in range(npar):
                    drho[j] = (K0 @ drho[j] @ K0.conj().T
                               + K1 @ drho[j] @ K1.conj().T)
    return rho, drho


def overlap_metric(drho):
    n = len(drho)
    g = np.zeros((n, n))
    for j in range(n):
        for k in range(j, n):
            g[j, k] = g[k, j] = np.real(np.trace(drho[j] @ drho[k]))
    return g


def M_analytic(n, ops, npar, theta):
    """Sum over noise insertion points of the derived first-order deformation."""
    _, drho0 = forward(n, ops, npar, theta)              # ideal derivatives
    noise_pts = [i for i, o in enumerate(ops) if o[0] == 'noise']
    per_point = []
    for i in noise_pts:
        _, drhoZ = forward(n, ops, npar, theta, z_at=i)  # ideal + hard Z at i
        dDelta = [drhoZ[j] - drho0[j] for j in range(npar)]
        M = np.zeros((npar, npar))
        for j in range(npar):
            for k in range(j, npar):
                v = -0.5 * np.real(np.trace(drho0[j] @ dDelta[k])
                                   + np.trace(dDelta[j] @ drho0[k]))
                M[j, k] = M[k, j] = v
        per_point.append(M)
    return sum(per_point), per_point, noise_pts


def verify_xx_algebra():
    """Ztilde through one MS gate should be  cos(t) Z_a - sin(t) Y_a X_b."""
    n = 2
    G = op_on(n, {0: X, 1: X})
    Za = op_on(n, {0: Z})
    pred = lambda t: (np.cos(t) * Za
                      - np.sin(t) * op_on(n, {0: Y, 1: X}))
    err = 0.0
    for t in np.linspace(0, 2 * np.pi, 17):
        U = expm_pauli(G, t)
        err = max(err, np.abs(U @ Za @ U.conj().T - pred(t)).max())
    return err


def main():
    rng = np.random.default_rng(7)
    n, layers = 4, 2
    pairs = [(0, 1), (2, 3), (1, 2)]
    ops, npar = build(n, layers, pairs)
    theta = rng.uniform(0, 2 * np.pi, npar)
    print(f"qubits={n}  MS gates={layers*len(pairs)}  params={npar}  "
          f"noise points={2*layers*len(pairs)}\n")

    print("XX-algebra check:  U_MS Z_a U_MS^dag == cos(t) Z_a - sin(t) Y_a X_b")
    print(f"  max deviation = {verify_xx_algebra():.3e}\n")

    Ma, per_point, pts = M_analytic(n, ops, npar, theta)

    print("analytic vs exact noisy simulation")
    print(f"{'lambda':>10} {'rel. error':>13} {'expected O(lam)':>17}")
    _, d0 = forward(n, ops, npar, theta)
    g0 = overlap_metric(d0)
    for lam in [1e-3, 1e-4, 1e-5, 1e-6, 1e-7]:
        _, dl = forward(n, ops, npar, theta, lam=lam)
        Mn = -(overlap_metric(dl) - g0) / lam
        rel = np.linalg.norm(Ma - Mn) / np.linalg.norm(Ma)
        print(f"{lam:10.1e} {rel:13.3e} {lam:17.1e}")

    print(f"\n||M_analytic||_F = {np.linalg.norm(Ma):.8f}")

    print("\nper-noise-point agreement (lambda = 1e-6)")
    print(f"{'point':>6} {'qubit':>6} {'||M_i||':>10} {'rel. error':>12}")
    lam = 1e-6
    for m, i in enumerate(pts):
        ops_i = [o if (o[0] != 'noise' or idx == i) else ('skip',)
                 for idx, o in enumerate(ops)]
        ops_i = [o for o in ops_i if o[0] != 'skip']
        # rebuild param indices are unchanged since we only dropped noise ops
        _, d0i = forward(n, ops_i, npar, theta)
        _, dli = forward(n, ops_i, npar, theta, lam=lam)
        Mni = -(overlap_metric(dli) - overlap_metric(d0i)) / lam
        rel = np.linalg.norm(per_point[m] - Mni) / np.linalg.norm(per_point[m])
        print(f"{i:>6} {ops[i][1]:>6} {np.linalg.norm(per_point[m]):10.5f} "
              f"{rel:12.3e}")

    print("\nspectrum of the total deformation")
    w = np.linalg.eigvalsh((Ma + Ma.T) / 2)
    print(f"  min = {w.min():.5f}   max = {w.max():.5f}   "
          f"negative eigenvalues: {(w < -1e-8).sum()} / {npar}")

    print("\nrank of each per-point M^(i)  (rank 1 would justify S_ij C_ik)")
    ranks = []
    for M in per_point:
        a = np.sort(np.abs(np.linalg.eigvalsh((M + M.T) / 2)))[::-1]
        ranks.append((int((a > 1e-8 * a[0]).sum()), round(a[0] / a.sum(), 3)))
    print(f"  effective ranks: {[r[0] for r in ranks]}")
    print(f"  top-eigenvalue fraction: {[r[1] for r in ranks]}")


if __name__ == "__main__":
    main()
