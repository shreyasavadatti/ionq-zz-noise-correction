"""
Does the noise-deformed metric actually help an optimizer?

Four methods, same ansatz, same noisy energy landscape:
  1. GD        : theta <- theta - eta * grad E
  2. QNG-ideal : precondition with the NOISELESS overlap metric g0
  3. QNG-deform: precondition with g0 - lam*M   (our analytic formula,
                 computed entirely from ideal-circuit quantities)
  4. QNG-exact : precondition with the exact noisy overlap metric
                 (the ceiling; requires full density-matrix simulation,
                 not available on hardware)

If (3) tracks (4) and both beat (2), the formula buys something.
If (2) is just as good, it does not, and that is worth knowing.

Energy is always evaluated on the NOISY state, since that is what hardware
returns. Learning rate is swept per method so no method is handicapped.
"""
import numpy as np
from qgt_analytic import build, forward, overlap_metric, op_on, X, Z


def tfim_hamiltonian(n, h=1.0):
    """H = -sum Z_i Z_{i+1} - h sum X_i  (open chain)."""
    d = 2 ** n
    H = np.zeros((d, d), dtype=complex)
    for i in range(n - 1):
        H -= op_on(n, {i: Z, i + 1: Z})
    for i in range(n):
        H -= h * op_on(n, {i: X})
    return H


def M_total(n, ops, npar, theta):
    """Analytic first-order deformation, summed over noise insertion points."""
    _, d0 = forward(n, ops, npar, theta)
    pts = [i for i, o in enumerate(ops) if o[0] == 'noise']
    M = np.zeros((npar, npar))
    for i in pts:
        _, dZ = forward(n, ops, npar, theta, z_at=i)
        dD = [dZ[j] - d0[j] for j in range(npar)]
        for j in range(npar):
            for k in range(j, npar):
                v = -0.5 * np.real(np.trace(d0[j] @ dD[k])
                                   + np.trace(dD[j] @ d0[k]))
                M[j, k] += v
                if k != j:
                    M[k, j] += v
    return M


def step_direction(grad, G, reg):
    if G is None:
        return grad
    A = G + reg * np.eye(len(grad))
    return np.linalg.solve(A, grad)


def optimise(n, ops, npar, H, theta0, lam, method, eta, iters, reg=1e-3):
    theta = theta0.copy()
    hist = []
    for _ in range(iters):
        rho, drho = forward(n, ops, npar, theta, lam=lam)     # noisy state
        E = np.real(np.trace(H @ rho))
        hist.append(E)
        grad = np.array([np.real(np.trace(H @ drho[j])) for j in range(npar)])

        if method == 'gd':
            G = None
        elif method == 'qng_ideal':
            _, d0 = forward(n, ops, npar, theta)
            G = overlap_metric(d0)
        elif method == 'qng_deform':
            _, d0 = forward(n, ops, npar, theta)
            G = overlap_metric(d0) - lam * M_total(n, ops, npar, theta)
        elif method == 'qng_exact':
            G = overlap_metric(drho)
        theta = theta - eta * step_direction(grad, G, reg)
    rho, _ = forward(n, ops, npar, theta, lam=lam)
    hist.append(np.real(np.trace(H @ rho)))
    return np.array(hist)


def main():
    rng = np.random.default_rng(3)
    n, layers = 4, 2
    pairs = [(0, 1), (2, 3), (1, 2)]
    ops, npar = build(n, layers, pairs)
    H = tfim_hamiltonian(n, h=1.0)
    E_exact = np.linalg.eigvalsh(H).min()
    theta0 = rng.uniform(0, 2 * np.pi, npar)
    iters = 80

    methods = ['gd', 'qng_ideal', 'qng_deform', 'qng_exact']
    labels = {'gd': 'GD', 'qng_ideal': 'QNG (ideal metric)',
              'qng_deform': 'QNG (deformed, ours)',
              'qng_exact': 'QNG (exact noisy)'}

    for lam in [0.004, 0.02]:
        print("=" * 74)
        print(f"TFIM(n=4, h=1)   lambda = {lam} per noise point, "
              f"{2*layers*len(pairs)} points  (total {lam*2*layers*len(pairs):.3f})")
        print(f"exact ground state energy = {E_exact:.6f}")
        print("=" * 74)

        # noise floor: best achievable noisy energy is unknown, so report
        # the best each method reaches, with a per-method learning-rate sweep
        results = {}
        for m in methods:
            etas = ([0.02, 0.05, 0.1, 0.2] if m == 'gd'
                    else [0.05, 0.1, 0.2, 0.4])
            best, best_eta, best_hist = np.inf, None, None
            for eta in etas:
                h = optimise(n, ops, npar, H, theta0, lam, m, eta, iters)
                if np.isfinite(h[-1]) and h[-1] < best:
                    best, best_eta, best_hist = h[-1], eta, h
            results[m] = (best_hist, best_eta)

        print(f"\n{'method':<24} {'best eta':>9} {'E(20)':>10} {'E(40)':>10} "
              f"{'E(80)':>10}")
        for m in methods:
            h, e = results[m]
            print(f"{labels[m]:<24} {e:>9} {h[20]:10.5f} {h[40]:10.5f} "
                  f"{h[80]:10.5f}")

        base = results['qng_ideal'][0][80]
        dfm = results['qng_deform'][0][80]
        exa = results['qng_exact'][0][80]
        print(f"\n  deformed vs ideal metric : {dfm - base:+.6f}  "
              f"({'better' if dfm < base else 'worse or equal'})")
        print(f"  deformed vs exact noisy  : {dfm - exa:+.6f}")
        print(f"  ideal    vs exact noisy  : {base - exa:+.6f}")

        # how far apart are the preconditioners themselves?
        _, d0 = forward(n, ops, npar, theta0)
        _, dl = forward(n, ops, npar, theta0, lam=lam)
        g0 = overlap_metric(d0)
        gx = overlap_metric(dl)
        gd_ = g0 - lam * M_total(n, ops, npar, theta0)
        print(f"\n  metric distances at theta0 (relative Frobenius):")
        print(f"    ||g_ideal - g_noisy|| / ||g_noisy||    = "
              f"{np.linalg.norm(g0-gx)/np.linalg.norm(gx):.4e}")
        print(f"    ||g_deform - g_noisy|| / ||g_noisy||   = "
              f"{np.linalg.norm(gd_-gx)/np.linalg.norm(gx):.4e}")
        w0 = np.linalg.eigvalsh(g0)
        print(f"    cond(g_ideal) = {w0.max()/max(w0.min(),1e-15):.3e}, "
              f"smallest eigenvalue = {w0.min():.3e}")
        print()


if __name__ == "__main__":
    main()
