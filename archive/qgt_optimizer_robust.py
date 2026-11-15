"""
Robustness check on the negative optimizer result. Controls for:
  1. indefiniteness of g0 - lam*M  (PSD projection on/off)
  2. the regulariser delta dominating a rank-deficient metric (sweep)
  3. single-seed luck (5 seeds)
Also measures the CEILING: what a PERFECT noise model could buy.
"""
import numpy as np
from qgt_analytic import build
from qgt_optimizer import tfim_hamiltonian
from fastsim import fforward, fmetric, fM_total


def psd_clip(G):
    w, V = np.linalg.eigh((G + G.T) / 2)
    return V @ np.diag(np.clip(w, 0.0, None)) @ V.T


def run(n, ops, npar, H, th0, lam, method, eta, iters, reg, clip):
    th = th0.copy()
    for _ in range(iters):
        rho, D = fforward(n, ops, npar, th, lam=lam)
        g = np.real(np.einsum('jab,ba->j', D, H))
        if method == 'gd':
            d = g
        else:
            if method == 'exact':
                G = fmetric(D)
            else:
                _, D0 = fforward(n, ops, npar, th)
                G = fmetric(D0)
                if method == 'deform':
                    G = G - lam * fM_total(n, ops, npar, th)
            if clip:
                G = psd_clip(G)
            d = np.linalg.solve(G + reg * np.eye(npar), g)
        th = th - eta * d
        if not np.all(np.isfinite(th)):
            return np.nan
    rho, _ = fforward(n, ops, npar, th, lam=lam)
    return float(np.real(np.trace(H @ rho)))


n, layers = 4, 2
pairs = [(0, 1), (2, 3), (1, 2)]
ops, npar = build(n, layers, pairs)
H = tfim_hamiltonian(n, h=1.0)
Eg = np.linalg.eigvalsh(H).min()
seeds = [1, 2, 3, 4, 5]
iters, eta, lam = 50, 0.1, 0.02
TH = {s: np.random.default_rng(s).uniform(0, 2*np.pi, npar) for s in seeds}
METH = ['gd', 'ideal', 'deform', 'exact']

print("=" * 78)
print(f"TFIM(n=4,h=1)  lam={lam}/point (12 points)  {iters} iters  eta={eta}  "
      f"{len(seeds)} seeds")
print(f"exact ground energy = {Eg:.5f}   (lower is better)")
print("=" * 78)

for clip in [False, True]:
    print(f"\n--- PSD projection: {'ON' if clip else 'OFF'} ---")
    print(f"{'delta':>7}  " + "".join(f"{m:>17}" for m in METH))
    for reg in [1e-4, 1e-3, 1e-2, 1e-1]:
        out = []
        for m in METH:
            v = np.array([run(n, ops, npar, H, TH[s], lam, m, eta, iters, reg, clip)
                          for s in seeds], dtype=float)
            out.append(f"{np.nanmean(v):10.4f}+-{np.nanstd(v):5.3f}")
        print(f"{reg:7.0e}  " + "".join(f"{o:>17}" for o in out))

print("\n" + "=" * 78)
print("CEILING: (exact noisy metric) - (ideal metric), per seed, PSD on")
print("negative = the exact noise model helps")
print("=" * 78)
for reg in [1e-4, 1e-3, 1e-2]:
    d = np.array([run(n, ops, npar, H, TH[s], lam, 'exact', eta, iters, reg, True)
                  - run(n, ops, npar, H, TH[s], lam, 'ideal', eta, iters, reg, True)
                  for s in seeds])
    print(f"  delta={reg:.0e}: mean {d.mean():+.5f}   per-seed "
          f"{np.array2string(d, precision=4)}")

print("\n" + "=" * 78)
print("Is the regulariser doing all the work?")
print("=" * 78)
_, D0 = fforward(n, ops, npar, TH[3])
g0 = fmetric(D0)
w = np.sort(np.linalg.eigvalsh(g0))[::-1]
print("  eigenvalues of g_ideal:")
print("   ", np.array2string(w, precision=4, suppress_small=True))
print(f"  above 1e-2: {(w>1e-2).sum()}/{npar}   above 1e-6: {(w>1e-6).sum()}/{npar}")
Mt = fM_total(n, ops, npar, TH[3])
wd = np.linalg.eigvalsh(g0 - lam * Mt)
print(f"  min eig of (g0 - lam*M) = {wd.min():.4e}"
      f"{'   <-- INDEFINITE' if wd.min() < -1e-10 else ''}")
