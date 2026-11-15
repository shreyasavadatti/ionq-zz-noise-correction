"""
Is the null result fundamental, or an artefact of a rank-deficient ansatz?

The correction lam*M is invisible whenever ||lam*M|| < delta, and delta must be
large enough to stabilise the inverse of a rank-deficient metric. So test a
SMALLER, full-rank ansatz where delta can be pushed down.
"""
import numpy as np
from qgt_analytic import build
from qgt_optimizer import tfim_hamiltonian
from fastsim import fforward, fmetric, fM_total
from qgt_optimizer_robust import psd_clip, run

H = tfim_hamiltonian(4, h=1.0)
Eg = np.linalg.eigvalsh(H).min()

for layers, pairs, tag in [(1, [(0,1),(2,3)], "1 layer, 2 MS gates"),
                           (1, [(0,1),(2,3),(1,2)], "1 layer, 3 MS gates")]:
    ops, npar = build(4, layers, pairs)
    th = np.random.default_rng(3).uniform(0, 2*np.pi, npar)
    _, D0 = fforward(4, ops, npar, th)
    g0 = fmetric(D0)
    w = np.sort(np.linalg.eigvalsh(g0))[::-1]
    lam = 0.02
    M = fM_total(4, ops, npar, th)
    print("=" * 74)
    print(f"{tag}   params = {npar}")
    print(f"  metric eigenvalues: min={w.min():.4e}  max={w.max():.4e}  "
          f"above 1e-6: {(w>1e-6).sum()}/{npar}")
    print(f"  ||lam*M||_F = {lam*np.linalg.norm(M):.4e}   "
          f"largest |lam*M| eigenvalue = {lam*np.abs(np.linalg.eigvalsh(M)).max():.4e}")
    print(f"  -> correction is visible only if delta < ~{lam*np.abs(np.linalg.eigvalsh(M)).max():.1e}")

    seeds = [1,2,3,4,5,6,7,8]
    TH = {s: np.random.default_rng(s).uniform(0, 2*np.pi, npar) for s in seeds}
    print(f"\n  {'delta':>8}" + "".join(f"{m:>18}" for m in ['ideal','deform','exact']))
    for reg in [1e-5, 1e-4, 1e-3, 1e-2]:
        out=[]
        for m in ['ideal','deform','exact']:
            v = np.array([run(4, ops, npar, H, TH[s], lam, m, 0.1, 60, reg, True)
                          for s in seeds], float)
            out.append(f"{np.nanmean(v):10.5f}+-{np.nanstd(v):5.3f}")
        print(f"  {reg:8.0e}" + "".join(f"{o:>18}" for o in out))
    print()
