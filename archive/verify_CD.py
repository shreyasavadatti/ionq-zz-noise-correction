"""C. SPAM / readout.  D. ZNE comparison."""
import numpy as np
import fullphys as F

S = F.setup(5); H = F.hams(S)['TFIM']; n = 5
print("C. Readout error p per qubit, symmetric bit-flip: <P>_meas = (1-2p)^w <P>  (6 seeds)")
print(f"  {'p':>6} {'raw':>10} {'gate-corr only':>15} {'gate+readout':>13} "
      f"{'gain gate':>10} {'gain both':>10}")
TH = [np.random.default_rng(4400+s).uniform(0, 2*np.pi, S['npar']) for s in range(6)]
cache = []
for th in TH:
    rho, r0 = F.evolve(S, th); E0 = F.E(H, r0)
    tH = F.pauli_terms(H, n); tE = F.pauli_terms(F.heff(S, th, H), n)
    evH = [(c, np.real(np.trace(P @ rho)), w) for c, P, w in tH]
    evE = [(c, np.real(np.trace(P @ rho)), w) for c, P, w in tE]
    cache.append((E0, evH, evE))
for p in [0.0, 0.002, 0.005, 0.01]:
    R = []
    for E0, evH, evE in cache:
        raw = abs(sum(c*v*(1-2*p)**w for c, v, w in evH) - E0)
        g = abs(sum(c*v*(1-2*p)**w for c, v, w in evE) - E0)
        both = abs(sum(c*v for c, v, w in evE) - E0)
        R.append((raw, g, both))
    R = np.array(R)
    print(f"  {p:6.3f} {R[:,0].mean():10.2e} {R[:,1].mean():15.2e} {R[:,2].mean():13.2e} "
          f"{np.median(R[:,0]/R[:,1]):9.1f}x {np.median(R[:,0]/R[:,2]):9.1f}x")

print("\nD. ZNE comparison, 8 seeds x (n=4,5) x (TFIM, Heisenberg)")
print(f"  {'n':>2} {'H':>11} {'raw':>9} {'ZNE-lin':>9} {'ZNE-Rich':>9} {'analytic':>9} "
      f"{'an best':>8} {'Rich best':>9}")
allR = []
for n in [4, 5]:
    S = F.setup(n)
    for name, H in F.hams(S).items():
        R = []
        for s in range(8):
            th = np.random.default_rng(8800 + 53*n + s).uniform(0, 2*np.pi, S['npar'])
            Ek = {}
            for k in (1, 2, 3):
                rho, r0 = F.evolve(S, th, k)
                Ek[k] = F.E(H, rho)
                if k == 1:
                    rho1, E0 = rho, F.E(H, r0)
            an = abs(F.E(F.heff(S, th, H), rho1) - E0)
            R.append((abs(Ek[1]-E0), abs(2*Ek[1]-Ek[2]-E0),
                      abs(3*Ek[1]-3*Ek[2]+Ek[3]-E0), an))
        R = np.array(R); allR.append(R)
        ab = int((R[:, 3] < R[:, :3].min(1)).sum())
        rb = int((R[:, 2] < np.minimum(R[:, 3], np.minimum(R[:, 0], R[:, 1]))).sum())
        print(f"  {n:>2} {name:>11} {R[:,0].mean():9.2e} {R[:,1].mean():9.2e} "
              f"{R[:,2].mean():9.2e} {R[:,3].mean():9.2e} {ab:>5}/8 {rb:>6}/8")
A = np.vstack(allR)
print(f"\n  pooled means: raw {A[:,0].mean():.2e}  ZNE-lin {A[:,1].mean():.2e}  "
      f"ZNE-Rich {A[:,2].mean():.2e}  analytic {A[:,3].mean():.2e}")
print(f"  analytic best {int((A[:,3] < A[:,:3].min(1)).sum())}/{len(A)}, "
      f"Richardson best {int((A[:,2] < np.minimum(A[:,3], A[:,:2].min(1))).sum())}/{len(A)}")
