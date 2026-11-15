"""A. Full-physics correction, multi-seed.  B. Effect of omitting 1Q generators."""
import numpy as np
import fullphys as F

print("A. Full-physics correction (MS 2-gen + Z + depol + 1Q + spectator), 6 seeds")
print(f"  {'n':>2} {'H':>11} {'1-lam':>7} {'mean raw':>10} {'mean corr':>10} "
      f"{'median gain':>12} {'corr<raw':>9}")
tot = win = 0
for n in [4, 5, 6]:
    S = F.setup(n)
    for name, H in F.hams(S).items():
        R = []
        for s in range(6):
            th = np.random.default_rng(7700 + 91*n + s).uniform(0, 2*np.pi, S['npar'])
            rho, r0 = F.evolve(S, th)
            E0 = F.E(H, r0)
            R.append((1-np.linalg.eigvalsh(rho).max(), abs(F.E(H, rho)-E0),
                      abs(F.E(F.heff(S, th, H), rho)-E0)))
        R = np.array(R)
        w = int((R[:, 2] < R[:, 1]).sum()); tot += 6; win += w
        print(f"  {n:>2} {name:>11} {R[:,0].mean():7.4f} {R[:,1].mean():10.2e} "
              f"{R[:,2].mean():10.2e} {np.median(R[:,1]/R[:,2]):11.1f}x {w:>6}/6")
print(f"  corrected beats raw in {win}/{tot}\n")

print("B. Omitting single-qubit generators from the correction (n=5, TFIM)")
S = F.setup(5); H = F.hams(S)['TFIM']
for tag, r1 in [('1Q included', F.P1Q), ('1Q omitted', 0.0)]:
    g = []
    for s in range(6):
        th = np.random.default_rng(6100+s).uniform(0, 2*np.pi, S['npar'])
        rho, r0 = F.evolve(S, th); E0 = F.E(H, r0)
        g.append(abs(F.E(H, rho)-E0)/abs(F.E(F.heff(S, th, H, r1=r1), rho)-E0))
    print(f"  {tag:<12}: median gain {np.median(g):6.1f}x   range {min(g):.1f}-{max(g):.1f}")
