import numpy as np, fullphys as F
S = F.setup(5); H = F.hams(S)['TFIM']
TH = [np.random.default_rng(6100+s).uniform(0, 2*np.pi, S['npar']) for s in range(8)]
D = []
for th in TH:
    rho, r0 = F.evolve(S, th); D.append((th, rho, F.E(H, r0), F.E(H, rho)))
rng = np.random.default_rng(42)
print("Drift, 8 seeds x 4 independent miscalibration draws = 32 samples per level")
for dr in [0.0, 0.1, 0.2, 0.35]:
    g = []
    for th, rho, E0, Er in D:
        for _ in range(4):
            f = lambda: 1 + rng.uniform(-dr, dr)
            kw = dict(rd=F.Gd*f(), rt=F.Gt*f(), rz=F.Gz*f(), rp=F.pD*f(), r1=F.P1Q*f())
            g.append(abs(Er-E0)/abs(F.E(F.heff(S, th, H, **kw), rho)-E0))
    g = np.array(g)
    print(f"  +/-{int(dr*100):>2}%  median {np.median(g):6.1f}x  25th pct {np.percentile(g,25):5.1f}x  "
          f"worst {g.min():5.1f}x")
