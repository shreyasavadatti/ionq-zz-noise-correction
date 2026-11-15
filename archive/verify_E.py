"""E. Model misspecification + drift.  Also recompute the RMSE table from rerun biases."""
import numpy as np
import fullphys as F

S = F.setup(5); H = F.hams(S)['TFIM']
TH = [np.random.default_rng(3300+s).uniform(0, 2*np.pi, S['npar']) for s in range(6)]
data = []
for th in TH:
    rho, r0 = F.evolve(S, th); data.append((th, rho, F.E(H, r0), F.E(H, rho)))
peq = F.pD + (2*F.Gd + 4*F.Gt)*3/8
MODELS = [('correct', {}), ('missing Sx^2', dict(rt=0.0)), ('missing Sx', dict(rd=0.0)),
          ('ratio 0.5 not 0.75', dict(rt=0.5*F.Gd)), ('ratio 1.5 not 0.75', dict(rt=1.5*F.Gd)),
          ('all depolarising', dict(rd=0.0, rt=0.0, rz=0.0, rp=peq)),
          ('missing 1Q', dict(r1=0.0))]
print("E. Correcting with the wrong channel structure (n=5 TFIM, 6 seeds)")
for nm, kw in MODELS:
    g = [abs(Er-E0)/abs(F.E(F.heff(S, th, H, **kw), rho)-E0) for th, rho, E0, Er in data]
    print(f"  {nm:<20} median {np.median(g):6.1f}x   worst {min(g):5.1f}x")

print("\n   Drift: all rates independently miscalibrated by up to +/- x (8 seeds)")
rng = np.random.default_rng(1)
TH8 = [np.random.default_rng(6100+s).uniform(0, 2*np.pi, S['npar']) for s in range(8)]
d8 = []
for th in TH8:
    rho, r0 = F.evolve(S, th); d8.append((th, rho, F.E(H, r0), F.E(H, rho)))
for dr in [0.0, 0.1, 0.2, 0.35]:
    g = []
    for th, rho, E0, Er in d8:
        f = lambda: 1 + rng.uniform(-dr, dr)
        kw = dict(rd=F.Gd*f(), rt=F.Gt*f(), rz=F.Gz*f(), rp=F.pD*f(), r1=F.P1Q*f())
        g.append(abs(Er-E0)/abs(F.E(F.heff(S, th, H, **kw), rho)-E0))
    print(f"  +/-{int(dr*100):>2}%  median {np.median(g):6.1f}x   worst {min(g):5.1f}x")

print("\nRMSE table (n=5 TFIM variance, pooled rerun biases from D)")
th = np.random.default_rng(8800+265).uniform(0, 2*np.pi, S['npar'])
rho, _ = F.evolve(S, th)
v = float(np.real(np.trace(H@H@rho) - np.trace(H@rho)**2))
print(f"  single-shot variance of H: {v:.2f}")
for nm, b, vf, rn in [('raw', 1.28e-2, 1.0, 1), ('ZNE-lin', 3.11e-4, 5.0, 2),
                      ('ZNE-Rich', 9.91e-6, 19.0, 3), ('analytic', 1.61e-4, 1.05, 1)]:
    print(f"  {nm:<9} bias {b:.1e}  RMSE@1e5 {np.sqrt(b**2+vf*rn*v/1e5):.1e}  "
          f"RMSE@1e6 {np.sqrt(b**2+vf*rn*v/1e6):.1e}")
