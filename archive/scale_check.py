"""
Stress test of the ONE surviving claim: the analytic first-order correction.
n = 4,5,6,7 | 3 Hamiltonians | 6 fresh seeds each | calibrated Forte channel.
Metric: ABSOLUTE energy error (ratios were what misled me before).
"""
import numpy as np
from scipy.optimize import brentq
from qgt_analytic import op_on, expm_pauli, X, Y, Z

I2 = np.eye(2, dtype=complex)
Had = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
PAULI = [X, Y, Z]

# ---- calibration on 2 qubits (n-independent) ----
Wab = np.kron(Had, Had)
gz = np.real(np.diag(np.kron(Z, I2) + np.kron(I2, Z)))
K = (gz[:, None] - gz[None, :]) ** 2


def c_x(r, s):
    return Wab @ ((Wab.conj().T @ r @ Wab) * np.exp(-s * K / 8)) @ Wab.conj().T


def c_z(r, s):
    return r * np.exp(-s * K / 8)


def c_d(r, p):
    for q in range(2):
        O = [np.kron(P, I2) if q == 0 else np.kron(I2, P) for P in PAULI]
        r = (1 - p) * r + (p / 3) * sum(A @ r @ A for A in O)
    return r


def ent_infid(ch, par):
    Phi = np.eye(4, dtype=complex).reshape(-1) / 2.0
    R = np.outer(Phi, Phi.conj()).reshape(4, 4, 4, 4)
    out = np.zeros_like(R)
    for a in range(4):
        for b in range(4):
            out[:, a, :, b] = ch(R[:, a, :, b], par)
    return 1 - float(np.real(Phi.conj() @ out.reshape(16, 16) @ Phi))


par = {'X': brentq(lambda x: ent_infid(c_x, x) - 4.22e-3, 1e-9, 2.0),
       'Z': brentq(lambda x: ent_infid(c_z, x) - 0.36e-3, 1e-9, 2.0),
       'D': brentq(lambda x: ent_infid(c_d, x) - 0.10e-3, 1e-12, 0.5)}
print(f"calibrated params (budget 4.68e-3 vs measured 4.6e-3): "
      f"X={par['X']:.4e} Z={par['Z']:.4e} D={par['D']:.4e}\n")


def setup(n):
    d = 2 ** n
    edges = [(i, i + 1) for i in range(n - 1)]
    ops, p = [], 0
    for _ in range(2):
        for q in range(n):
            for P in (X, Z):
                ops.append(('u', op_on(n, {q: P}), p)); p += 1
        for (a, b) in edges:
            ops.append(('u', op_on(n, {a: X, b: X}), p)); p += 1
            ops.append(('noise', a, b))
    ch = {}
    for (a, b) in edges:
        W = op_on(n, {a: Had, b: Had})
        Zo = op_on(n, {a: Z}) + op_on(n, {b: Z})
        g = np.real(np.diag(Zo))
        kk = (g[:, None] - g[None, :]) ** 2
        ch[(a, b)] = dict(W=W, Gx=op_on(n, {a: X}) + op_on(n, {b: X}), Gz=Zo,
                          dx=np.exp(-par['X'] * kk / 8),
                          dz=np.exp(-par['Z'] * kk / 8),
                          P=[[op_on(n, {q: P}) for P in PAULI] for q in (a, b)])
    return d, edges, ops, p, ch


def evolve(n, d, ops, ch, theta):
    rho = np.zeros((d, d), dtype=complex); rho[0, 0] = 1.0
    rho0 = rho.copy()
    for op in ops:
        if op[0] == 'u':
            U = expm_pauli(op[1], theta[op[2]])
            rho = U @ rho @ U.conj().T; rho0 = U @ rho0 @ U.conj().T
        else:
            c = ch[(op[1], op[2])]
            rho = c['W'] @ ((c['W'].conj().T @ rho @ c['W']) * c['dx']) @ c['W'].conj().T
            rho = rho * c['dz']
            for q in range(2):
                rho = (1 - par['D']) * rho + (par['D'] / 3) * sum(
                    A @ rho @ A for A in c['P'][q])
    return rho, rho0


def heff(n, d, ops, ch, theta, H):
    Us, keys = [], []
    for op in ops:
        if op[0] == 'u':
            U = expm_pauli(op[1], theta[op[2]])
            for j in range(len(Us)):
                Us[j] = U @ Us[j]
        else:
            Us.append(np.eye(d, dtype=complex)); keys.append((op[1], op[2]))
    O = H.copy()
    for Ui, k in zip(Us, keys):
        c = ch[k]
        Gx = Ui @ c['Gx'] @ Ui.conj().T
        Gz = Ui @ c['Gz'] @ Ui.conj().T
        O = O + (par['X']/8)*(Gx@Gx@H - 2*Gx@H@Gx + H@Gx@Gx)
        O = O + (par['Z']/8)*(Gz@Gz@H - 2*Gz@H@Gz + H@Gz@Gz)
        for q in range(2):
            for A0 in c['P'][q]:
                A = Ui @ A0 @ Ui.conj().T
                O = O - (par['D']/3)*(A @ H @ A - H)
    return O


def hams(n, edges):
    tf = (-sum(op_on(n, {i: Z, i+1: Z}) for i, _ in enumerate(edges))
          - sum(op_on(n, {i: X}) for i in range(n))).astype(complex)
    he = sum(op_on(n, {i: P, i+1: P}) for i, _ in enumerate(edges)
             for P in (X, Y, Z)).astype(complex)
    zz = (-sum(op_on(n, {i: Z, i+1: Z}) for i, _ in enumerate(edges))).astype(complex)
    return {'TFIM': tf, 'Heisenberg': he, 'ZZ': zz}


print("=" * 90)
print("ABSOLUTE energy error. 'best' = analytic smaller than both raw and VD.")
print("=" * 90)
tally = [0, 0]
for n in [4, 5, 6, 7]:
    d, edges, ops, npar, ch = setup(n)
    HS = hams(n, edges)
    print(f"\n### n = {n}  (d={d}, {npar} params, "
          f"{sum(1 for o in ops if o[0]=='noise')} noise points)")
    for name, H in HS.items():
        rows = []
        for s in range(6):
            th = np.random.default_rng(9000 + 137*n + s).uniform(0, 2*np.pi, npar)
            rho, rho0 = evolve(n, d, ops, ch, th)
            E0 = float(np.real(np.trace(H @ rho0)))
            raw = abs(float(np.real(np.trace(H @ rho))) - E0)
            r2 = rho @ rho
            vd = abs(float(np.real(np.trace(H @ r2)/np.trace(r2))) - E0)
            an = abs(float(np.real(np.trace(heff(n, d, ops, ch, th, H) @ rho))) - E0)
            rows.append((1-np.linalg.eigvalsh(rho).max(), raw, vd, an))
            tally[0] += 1; tally[1] += int(an < raw and an < vd)
        R = np.array(rows)
        print(f"  {name:>11}  1-lam {R[:,0].mean():.4f}   "
              f"raw {R[:,1].mean():.2e}   VD {R[:,2].mean():.2e}   "
              f"analytic {R[:,3].mean():.2e}   "
              f"best in {int(sum((R[:,3]<R[:,1]) & (R[:,3]<R[:,2])))}/6   "
              f"median gain {np.median(R[:,1]/R[:,3]):.0f}x")
print(f"\n  OVERALL: analytic strictly best in {tally[1]}/{tally[0]} configurations")
