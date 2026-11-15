"""
Properly derived and CALIBRATED Forte MS-gate error channel.

Derivation. The MS gate is a spin-dependent force conditioned on the PAIR
collective operator G_ab = X_a + X_b (not the global Jx -- only the two ions in
the gate couple to the driven mode). Motional-frequency fluctuations stop the
phase-space loop closing, leaving residual displacement alpha_res * G_ab.
Tracing out a thermal motional state damps coherences between G_ab eigenstates:
    rho_mn -> rho_mn exp(-sigma^2 (g_m-g_n)^2 / 8)
i.e. PAIR-COLLECTIVE X-DEPHASING with sigma^2 ~ |alpha_res|^2 (2 nbar + 1).

Measured budget for a 99.52% MS gate (arXiv:2206.02703):
    motional dephasing 3.8e-3, motional heating 0.42e-3, laser dephasing 0.36e-3
    other (scattering etc) ~1e-4,  total 4.6e-3
Mapping: motional deph + heating -> pair X-dephasing   (4.22e-3)
         laser/magnetic dephasing -> Z-dephasing        (0.36e-3)
         scattering               -> depolarising       (0.10e-3)

CALIBRATION: each channel's parameter is solved so its ENTANGLEMENT INFIDELITY
on the gate pair equals its budget share. No arbitrary scale factors.
"""
import numpy as np
from scipy.optimize import brentq
from qgt_analytic import op_on, expm_pauli, X, Y, Z

I2 = np.eye(2, dtype=complex)
Had = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
PAULI = [X, Y, Z]

# two-qubit channel definitions (for calibration) ----------
Wab = np.kron(Had, Had)
Zab = np.kron(Z, I2) + np.kron(I2, Z)
gz = np.real(np.diag(Zab))


def ch_Xdeph2(rho, s):
    r = Wab.conj().T @ rho @ Wab
    r = r * np.exp(-s * (gz[:, None] - gz[None, :]) ** 2 / 8)
    return Wab @ r @ Wab.conj().T


def ch_Zdeph2(rho, s):
    return rho * np.exp(-s * (gz[:, None] - gz[None, :]) ** 2 / 8)


def ch_depol2(rho, p):
    out = (1 - p) ** 2 * rho
    for q in range(2):
        ops = [np.kron(P, I2) if q == 0 else np.kron(I2, P) for P in PAULI]
        out = out  # handled below
    # independent depolarising on each of the two qubits
    r = rho
    for q in range(2):
        ops = [np.kron(P, I2) if q == 0 else np.kron(I2, P) for P in PAULI]
        r = (1 - p) * r + (p / 3) * sum(O @ r @ O for O in ops)
    return r


def ent_infid(chan, par):
    """1 - <Phi|(E (x) I)|Phi><Phi||Phi>  for a 2-qubit channel."""
    dd = 4
    Phi = np.zeros(dd * dd, dtype=complex)
    for i in range(dd):
        Phi[i * dd + i] = 1 / np.sqrt(dd)
    R = np.outer(Phi, Phi.conj()).reshape(dd, dd, dd, dd)
    # apply channel on the first factor
    out = np.zeros_like(R)
    for a in range(dd):
        for b in range(dd):
            blk = R[:, a, :, b]
            out[:, a, :, b] = chan(blk, par)
    out = out.reshape(dd * dd, dd * dd)
    return 1 - float(np.real(Phi.conj() @ out @ Phi))


TARGET = {'X': 4.22e-3, 'Z': 0.36e-3, 'D': 0.10e-3}
par = {}
par['X'] = brentq(lambda x: ent_infid(ch_Xdeph2, x) - TARGET['X'], 1e-9, 2.0)
par['Z'] = brentq(lambda x: ent_infid(ch_Zdeph2, x) - TARGET['Z'], 1e-9, 2.0)
par['D'] = brentq(lambda x: ent_infid(ch_depol2, x) - TARGET['D'], 1e-12, 0.5)

print("=" * 84)
print("Calibration of the derived channel against the measured MS error budget")
print("=" * 84)
for k, nm in [('X', 'pair X-dephasing (motional)'), ('Z', 'Z-dephasing (laser/B)'),
              ('D', 'depolarising (scattering)')]:
    ch = {'X': ch_Xdeph2, 'Z': ch_Zdeph2, 'D': ch_depol2}[k]
    print(f"  {nm:<32} target {TARGET[k]:.2e}  param {par[k]:.4e}  "
          f"achieved {ent_infid(ch, par[k]):.3e}")
print(f"  {'TOTAL':<32} {sum(TARGET.values()):.2e}   "
      f"(measured 4.6e-3, gate fidelity 99.52%)")

# full circuit ----------
n, d = 5, 32
edges = [(i, i + 1) for i in range(n - 1)]


def kron_at(n, mapping):
    return op_on(n, mapping)


def build(layers=2):
    ops, p = [], 0
    for _ in range(layers):
        for q in range(n):
            for P in (X, Z):
                ops.append(('u', op_on(n, {q: P}), p)); p += 1
        for (a, b) in edges:
            ops.append(('u', op_on(n, {a: X, b: X}), p)); p += 1
            ops.append(('noise', a, b))
    return ops, p


ops, npar = build()
theta = np.random.default_rng(11).uniform(0, 2 * np.pi, npar)
H = (-sum(op_on(n, {i: Z, i + 1: Z}) for i, _ in enumerate(edges))
     - sum(op_on(n, {i: X}) for i in range(n))).astype(complex)

WW, GX, GZ, DAMPX, DAMPZ, LOC = {}, {}, {}, {}, {}, {}
for (a, b) in edges:
    W = op_on(n, {a: Had, b: Had})
    Zop = op_on(n, {a: Z}) + op_on(n, {b: Z})
    g = np.real(np.diag(Zop))
    WW[(a, b)] = W
    GX[(a, b)] = op_on(n, {a: X}) + op_on(n, {b: X})
    GZ[(a, b)] = Zop
    DAMPX[(a, b)] = np.exp(-par['X'] * (g[:, None] - g[None, :]) ** 2 / 8)
    DAMPZ[(a, b)] = np.exp(-par['Z'] * (g[:, None] - g[None, :]) ** 2 / 8)
    LOC[(a, b)] = [[op_on(n, {q: P}) for P in PAULI] for q in (a, b)]


def noise(rho, a, b, use=('X', 'Z', 'D'), scale=1.0):
    key = (a, b)
    if 'X' in use:
        r = WW[key].conj().T @ rho @ WW[key]
        r = r * (DAMPX[key] ** scale)
        rho = WW[key] @ r @ WW[key].conj().T
    if 'Z' in use:
        rho = rho * (DAMPZ[key] ** scale)
    if 'D' in use:
        p = par['D'] * scale
        for qi in range(2):
            rho = (1 - p) * rho + (p / 3) * sum(O @ rho @ O
                                                for O in LOC[key][qi])
    return rho


def evolve(use=('X', 'Z', 'D'), scale=1.0):
    rho = np.zeros((d, d), dtype=complex); rho[0, 0] = 1.0
    rho0 = rho.copy()
    for op in ops:
        if op[0] == 'u':
            U = expm_pauli(op[1], theta[op[2]])
            rho = U @ rho @ U.conj().T; rho0 = U @ rho0 @ U.conj().T
        else:
            rho = noise(rho, op[1], op[2], use, scale)
    return rho, rho0


def conj_ops():
    """Generators conjugated to the end of the circuit, per noise point."""
    Us, keys = [], []
    for op in ops:
        if op[0] == 'u':
            U = expm_pauli(op[1], theta[op[2]])
            for j in range(len(Us)):
                Us[j] = U @ Us[j]
        else:
            Us.append(np.eye(d, dtype=complex)); keys.append((op[1], op[2]))
    return [(Ui @ GX[k] @ Ui.conj().T, Ui @ GZ[k] @ Ui.conj().T,
             [[Ui @ O @ Ui.conj().T for O in LOC[k][q]] for q in range(2)])
            for Ui, k in zip(Us, keys)]


CJ = conj_ops()


def heff(use=('X', 'Z', 'D'), scale=1.0):
    O = H.copy()
    for (Gx, Gz, Ps) in CJ:
        if 'X' in use:
            O = O + (par['X'] * scale / 8) * (Gx @ Gx @ H - 2*Gx @ H @ Gx + H @ Gx @ Gx)
        if 'Z' in use:
            O = O + (par['Z'] * scale / 8) * (Gz @ Gz @ H - 2*Gz @ H @ Gz + H @ Gz @ Gz)
        if 'D' in use:
            p = par['D'] * scale
            for q in range(2):
                O = O - (p / 3) * sum(A @ H @ A - H for A in Ps[q])
    return O


print("\n" + "=" * 84)
print("VD and the analytic correction on the CALIBRATED Forte channel")
print("=" * 84)
print(f"  {'components':>14} {'scale':>6} {'1-lam':>8} {'|raw|':>10} {'|VD|':>10} "
      f"{'|analytic|':>11} {'VD gain':>8} {'an gain':>8}")
for use, tag in [(('X',), 'X only'), (('Z',), 'Z only'), (('D',), 'depol only'),
                 (('X', 'Z', 'D'), 'FULL budget')]:
    for scale in ([1.0, 5.0] if use == ('X', 'Z', 'D') else [1.0]):
        rho, rho0 = evolve(use, scale)
        E0 = float(np.real(np.trace(H @ rho0)))
        lam = np.linalg.eigvalsh(rho).max()
        raw = abs(float(np.real(np.trace(H @ rho))) - E0)
        r2 = rho @ rho
        vd = abs(float(np.real(np.trace(H @ r2) / np.trace(r2))) - E0)
        an = abs(float(np.real(np.trace(heff(use, scale) @ rho))) - E0)
        print(f"  {tag:>14} {scale:6.1f} {1-lam:8.5f} {raw:10.3e} {vd:10.3e} "
              f"{an:11.3e} {raw/vd:8.2f} {raw/an:8.1f}")
print("\n  scale = multiplier on all error rates (1.0 = the measured 99.52% gate)")
