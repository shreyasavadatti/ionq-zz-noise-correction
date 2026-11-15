"""
1) Proper INTERLEAVED QAOA (start from |+>^n so dephasing actually acts),
   to test whether the VD-hurts-under-dephasing effect is ansatz-dependent.
2) Shot noise: bias is not the whole story. Compare RMSE = sqrt(bias^2 + var/N).

Key realisation for the cost comparison: the analytic correction is LINEAR in rho,
   Tr[H rho_hat] = Tr[(H + (s/2) sum_i [Jt_i,[Jt_i,H]]) rho] = Tr[H_eff rho]
so it needs ONE copy and no derangement circuit -- it is just a modified observable.
Its only extra cost is the larger Pauli weight of H_eff.
"""
import numpy as np
from qgt_analytic import op_on, expm_pauli, X, Y, Z

n = 5
d = 2 ** n
Zs = [op_on(n, {q: Z}) for q in range(n)]
Pl = {q: [op_on(n, {q: P}) for P in (X, Y, Z)] for q in range(n)}
edges = [(i, i + 1) for i in range(n - 1)]


def jz_diag():
    idx = np.arange(d)
    b = ((idx[:, None] >> np.arange(n - 1, -1, -1)) & 1)
    return (n - 2 * b.sum(1)) / 2.0


def build(kind, layers=2):
    """('u',G,idx) or ('noise',). QAOA starts from |+>^n (set separately)."""
    ops, p = [], 0
    for _ in range(layers):
        if kind == 'MS':
            for q in range(n):
                for P in (X, Z):
                    ops.append(('u', op_on(n, {q: P}), p)); p += 1
            for (a, b) in edges:
                ops.append(('u', op_on(n, {a: X, b: X}), p)); p += 1
                ops.append(('noise',))
        else:                                   # interleaved QAOA
            for (a, b) in edges:
                ops.append(('u', op_on(n, {a: Z, b: Z}), p)); p += 1
                ops.append(('noise',))
            for q in range(n):
                ops.append(('u', op_on(n, {q: X}), p)); p += 1
                ops.append(('noise',))
    return ops, p


def evolve(kind, ops, theta, noise, s):
    if kind == 'MS':
        psi = np.zeros(d, dtype=complex); psi[0] = 1.0
    else:
        psi = np.ones(d, dtype=complex) / np.sqrt(d)      # |+>^n
    rho = np.outer(psi, psi.conj()); rho0 = rho.copy()
    for op in ops:
        if op[0] == 'u':
            U = expm_pauli(op[1], theta[op[2]])
            rho = U @ rho @ U.conj().T; rho0 = U @ rho0 @ U.conj().T
        else:
            if noise == 'deph':
                for Zq in Zs:
                    rho = (1 - s/2) * rho + (s/2) * (Zq @ rho @ Zq)
            else:
                for q in range(n):
                    rho = (1-s)*rho + (s/3)*sum(P @ rho @ P for P in Pl[q])
    return rho, rho0


H = -sum(op_on(n, {i: Z, i+1: Z}) for i, _ in enumerate(edges)) \
    - sum(op_on(n, {i: X}) for i in range(n))
H = H.astype(complex)

print("=" * 92)
print("PART 1: is 'VD hurts under dephasing' ansatz-dependent?")
print("  proper interleaved QAOA from |+>^n vs MS/XX ansatz")
print("=" * 92)
print(f"{'ansatz':>7} {'noise':>6} {'s':>6} {'1-lam':>8} {'raw err':>11} "
      f"{'VD err':>11} {'gain':>8}  {'verdict':>12}")
rng = np.random.default_rng(11)
for kind in ['MS', 'QAOA']:
    ops, npar = build(kind)
    theta = rng.uniform(0, 2*np.pi, npar)
    for noise in ['deph', 'depol']:
        for s in [0.01, 0.03]:
            rho, rho0 = evolve(kind, ops, theta, noise, s)
            E0 = float(np.real(np.trace(H @ rho0)))
            lam = np.linalg.eigvalsh(rho).max()
            raw = abs(float(np.real(np.trace(H @ rho))) - E0)
            r2 = rho @ rho
            vd = abs(float(np.real(np.trace(H @ r2)/np.trace(r2))) - E0)
            g = raw/vd
            print(f"{kind:>7} {noise:>6} {s:6.3f} {1-lam:8.4f} {raw:11.3e} "
                  f"{vd:11.3e} {g:8.2f}  {'VD helps' if g>1 else 'VD HURTS':>12}")

print("\n" + "=" * 92)
print("PART 2: shot noise.  RMSE = sqrt(bias^2 + variance/N)")
print("=" * 92)
kind = 'MS'; ops, npar = build(kind)
theta = np.random.default_rng(11).uniform(0, 2*np.pi, npar)
JZ = jz_diag()


def jts(theta, ops):
    Us, out = [], []
    Jz = np.diag(JZ).astype(complex)
    for op in ops:
        if op[0] == 'u':
            U = expm_pauli(op[1], theta[op[2]])
            for k in range(len(Us)):
                Us[k] = U @ Us[k]
        else:
            Us.append(np.eye(d, dtype=complex))
    return [Uk @ Jz @ Uk.conj().T for Uk in Us]


def pauli_weight(O):
    """sum of |coeff| over the Pauli decomposition (measurement-cost proxy)."""
    tot = 0.0
    labels = [np.eye(2, dtype=complex), X, Y, Z]
    import itertools
    for combo in itertools.product(range(4), repeat=n):
        P = np.array([[1]], dtype=complex)
        for c in combo:
            P = np.kron(P, labels[c])
        tot += abs(complex(np.trace(P @ O)) / d)
    return tot


s = 0.02
rho, rho0 = evolve(kind, ops, theta, 'deph', s)
E0 = float(np.real(np.trace(H @ rho0)))
Jt = jts(theta, ops)
Heff = H + (s/2) * sum(A @ A @ H - 2*A @ H @ A + H @ A @ A for A in Jt)

def var_of(O, R):
    return float(np.real(np.trace(O @ O @ R) - np.trace(O @ R)**2))

b_raw = float(np.real(np.trace(H @ rho))) - E0
r2 = rho @ rho
b_vd = float(np.real(np.trace(H @ r2)/np.trace(r2))) - E0
b_an = float(np.real(np.trace(Heff @ rho))) - E0
v_raw, v_an = var_of(H, rho), var_of(Heff, rho)
purity = float(np.real(np.trace(r2)))
v_vd = v_raw / purity**2          # standard VD sampling-overhead approximation

print(f"  infidelity 1-lam = {1-np.linalg.eigvalsh(rho).max():.4f},  "
      f"purity Tr[rho^2] = {purity:.4f}")
print(f"  Pauli weight: H = {pauli_weight(H):.3f},  H_eff = {pauli_weight(Heff):.3f}")
print(f"\n  {'method':>12} {'bias':>11} {'variance':>11} {'copies':>7}")
for nm, b, v, c in [('unmitigated', b_raw, v_raw, 1), ('ESD/VD', b_vd, v_vd, 2),
                    ('analytic', b_an, v_an, 1)]:
    print(f"  {nm:>12} {b:11.3e} {v:11.4f} {c:>7}")
print(f"\n  {'shots N':>10} {'unmitigated':>13} {'ESD/VD':>13} {'analytic':>13}")
for N in [1e3, 1e4, 1e5, 1e6, 1e8]:
    r = [np.sqrt(b**2 + v/N) for b, v in
         [(b_raw, v_raw), (b_vd, v_vd), (b_an, v_an)]]
    print(f"  {N:10.0e} {r[0]:13.3e} {r[1]:13.3e} {r[2]:13.3e}")
print("\n  (VD also needs 2 copies AND a noisy derangement circuit, not modelled here")
print("   -- Hahn et al. show that circuit's own noise is the dominant practical cost.)")
