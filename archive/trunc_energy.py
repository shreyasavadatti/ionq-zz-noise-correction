"""
Does truncation converge faster in ENERGY than in OPERATOR norm?

Earlier table measured ||H_eff(M) - H_eff|| / ||H_eff - H||, which grows with
depth. But the discarded high-weight terms are evaluated on a NOISY state, which
suppresses high-weight expectation values. If so, the energy error from
truncation is much smaller than the operator error, and the usable depth extends.

Also checks the claim that Pauli noise is transparent to forward propagation of
Pauli generators, E(A rho A) = A E(rho) A, so 'noise-damped propagation' as
originally proposed has no effect.
"""
import sys
import numpy as np
from qgt_analytic import op_on, expm_pauli, X, Y, Z

Had = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
PAU = [X, Y, Z]
LAB = [np.eye(2, dtype=complex), X, Y, Z]
Gd, Gt, Gz, pD, p1Q = 8.44e-4, 6.33e-4, 1.80e-4, 5.0e-5, 2.0e-4

# transparency check ----------------
rng0 = np.random.default_rng(0)
A0 = rng0.normal(size=(4, 4)) + 1j * rng0.normal(size=(4, 4))
rho_t = A0 @ A0.conj().T; rho_t /= np.trace(rho_t)
def depol2(r, p=0.05):
    for q in range(2):
        O = [np.kron(P, LAB[0]) if q == 0 else np.kron(LAB[0], P) for P in PAU]
        r = (1-p)*r + (p/3)*sum(o @ r @ o for o in O)
    return r
Wab = np.kron(Had, Had)
gz = np.real(np.diag(np.kron(Z, LAB[0]) + np.kron(LAB[0], Z)))
def collX(r, G=0.05):
    rr = Wab.conj().T @ r @ Wab
    return Wab @ (rr * np.exp(-G*(gz[:, None]-gz[None, :])**2/2)) @ Wab.conj().T
Ap = np.kron(Y, X)
for nm, ch in [('Pauli (depolarising)', depol2), ('collective X-dephasing', collX)]:
    diff = np.abs(ch(Ap @ rho_t @ Ap) - Ap @ ch(rho_t) @ Ap).max()
    print(f"  E(A rho A) vs A E(rho) A, {nm:<24}: max diff {diff:.2e}")
print()

# circuit + channel ----------------
def setup(n, L):
    d = 2**n; edges = [(i, i+1) for i in range(n-1)]
    LOC = [[op_on(n, {q: P}) for P in PAU] for q in range(n)]
    ops, p = [], 0
    for _ in range(L):
        for q in range(n):
            for lab, P in ((1, X), (3, Z)):
                s = [0]*n; s[q] = lab
                ops.append(('u', op_on(n, {q: P}), p, tuple(s))); p += 1
                ops.append(('n1q', q))
        for (a, b) in edges:
            s = [0]*n; s[a] = 1; s[b] = 1
            ops.append(('u', op_on(n, {a: X, b: X}), p, tuple(s))); p += 1
            ops.append(('ms', a, b))
    ch = {}
    for (a, b) in edges:
        W = op_on(n, {a: Had, b: Had})
        g = np.real(np.diag(op_on(n, {a: Z}) + op_on(n, {b: Z})))
        Gx = op_on(n, {a: X}) + op_on(n, {b: X})
        ch[(a, b)] = dict(W=W, Gx=Gx, Gxx=Gx @ Gx, Gz=op_on(n, {a: Z}) + op_on(n, {b: Z}),
            dd=np.exp(-Gd*(g[:, None]-g[None, :])**2/2),
            dt=np.exp(-Gt*(g[:, None]**2-g[None, :]**2)**2/2),
            dz=np.exp(-Gz*(g[:, None]-g[None, :])**2/2), P=[LOC[a], LOC[b]])
    return d, edges, ops, p, ch, LOC

def evolve(d, ops, ch, LOC, th):
    rho = np.zeros((d, d), dtype=complex); rho[0, 0] = 1; r0 = rho.copy()
    for op in ops:
        if op[0] == 'u':
            U = expm_pauli(op[1], th[op[2]]); rho = U@rho@U.conj().T; r0 = U@r0@U.conj().T
        elif op[0] == 'n1q':
            rho = (1-p1Q)*rho + (p1Q/3)*sum(A@rho@A for A in LOC[op[1]])
        else:
            c = ch[(op[1], op[2])]
            r = c['W'].conj().T@rho@c['W']
            rho = c['W']@(r*c['dd']*c['dt'])@c['W'].conj().T
            rho = rho*c['dz']
            for q in range(2):
                rho = (1-pD)*rho + (pD/3)*sum(A@rho@A for A in c['P'][q])
    return rho, r0

def gens(ops, ch, LOC, n):
    """(index in ops, kind, rate, matrix, pauli-dict) for every generator."""
    out = []
    for i, op in enumerate(ops):
        if op[0] == 'n1q':
            for lab in (1, 2, 3):
                s = [0]*n; s[op[1]] = lab
                out.append((i, 'dep', p1Q, LOC[op[1]][lab-1], {tuple(s): 1+0j}))
        elif op[0] == 'ms':
            a, b = op[1], op[2]; c = ch[(a, b)]
            sx = {}; sz = {}
            for q in (a, b):
                s = [0]*n; s[q] = 1; sx[tuple(s)] = 1+0j
                s = [0]*n; s[q] = 3; sz[tuple(s)] = 1+0j
            s = [0]*n; s[a] = 1; s[b] = 1
            sxx = {tuple(s): 2+0j, tuple([0]*n): 2+0j}
            out += [(i, 'deph', Gd, c['Gx'], sx), (i, 'deph', Gt, c['Gxx'], sxx),
                    (i, 'deph', Gz, c['Gz'], sz)]
            for qi, q in enumerate((a, b)):
                for lab in (1, 2, 3):
                    s = [0]*n; s[q] = lab
                    out.append((i, 'dep', pD, c['P'][qi][lab-1], {tuple(s): 1+0j}))
    return out

def accumulate(H, items):
    O = H.copy()
    for kind, rate, A in items:
        if kind == 'deph':
            O = O + (rate/2)*(A@A@H - 2*A@H@A + H@A@A)
        else:
            O = O - (rate/3)*(A@H@A - H)
    return O

def heff_exact(H, ops, th, G):
    items = []
    for (i, kind, rate, A, _) in G:
        U = np.eye(H.shape[0], dtype=complex)
        for op in ops[i+1:]:
            if op[0] == 'u':
                U = expm_pauli(op[1], th[op[2]]) @ U
        items.append((kind, rate, U@A@U.conj().T))
    return accumulate(H, items)

MT = [[(1, 0), (1, 1), (1, 2), (1, 3)], [(1, 1), (1, 0), (1j, 3), (-1j, 2)],
      [(1, 2), (-1j, 3), (1, 0), (1j, 1)], [(1, 3), (1j, 2), (-1j, 1), (1, 0)]]
_memo = {}
def pmul(g, s):
    k = (g, s)
    if k not in _memo:
        ph, o = 1+0j, []
        for p, q in zip(g, s):
            f, r = MT[p][q]; ph *= f; o.append(r)
        _memo[k] = (ph, tuple(o))
    return _memo[k]
def anti(g, s):
    return sum(1 for p, q in zip(g, s) if p and q and p != q) % 2 == 1

def to_mat(ps, n):
    d = 2**n; O = np.zeros((d, d), dtype=complex)
    for st, co in ps.items():
        P = np.array([[1]], dtype=complex)
        for c in st:
            P = np.kron(P, LAB[c])
        O += co*P
    return O

def heff_trunc(H, ops, th, G, n, M):
    items = []
    for (i, kind, rate, _, ps) in G:
        cur = dict(ps)
        for op in ops[i+1:]:
            if op[0] != 'u':
                continue
            g, t = op[3], th[op[2]]; c, s = np.cos(t), np.sin(t); new = {}
            for st, co in cur.items():
                if anti(g, st):
                    new[st] = new.get(st, 0) + c*co
                    ph, r = pmul(g, st); new[r] = new.get(r, 0) + (-1j)*s*co*ph
                else:
                    new[st] = new.get(st, 0) + co
            if len(new) > M:
                keep = sorted(new, key=lambda k: -abs(new[k]))[:M]
                new = {k: new[k] for k in keep}
            cur = new
        items.append((kind, rate, to_mat(cur, n)))
    return accumulate(H, items)

# run ----------------
n = 5
layers = [int(x) for x in sys.argv[1:]] or [2, 4, 6]
Ms = [4, 8, 16, 32, 64]
for L in layers:
    d, edges, ops, npar, ch, LOC = setup(n, L)
    H = (-sum(op_on(n, {i: Z, i+1: Z}) for i, _ in enumerate(edges))
         - sum(op_on(n, {i: X}) for i in range(n))).astype(complex)
    G = gens(ops, ch, LOC, n)
    op_err = {M: [] for M in Ms}; en_num = {M: [] for M in Ms}; den = []
    for s in range(3):
        th = np.random.default_rng(2200+s).uniform(0, 2*np.pi, npar)
        rho, r0 = evolve(d, ops, ch, LOC, th)
        E0 = np.real(np.trace(H@r0)); Er = np.real(np.trace(H@rho))
        Hx = heff_exact(H, ops, th, G); Ex = np.real(np.trace(Hx@rho))
        den.append(abs(Ex-Er))
        for M in Ms:
            HM = heff_trunc(H, ops, th, G, n, M)
            op_err[M].append(np.linalg.norm(HM-Hx)/np.linalg.norm(Hx-H))
            en_num[M].append(abs(np.real(np.trace(HM@rho))-Ex))
    print(f"layers={L} ({4*L} MS gates)")
    print(f"  {'M':>4} {'operator err':>13} {'energy err':>11} {'ratio':>7}")
    for M in Ms:
        oe = np.mean(op_err[M]); ee = np.mean(en_num[M])/np.mean(den)
        print(f"  {M:>4} {oe:13.3f} {ee:11.3f} {oe/max(ee,1e-12):7.1f}x")
    sys.stdout.flush()
