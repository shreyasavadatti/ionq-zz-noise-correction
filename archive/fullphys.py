"""
Self-contained rebuild of the full-physics channel and correction.
Channel per MS gate (a,b): pair S_x dephasing (Gd), S_x^2 dephasing (Gt),
Z dephasing (Gz), depolarising on a,b (pD), spectator depolarising on
neighbours (SPEC). Single-qubit gates: depolarising (P1Q).
Rates calibrated earlier against the published 99.52% MS budget.
"""
import itertools
import numpy as np
from qgt_analytic import op_on, expm_pauli, X, Y, Z

Had = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
PAU = [X, Y, Z]
LAB = [np.eye(2, dtype=complex), X, Y, Z]
Gd, Gt, Gz, pD, P1Q, SPEC = 8.44e-4, 6.33e-4, 1.80e-4, 5.0e-5, 2.0e-4, 1.0e-4


def setup(n, L=2):
    d = 2**n
    edges = [(i, i+1) for i in range(n-1)]
    LOC = [[op_on(n, {q: P}) for P in PAU] for q in range(n)]
    ops, p = [], 0
    for _ in range(L):
        for q in range(n):
            for P in (X, Z):
                ops.append(('u', op_on(n, {q: P}), p)); p += 1
                ops.append(('n1q', q))
        for (a, b) in edges:
            ops.append(('u', op_on(n, {a: X, b: X}), p)); p += 1
            ops.append(('ms', a, b))
    ch = {}
    for (a, b) in edges:
        W = op_on(n, {a: Had, b: Had})
        g = np.real(np.diag(op_on(n, {a: Z}) + op_on(n, {b: Z})))
        Gx = op_on(n, {a: X}) + op_on(n, {b: X})
        nb = [q for q in (a-1, a+1, b-1, b+1) if 0 <= q < n and q not in (a, b)]
        ch[(a, b)] = dict(W=W, Gx=Gx, Gxx=Gx @ Gx,
                          Gz=op_on(n, {a: Z}) + op_on(n, {b: Z}),
                          dd=np.exp(-Gd*(g[:, None]-g[None, :])**2/2),
                          dt=np.exp(-Gt*(g[:, None]**2-g[None, :]**2)**2/2),
                          dz=np.exp(-Gz*(g[:, None]-g[None, :])**2/2),
                          P=[LOC[a], LOC[b]], nb=[LOC[q] for q in nb])
    return dict(n=n, d=d, edges=edges, ops=ops, npar=p, ch=ch, LOC=LOC)


def hams(S):
    n, E = S['n'], S['edges']
    tf = (-sum(op_on(n, {i: Z, i+1: Z}) for i, _ in enumerate(E))
          - sum(op_on(n, {i: X}) for i in range(n))).astype(complex)
    he = sum(op_on(n, {i: P, i+1: P}) for i, _ in enumerate(E)
             for P in (X, Y, Z)).astype(complex)
    return {'TFIM': tf, 'Heisenberg': he}


def evolve(S, th, k=1):
    """k = noise amplification by repeating each noise block k times (ZNE folding)."""
    d, ops, ch, LOC = S['d'], S['ops'], S['ch'], S['LOC']
    rho = np.zeros((d, d), dtype=complex); rho[0, 0] = 1; r0 = rho.copy()
    for op in ops:
        if op[0] == 'u':
            U = expm_pauli(op[1], th[op[2]])
            rho = U @ rho @ U.conj().T; r0 = U @ r0 @ U.conj().T
        elif op[0] == 'n1q':
            for _ in range(k):
                rho = (1-P1Q)*rho + (P1Q/3)*sum(A @ rho @ A for A in LOC[op[1]])
        else:
            c = ch[(op[1], op[2])]
            for _ in range(k):
                r = c['W'].conj().T @ rho @ c['W']
                rho = c['W'] @ (r*c['dd']*c['dt']) @ c['W'].conj().T
                rho = rho*c['dz']
                for q in range(2):
                    rho = (1-pD)*rho + (pD/3)*sum(A @ rho @ A for A in c['P'][q])
                for Ls in c['nb']:
                    rho = (1-SPEC)*rho + (SPEC/3)*sum(A @ rho @ A for A in Ls)
    return rho, r0


def heff(S, th, H, rd=Gd, rt=Gt, rz=Gz, rp=pD, r1=P1Q, rs=SPEC, k=1.0):
    """First-order corrected observable. Rates can be altered to test misspecification;
    k scales every rate (used for ZNE-consistent corrections)."""
    ops, ch, LOC, d = S['ops'], S['ch'], S['LOC'], S['d']
    # suffix unitaries: product of all gates after index j
    suf = [None]*len(ops); U = np.eye(d, dtype=complex)
    for j in range(len(ops)-1, -1, -1):
        suf[j] = U
        if ops[j][0] == 'u':
            U = U @ expm_pauli(ops[j][1], th[ops[j][2]])
    O = H.copy()
    def deph(rate, base, Uj):
        A = Uj @ base @ Uj.conj().T
        return (rate*k/2)*(A @ A @ H - 2*A @ H @ A + H @ A @ A)
    def dep(rate, Ls, Uj):
        acc = np.zeros_like(H)
        for A0 in Ls:
            A = Uj @ A0 @ Uj.conj().T
            acc = acc - (rate*k/3)*(A @ H @ A - H)
        return acc
    for j, op in enumerate(ops):
        Uj = suf[j]
        if op[0] == 'n1q':
            if r1:
                O = O + dep(r1, LOC[op[1]], Uj)
        elif op[0] == 'ms':
            c = ch[(op[1], op[2])]
            if rd: O = O + deph(rd, c['Gx'], Uj)
            if rt: O = O + deph(rt, c['Gxx'], Uj)
            if rz: O = O + deph(rz, c['Gz'], Uj)
            if rp:
                for q in range(2):
                    O = O + dep(rp, c['P'][q], Uj)
            if rs:
                for Ls in c['nb']:
                    O = O + dep(rs, Ls, Uj)
    return O


def pauli_terms(O, n):
    d = 2**n; out = []
    for combo in itertools.product(range(4), repeat=n):
        P = np.array([[1]], dtype=complex)
        for c in combo:
            P = np.kron(P, LAB[c])
        c0 = float(np.real(np.trace(P @ O))/d)
        if abs(c0) > 1e-12:
            out.append((c0, P, sum(1 for c in combo if c)))
    return out


def E(O, rho):
    return float(np.real(np.trace(O @ rho)))
