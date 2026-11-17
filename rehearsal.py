#!/usr/bin/env python3
"""
forte-1 rehearsal for the noise-aware observable correction.

Modes
  plan     Offline. Builds the circuit, converts it to IonQ native gates (GPI, GPI2, ZZ),
           runs every self-check, prints the measurement plan, the predicted results
           under two noise models, and the shot budget. No network, no API key.
  dryrun   Offline. End-to-end test of the estimator: samples shots locally from the
           derived-channel model and pushes them through the same code that
           processes real results.
  submit   Sends the native circuits to IonQ's cloud simulator (free, does not draw on
           credits) with noise_model forte-1. Writes job IDs to jobs.json.
           Needs IONQ_API_KEY in the environment.
  collect  Fetches counts for the jobs in jobs.json and reports raw, readout-mitigated, ZNE
           and corrected estimates against the exact energy.

Every run now includes two readout-calibration circuits (all-0, all-1). If zz_channel.json
from zzchar.py exists in the folder it is picked up automatically and the learned ZZ-frame
H_eff is added as a fourth estimator (--channel to point elsewhere).

Requirements: pip install qiskit qiskit-ionq numpy
Conventions: everything handed to Qiskit is little-endian (qubit 0 is the rightmost
character of a Pauli label or bitstring). The physics model is written big-endian and
converted once, by to_q(); plan mode checks that conversion.
"""
import argparse
import json
import os
import sys

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import Operator, SparsePauliOp, Statevector

# constants
I2 = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)
HAD = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
PAU = [X, Y, Z]

# Derived MS/ZZ-gate channel, calibrated against the published 99.52% gate budget.
GD, GT, GZ, PD, P1Q, SPEC = 8.44e-4, 6.33e-4, 1.80e-4, 5.0e-5, 2.0e-4, 1.0e-4
# Documented forte-1 depolarising parameters (pre-September-2025 model, per IonQ docs).
R1Q, R2Q = 0.0002666666666666667, 0.004949333333333333

N, LAYERS = 5, 5             # 5 qubits, 5 layers = 20 two-qubit gates (hardware demo)
SEED_BASE = 1000             # circuit chosen from seeds SEED_BASE+0..9 by a fixed rule


# helpers
def op_on(n, ops):
    """Big-endian embedding (qubit 0 leftmost in the Kronecker product)."""
    M = np.array([[1]], dtype=complex)
    for q in range(n):
        M = np.kron(M, ops.get(q, I2))
    return M


def expm_pauli(G, t):
    return np.cos(t / 2) * np.eye(G.shape[0], dtype=complex) - 1j * np.sin(t / 2) * G


def to_q(M, n=N):
    """Big-endian operator -> Qiskit little-endian operator."""
    perm = list(range(n - 1, -1, -1)) + list(range(2 * n - 1, n - 1, -1))
    return M.reshape([2] * (2 * n)).transpose(perm).reshape(2 ** n, 2 ** n)


def embed_le(U, q, n=N):
    """Little-endian embedding of a 1-qubit operator on qubit q."""
    M = np.array([[1]], dtype=complex)
    for k in range(n - 1, -1, -1):
        M = np.kron(M, U if k == q else I2)
    return M


def zz_diag(t, a, b, n=N):
    idx = np.arange(2 ** n)
    za = 1 - 2 * ((idx >> a) & 1)
    zb = 1 - 2 * ((idx >> b) & 1)
    return np.exp(-1j * np.pi * t * za * zb)


def gpi(phi):
    return np.array([[0, np.exp(-2j * np.pi * phi)], [np.exp(2j * np.pi * phi), 0]])


def gpi2(phi):
    return np.array([[1, -1j * np.exp(-2j * np.pi * phi)],
                     [-1j * np.exp(2j * np.pi * phi), 1]]) / np.sqrt(2)


def rz(t):
    return np.diag([np.exp(-1j * t / 2), np.exp(1j * t / 2)])


# abstract model
def model(n=N, L=LAYERS):
    """Big-endian description of the ansatz and the derived noise channel."""
    d = 2 ** n
    edges = [(i, i + 1) for i in range(n - 1)]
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
        W = op_on(n, {a: HAD, b: HAD})
        g = np.real(np.diag(op_on(n, {a: Z}) + op_on(n, {b: Z})))
        Gx = op_on(n, {a: X}) + op_on(n, {b: X})
        nb = [q for q in (a - 1, a + 1, b - 1, b + 1) if 0 <= q < n and q not in (a, b)]
        ch[(a, b)] = dict(W=W, Gx=Gx, Gxx=Gx @ Gx,
                          Gz=op_on(n, {a: Z}) + op_on(n, {b: Z}),
                          dd=np.exp(-GD * (g[:, None] - g[None, :]) ** 2 / 2),
                          dt=np.exp(-GT * (g[:, None] ** 2 - g[None, :] ** 2) ** 2 / 2),
                          dz=np.exp(-GZ * (g[:, None] - g[None, :]) ** 2 / 2),
                          P=[LOC[a], LOC[b]], nb=[LOC[q] for q in nb])
    return dict(n=n, d=d, edges=edges, ops=ops, npar=p, ch=ch, LOC=LOC)


def evolve(S, th, k=1, noisy=True):
    """Density matrix under the derived channel. k repeats each noise block (folding)."""
    d, ops, ch, LOC = S['d'], S['ops'], S['ch'], S['LOC']
    rho = np.zeros((d, d), dtype=complex); rho[0, 0] = 1
    for op in ops:
        if op[0] == 'u':
            U = expm_pauli(op[1], th[op[2]]); rho = U @ rho @ U.conj().T
        elif not noisy:
            continue
        elif op[0] == 'n1q':
            for _ in range(k):
                rho = (1 - P1Q) * rho + (P1Q / 3) * sum(A @ rho @ A for A in LOC[op[1]])
        else:
            c = ch[(op[1], op[2])]
            for _ in range(k):
                r = c['W'].conj().T @ rho @ c['W']
                rho = c['W'] @ (r * c['dd'] * c['dt']) @ c['W'].conj().T
                rho = rho * c['dz']
                for qq in range(2):
                    rho = (1 - PD) * rho + (PD / 3) * sum(A @ rho @ A for A in c['P'][qq])
                for Ls in c['nb']:
                    rho = (1 - SPEC) * rho + (SPEC / 3) * sum(A @ rho @ A for A in Ls)
    return rho


def heff_derived(S, th, H):
    """First-order corrected observable for the derived channel (big-endian)."""
    ops, ch, LOC, d = S['ops'], S['ch'], S['LOC'], S['d']
    suf = [None] * len(ops); U = np.eye(d, dtype=complex)
    for j in range(len(ops) - 1, -1, -1):
        suf[j] = U
        if ops[j][0] == 'u':
            U = U @ expm_pauli(ops[j][1], th[ops[j][2]])
    O = H.copy()

    def deph(rate, base, Uj):
        A = Uj @ base @ Uj.conj().T
        return (rate / 2) * (A @ A @ H - 2 * A @ H @ A + H @ A @ A)

    def dep(rate, Ls, Uj):
        acc = np.zeros_like(H)
        for A0 in Ls:
            A = Uj @ A0 @ Uj.conj().T
            acc -= (rate / 3) * (A @ H @ A - H)
        return acc

    for j, op in enumerate(ops):
        Uj = suf[j]
        if op[0] == 'n1q':
            O = O + dep(P1Q, LOC[op[1]], Uj)
        elif op[0] == 'ms':
            c = ch[(op[1], op[2])]
            O = O + deph(GD, c['Gx'], Uj) + deph(GT, c['Gxx'], Uj) + deph(GZ, c['Gz'], Uj)
            for qq in range(2):
                O = O + dep(PD, c['P'][qq], Uj)
            for Ls in c['nb']:
                O = O + dep(SPEC, Ls, Uj)
    return O


def tfim(n=N):
    return (-sum(op_on(n, {i: Z, i + 1: Z}) for i in range(n - 1))
            - sum(op_on(n, {i: X}) for i in range(n))).astype(complex)


# circuits
def abstract_circuit(th, n=N, L=LAYERS):
    qc = QuantumCircuit(n); p = 0
    for _ in range(L):
        for q in range(n):
            qc.rx(th[p], q); p += 1
            qc.rz(th[p], q); p += 1
        for a in range(n - 1):
            qc.rxx(th[p], a, a + 1); p += 1
    return qc


ZZ_ANGLE = None   # turns; if set, every entangling gate uses this angle


def fix_zz(th, n=N, L=LAYERS):
    """Set every entangling angle to ZZ_ANGLE so the circuit only uses the gate angle at
    which the hardware error model was measured."""
    if ZZ_ANGLE is None:
        return th
    th = np.array(th, dtype=float).copy(); p = 0
    for _ in range(L):
        p += 2 * n
        for _ in range(n - 1):
            th[p] = 2 * np.pi * ZZ_ANGLE; p += 1
    return th


def prep_basis_circuit(th, L=LAYERS):
    """Abstract circuit lowered to {rz, sx, x, rzz}. Done once so the state-preparation
    gate list is identical in every measurement circuit."""
    return transpile(abstract_circuit(th, L=L), basis_gates=['rz', 'sx', 'x', 'rzz'],
                     optimization_level=1, seed_transpiler=7)


def lower_ops(qc):
    out = []
    for inst in qc.data:
        nm = inst.operation.name
        if nm in ('barrier', 'measure'):
            continue
        out.append((nm, [qc.find_bit(q).index for q in inst.qubits],
                    [float(p) for p in inst.operation.params]))
    return out


def basis_ops(basis):
    """basis: little-endian string over I/X/Y/Z, e.g. 'XXIZZ' (rightmost = qubit 0).
    Appends rotations taking the measured Pauli to Z."""
    n = len(basis); ops = []
    for q in range(n):
        b = basis[n - 1 - q]
        if b == 'X':                               # H = rz(pi/2) sx rz(pi/2)
            ops += [('rz', [q], [np.pi / 2]), ('sx', [q], []), ('rz', [q], [np.pi / 2])]
        elif b == 'Y':                             # H S^dagger
            ops += [('rz', [q], [-np.pi / 2]), ('rz', [q], [np.pi / 2]), ('sx', [q], []),
                    ('rz', [q], [np.pi / 2])]
    return ops


# IonQ billing with debiasing off: the larger of a fixed per-circuit minimum (confirmed by
# IonQ, November 2026) and a per-gate-shot charge (estimated rates; check the total with
# IonQ's resource estimator before submitting).
MIN_CIRCUIT = 25.79
RATE_1Q, RATE_2Q = 0.000220, 0.000975


def circuit_cost(nat, shots):
    n1 = sum(1 for g in nat if g[0] != 'zz') + N        # + basis rotations
    n2 = sum(1 for g in nat if g[0] == 'zz')
    return max(MIN_CIRCUIT, (RATE_1Q * n1 + RATE_2Q * n2) * shots)


POSITIVE_ZZ = True   # IonQ has not confirmed that Forte accepts negative ZZ angles


def to_native(ops, n=N, fold=1):
    """Push all rz into a phase frame (virtual on IonQ); emit GPI, GPI2, ZZ in turns.
    fold=3 replaces each ZZ(t) by ZZ(t) ZZ(-t) ZZ(t) for zero-noise extrapolation.
    Returns (native gate list, final frame angles)."""
    frame = [0.0] * n; nat = []
    for nm, qs, ps in ops:
        if nm == 'rz':
            frame[qs[0]] += ps[0]
        elif nm == 'sx':
            nat.append(('gpi2', qs, (-frame[qs[0]] / (2 * np.pi)) % 1.0))
        elif nm == 'x':
            nat.append(('gpi', qs, (-frame[qs[0]] / (2 * np.pi)) % 1.0))
        elif nm == 'rzz':
            t = ps[0] / (2 * np.pi)
            t = (t + 0.5) % 1.0 - 0.5                  # global phase only
            if t > 0.25:                               # RZZ(theta) = RZZ(theta - pi) Z(x)Z
                t -= 0.5; frame[qs[0]] += np.pi; frame[qs[1]] += np.pi
            elif t < -0.25:
                t += 0.5; frame[qs[0]] += np.pi; frame[qs[1]] += np.pi
            if abs(t) > 1e-12:
                reps = [t] if fold == 1 else [t, -t, t]
                for tt in reps:
                    if tt < 0 and POSITIVE_ZZ:
                        # ZZ(-t) = X_a ZZ(t) X_a; X_a is a GPI in the current frame
                        x = ('gpi', [qs[0]], (-frame[qs[0]] / (2 * np.pi)) % 1.0)
                        nat += [x, ('zz', qs, -tt), x]
                    else:
                        nat.append(('zz', qs, tt))
        else:
            raise ValueError(f"unexpected gate {nm}")
    return nat, frame


def native_qiskit(nat, n=N, measure=True):
    from qiskit_ionq import GPIGate, GPI2Gate, ZZGate
    qc = QuantumCircuit(n)
    for nm, qs, p in nat:
        if nm == 'gpi':
            qc.append(GPIGate(p), qs)
        elif nm == 'gpi2':
            qc.append(GPI2Gate(p), qs)
        else:
            qc.append(ZZGate(p), qs)
    if measure:
        qc.measure_all()
    return qc


def native_unitary(nat, n=N):
    U = np.eye(2 ** n, dtype=complex)
    for nm, qs, p in nat:
        if nm == 'zz':
            U = zz_diag(p, qs[0], qs[1], n)[:, None] * U
        else:
            U = embed_le(gpi(p) if nm == 'gpi' else gpi2(p), qs[0], n) @ U
    return U


def frame_unitary(frame, n=N):
    U = np.eye(2 ** n, dtype=complex)
    for q, f in enumerate(frame):
        U = embed_le(rz(f), q, n) @ U
    return U


# native-level depolarising model
def native_depol_state(nat, n=N):
    """Density matrix under the documented forte-1 depolarising model (little-endian).
    The final rz frame is omitted; callers measuring in Z after basis change are unaffected,
    callers wanting the state apply frame_unitary themselves."""
    d = 2 ** n
    rho = np.zeros((d, d), dtype=complex); rho[0, 0] = 1
    P1 = {q: [embed_le(P, q, n) for P in PAU] for q in range(n)}
    for nm, qs, p in nat:
        if nm == 'zz':
            D = zz_diag(p, qs[0], qs[1], n); rho = D[:, None] * rho * D.conj()[None, :]
            a, b = qs
            Ps = [Pa @ Pb for Pa in [np.eye(d)] + P1[a] for Pb in [np.eye(d)] + P1[b]][1:]
            rho = (1 - 15 * R2Q / 16) * rho + (R2Q / 16) * sum(P @ rho @ P for P in Ps)
        else:
            U = embed_le(gpi(p) if nm == 'gpi' else gpi2(p), qs[0], n)
            rho = U @ rho @ U.conj().T
            rho = (1 - 3 * R1Q / 4) * rho + (R1Q / 4) * sum(P @ rho @ P for P in P1[qs[0]])
    return rho


def heff_native_depol(nat, frame, Hq, n=N):
    """First-order corrected observable for the documented depolarising model,
    noise after every native gate (little-endian)."""
    d = 2 ** n
    P1 = {q: [embed_le(P, q, n) for P in PAU] for q in range(n)}
    Fr = frame_unitary(frame, n)
    suf = [None] * len(nat); U = Fr
    for j in range(len(nat) - 1, -1, -1):
        suf[j] = U
        U = U @ native_unitary([nat[j]], n)
    O = Hq.copy()
    for j, (nm, qs, p) in enumerate(nat):
        Uj = suf[j]
        if nm == 'zz':
            a, b = qs
            Ps = [Pa @ Pb for Pa in [np.eye(d)] + P1[a] for Pb in [np.eye(d)] + P1[b]][1:]
            w = R2Q / 16
        else:
            Ps = P1[qs[0]]; w = R1Q / 4
        for P in Ps:
            A = Uj @ P @ Uj.conj().T
            O = O - w * (A @ Hq @ A - Hq)
    return O


# ZZ-frame learned channel
ZZCH = None   # dict(delta, p_zz, p_z, p_d, ref) from zz_channel.json; rates scale with |t|/ref


def load_channel(path, nat=None):
    """Load the rates learned by zzchar.py at one or more gate angles.

    With two or more angles, each rate is interpolated linearly in |t| between the
    measured angles and held constant outside them, so the data decide whether the
    error is constant per gate or grows with the angle. With a single angle, rates
    are assumed proportional to |t| and this assumption is printed."""
    J = json.load(open(path))
    pts = []
    for key, c in J['channels'].items():
        sh = float(c['shift']) if np.isfinite(c['shift']) else 0.0
        pts.append([float(key), max(c['p_d'], 0.0), max(c['p_z'], 0.0), max(c['p_zz'], 0.0), sh])
    pts.sort()
    ch = dict(points=pts, source=path)
    print(f"ZZ-frame channel from {path}, learned at theta = "
          + ", ".join(f"{p[0]:g}" for p in pts))
    for th, pd, pz, pzz, sh in pts:
        print(f"   theta {th:<5g} p_d {pd:.5f}  p_z {pz:.5f}  p_zz {pzz:.5f}  shift {sh:+.5f} turns")
    if len(pts) == 1:
        print("   one angle only: rates assumed proportional to |t| (measure two angles to test this)")
    return ch


def zz_rates(ch, t):
    """Learned error rates for a ZZ(t) gate. The coherent shift keeps the sign of t."""
    pts = np.array(ch['points'])
    a = abs(t)
    if len(pts) == 1:
        sc = a / pts[0, 0]
        v = pts[0, 1:] * sc
    else:
        v = np.array([np.interp(a, pts[:, 0], pts[:, i]) for i in range(1, 5)])
    v[:3] = np.clip(v[:3], 0.0, None)
    return dict(p_d=v[0], p_z=v[1], p_zz=v[2], shift=np.sign(t) * v[3])


def zz_state(nat, ch, n=N):
    """Density matrix under the learned ZZ-frame channel after each ZZ gate, documented
    depolarising R1Q after single-qubit gates (little-endian, final frame omitted)."""
    d = 2 ** n
    rho = np.zeros((d, d), dtype=complex); rho[0, 0] = 1
    P1 = {q: [embed_le(P, q, n) for P in PAU] for q in range(n)}
    for nm, qs, p in nat:
        if nm == 'zz':
            a, b = qs; r = zz_rates(ch, p)
            D = zz_diag(p + r['shift'], a, b, n); rho = D[:, None] * rho * D.conj()[None, :]
            Zab = np.real(zz_diag(0.5, a, b, n) * 1j)           # ZaZb eigenvalues
            Za, Zb = np.real(np.diag(embed_le(Z, a, n))), np.real(np.diag(embed_le(Z, b, n)))
            for g, pr in ((Zab, r['p_zz']), (Za, r['p_z']), (Zb, r['p_z'])):
                rho = (1 - pr) * rho + pr * (g[:, None] * rho * g[None, :])
            Ps = [Pa @ Pb for Pa in [np.eye(d)] + P1[a] for Pb in [np.eye(d)] + P1[b]][1:]
            rho = (1 - r['p_d']) * rho + (r['p_d'] / 15) * sum(P @ rho @ P for P in Ps)
        else:
            U = embed_le(gpi(p) if nm == 'gpi' else gpi2(p), qs[0], n)
            rho = U @ rho @ U.conj().T
            rho = (1 - 3 * R1Q / 4) * rho + (R1Q / 4) * sum(P @ rho @ P for P in P1[qs[0]])
    return rho


def heff_zz(nat, frame, Hq, ch, n=N):
    """First-order corrected observable for the learned ZZ-frame channel. The coherent
    shift is inverted exactly, the incoherent terms to first order (little-endian)."""
    d = 2 ** n
    P1 = {q: [embed_le(P, q, n) for P in PAU] for q in range(n)}
    Fr = frame_unitary(frame, n)
    suf = [None] * len(nat); U = Fr
    for j in range(len(nat) - 1, -1, -1):
        suf[j] = U
        U = U @ native_unitary([nat[j]], n)
    O = Hq.copy()
    for j, (nm, qs, p) in enumerate(nat):
        Uj = suf[j]
        if nm == 'zz':
            a, b = qs; r = zz_rates(ch, p)
            S = Uj @ np.diag(zz_diag(r['shift'], a, b, n)) @ Uj.conj().T
            O = O - (S.conj().T @ Hq @ S - Hq)
            Zab = embed_le(Z, a, n) @ embed_le(Z, b, n)
            for G, pr in ((Zab, r['p_zz']), (embed_le(Z, a, n), r['p_z']), (embed_le(Z, b, n), r['p_z'])):
                A = Uj @ G @ Uj.conj().T
                O = O - pr * (A @ Hq @ A - Hq)
            Ps = [Pa @ Pb for Pa in [np.eye(d)] + P1[a] for Pb in [np.eye(d)] + P1[b]][1:]
            w = r['p_d'] / 15
        else:
            Ps = P1[qs[0]]; w = R1Q / 4
        for P in Ps:
            A = Uj @ P @ Uj.conj().T
            O = O - w * (A @ Hq @ A - Hq)
    return O


# readout calibration
def readout_circuits(n=N):
    """all-|0> and all-|1> (GPI(0) on every ion): per-ion confusion matrix."""
    return [("ro_0", 0, -1, []), ("ro_1", 0, -1, [('gpi', [q], 0.0) for q in range(n)])]


def readout_cal(counts0, counts1, n=N):
    """per-ion [p(1|0), p(0|1)] from the two calibration circuits (little-endian bits)."""
    cal = []
    for q in range(n):
        s0 = sum(counts0.values()); s1 = sum(counts1.values())
        e0 = sum(c for b, c in counts0.items() if b[n - 1 - q] == '1') / s0
        e1 = sum(c for b, c in counts1.items() if b[n - 1 - q] == '0') / s1
        cal.append((e0, e1))
    return cal


def ro_invert(counts, cal, n=N):
    """Tensor-product readout inversion on a counts dict; returns float pseudo-counts."""
    v = np.zeros(2 ** n)
    for b, c in counts.items():
        v[int(b, 2)] += c
    v = v.reshape([2] * n)
    for q in range(n):
        e0, e1 = cal[q]
        Minv = np.linalg.inv(np.array([[1 - e0, e1], [e0, 1 - e1]]))
        ax = n - 1 - q                                  # little-endian: qubit q is axis n-1-q
        v = np.moveaxis(np.tensordot(Minv, v, axes=([1], [ax])), 0, ax)
    v = v.reshape(-1)
    return {format(i, f'0{n}b'): float(x) for i, x in enumerate(v) if abs(x) > 1e-12}


# measurement plan
def pauli_op(Mq, tol=1e-12, n=N):
    """Exact Pauli decomposition by traces. (Qiskit's SparsePauliOp.from_operator
    drops some coefficients near 1e-5 here; plan mode checks this.)"""
    import itertools
    from qiskit.quantum_info import Pauli
    labs, cs = [], []
    for t in itertools.product('IXYZ', repeat=n):
        l = ''.join(t)
        c = np.real(np.trace(Pauli(l).to_matrix() @ Mq)) / 2 ** n
        if abs(c) > tol:
            labs.append(l); cs.append(c)
    return SparsePauliOp(labs, np.array(cs))


def stable_keep(Heff_sp, H_sp, rho_q, tol=0.05):
    """Fixed rule for the truncation level: the smallest number of correction terms
    after which the predicted energy shift never deviates more than tol from the
    full correction's shift. Uses the same model state the correction is built from."""
    d = (Heff_sp - H_sp).simplify(atol=1e-14)
    ev = np.array([np.real(np.trace(SparsePauliOp(l).to_matrix() @ rho_q))
                   for l in d.paulis.to_labels()])
    contrib = d.coeffs.real * ev
    cum = np.cumsum(contrib[np.argsort(-np.abs(d.coeffs))])
    err = np.abs(cum - contrib.sum()) / abs(contrib.sum())
    bad = np.nonzero(err > tol)[0]
    return int(bad[-1] + 2) if len(bad) else 1


def truncate_energy(H_sp, Heff_sp, rho_q, tol=0.05):
    """Keep H exactly, and the fewest correction terms whose summed contribution to the
    predicted energy, c_i <P_i>, is within tol of the full correction's. Terms are ranked by
    |c_i <P_i>| in the model state. This matters for coherent errors, whose correction is
    spread over many small Pauli terms that the coefficient ranking orders badly."""
    d = (Heff_sp - H_sp).simplify(atol=1e-14)
    ev = np.array([np.real(np.trace(SparsePauliOp(l).to_matrix() @ rho_q))
                   for l in d.paulis.to_labels()])
    contrib = d.coeffs.real * ev
    order = np.argsort(-np.abs(contrib))
    cum = np.cumsum(contrib[order]); tot = contrib.sum()
    err = np.abs(cum - tot) / max(abs(tot), 1e-12)
    k = int(np.argmax(err <= tol)) + 1 if np.any(err <= tol) else len(order)
    return (H_sp + d[order[:k]]).simplify(atol=1e-14), k


def truncate(H_sp, Heff_sp, keep):
    """Keep H exactly and only the `keep` largest terms of the correction Heff - H."""
    if keep is None:
        return Heff_sp
    d = (Heff_sp - H_sp).simplify(atol=1e-14)
    order = np.argsort(-np.abs(d.coeffs))[:keep]
    return (H_sp + d[order]).simplify(atol=1e-14)


def make_groups(ops_list, n=N):
    """Greedy qubit-wise-commuting grouping, largest coefficients first, so the
    Hamiltonian's own terms land in their natural bases (all-Z, all-X)."""
    w = {}
    for sp in ops_list:
        for l, c in zip(sp.paulis.to_labels(), sp.coeffs):
            if set(l) != {'I'}:
                w[l] = max(w.get(l, 0.0), abs(c))
    groups = []
    for l in sorted(w, key=lambda k: (-w[k], k)):
        for i, b in enumerate(groups):
            if all(c == 'I' or bb == 'I' or c == bb for c, bb in zip(l, b)):
                groups[i] = ''.join(bb if c == 'I' else c for c, bb in zip(l, b))
                break
        else:
            groups.append(l)
    return groups


def covers(basis, label):
    return all(c == 'I' or c == b for c, b in zip(label, basis))


def assign(sp, groups):
    """Map each non-identity term of sp to the first group basis that covers it."""
    out = {}; ident = 0.0
    for l, c in zip(sp.paulis.to_labels(), sp.coeffs):
        if set(l) == {'I'}:
            ident += float(np.real(c)); continue
        g = next(i for i, b in enumerate(groups) if covers(b, l))
        out.setdefault(g, []).append((l, float(np.real(c))))
    return out, ident


def parse_counts(counts, n=N):
    out = {}
    for k, v in counts.items():
        k = str(k).replace(' ', '')
        if k.startswith('0x'):
            k = format(int(k, 16), f'0{n}b')
        out[k[-n:]] = out.get(k[-n:], 0) + v
    return out


def estimate(sp, groups, counts_by_group, p_ro=0.0, n=N):
    """Energy estimate and standard error from grouped counts.
    p_ro: symmetric readout flip probability; each term is divided by (1-2p)^weight."""
    assigned, ident = assign(sp, groups)
    E = ident; var = 0.0
    for g, terms in assigned.items():
        cnt = counts_by_group[g]; shots = sum(cnt.values())
        vals = []; wts = []
        for bits, c in cnt.items():
            s = 0.0
            for l, coef in terms:
                par = 1
                w = 0
                for q in range(n):
                    if l[n - 1 - q] != 'I':
                        w += 1
                        if bits[n - 1 - q] == '1':
                            par = -par
                s += coef * par / (1 - 2 * p_ro) ** w
            vals.append(s); wts.append(c)
        vals = np.array(vals); wts = np.array(wts, float)
        m = np.sum(vals * wts) / shots
        E += m
        var += (np.sum(wts * vals ** 2) / shots - m ** 2) / shots
    return E, np.sqrt(var)


def grouped_variance(sp, groups, rho_q, n=N):
    """Per-group single-shot variances for measuring sp with these bases on state rho_q."""
    assigned, _ = assign(sp, groups); V = []
    for g, terms in assigned.items():
        S = sum(c * SparsePauliOp(l).to_matrix() for l, c in terms)
        m = np.real(np.trace(S @ rho_q)); V.append(np.real(np.trace(S @ S @ rho_q)) - m * m)
    return np.array(V)


# build everything
def build(L=LAYERS, keep='auto', verbose=True, keep_zz='auto', only_zz=False):
    S = model(L=L)
    Hb = tfim()
    # choose the circuit by a fixed rule: largest raw bias under the derived model
    rows = []
    for s in range(10):
        th = np.random.default_rng(SEED_BASE + s).uniform(0, 2 * np.pi, S['npar'])
        th = fix_zz(th, L=L)
        if ZZCH is not None:            # learned hardware model, in the native little-endian frame
            n_, f_ = to_native(lower_ops(prep_basis_circuit(th, L)))
            F_ = frame_unitary(f_); U_ = F_ @ native_unitary(n_)
            r0q = U_[:, :1] @ U_[:, :1].conj().T
            rzq = F_ @ zz_state(n_, ZZCH) @ F_.conj().T
            Hq_ = to_q(Hb)
            rows.append((s, abs(np.real(np.trace(Hq_ @ (rzq - r0q)))), th))
        else:
            rho = evolve(S, th); r0 = evolve(S, th, noisy=False)
            rows.append((s, abs(np.real(np.trace(Hb @ (rho - r0)))), th))
    s_pick, _, th = max(rows, key=lambda r: r[1])
    if verbose:
        print("Circuit selection (rule fixed in advance: largest raw bias, seeds 0-9"
              + (", under the learned hardware model)" if ZZCH is not None else ")"))
        print("  " + "  ".join(f"s{s}:{b:.3f}" for s, b, _ in rows) + f"   -> seed {s_pick}\n")

    rho_b = evolve(S, th); r0_b = evolve(S, th, noisy=False); rho3_b = evolve(S, th, k=3)
    He_b = heff_derived(S, th, Hb)
    rho, r0, rho3 = to_q(rho_b), to_q(r0_b), to_q(rho3_b)
    Hq, Heq = to_q(Hb), to_q(He_b)

    prep = prep_basis_circuit(th, L)
    pops = lower_ops(prep)
    nat, frame = to_native(pops)
    Hdq = heff_native_depol(nat, frame, Hq)

    H_sp = pauli_op(Hq)
    He_full, Hd_full = pauli_op(Heq), pauli_op(Hdq)
    if keep == 'auto':
        keep = stable_keep(He_full, H_sp, rho)
    He_sp = truncate(H_sp, He_full, keep)
    Hd_sp = truncate(H_sp, Hd_full, keep)
    Hz_sp = Hz_full = Hzq = rho_zz = None
    if ZZCH is not None:
        Hzq = heff_zz(nat, frame, Hq, ZZCH)
        Hz_full = pauli_op(Hzq)
        Fr = frame_unitary(frame)
        rho_zz = Fr @ zz_state(nat, ZZCH) @ Fr.conj().T
        if keep_zz == 'auto':
            Hz_sp, kz = truncate_energy(H_sp, Hz_full, rho_zz)
        else:
            Hz_sp = truncate(H_sp, Hz_full, keep_zz)
    if only_zz and Hz_sp is not None:
        groups = make_groups([H_sp, Hz_sp])          # hardware plan: H and the learned correction only
    else:
        groups = make_groups([H_sp, He_sp, Hd_sp] + ([Hz_sp] if Hz_sp is not None else []))
    h_groups = sorted(assign(H_sp, groups)[0].keys())
    return dict(L=L, keep=keep, S=S, th=th, seed=s_pick, Hb=Hb, rho=rho, r0=r0, rho3=rho3, Hq=Hq, Heq=Heq,
                Hdq=Hdq, H_sp=H_sp, He_sp=He_sp, Hd_sp=Hd_sp, prep=prep, pops=pops,
                nat=nat, frame=frame, groups=groups, h_groups=h_groups,
                rho_b=rho_b, He_b=He_b, He_full=He_full, Hd_full=Hd_full,
                Hz_sp=Hz_sp, Hz_full=Hz_full, Hzq=Hzq, rho_zz=rho_zz)


def measurement_circuits(B, zne=True, readout=True):
    """(tag, fold, group index, native gate list) for every circuit to run.
    fold 0 = readout calibration circuit (group -1)."""
    out = list(readout_circuits()) if readout else []
    for gi, basis in enumerate(B['groups']):
        nat, _ = to_native(B['pops'] + basis_ops(basis))
        out.append((f"g{gi}_{basis}", 1, gi, nat))
    for gi in (B['h_groups'] if zne else []):    # folded circuits, H's bases only
        basis = B['groups'][gi]
        nat, _ = to_native(B['pops'] + basis_ops(basis), fold=3)
        out.append((f"f3_g{gi}_{basis}", 3, gi, nat))
    return out


def basis_rot(basis, n=N):
    U = np.eye(2 ** n, dtype=complex)
    Sdg = np.diag([1, -1j])
    for q in range(n):
        b = basis[n - 1 - q]
        if b == 'X':
            U = embed_le(HAD, q, n) @ U
        elif b == 'Y':
            U = embed_le(HAD @ Sdg, q, n) @ U
    return U


def tr(A, B):
    return float(np.real(np.trace(A @ B)))


# modes
def mode_plan(args):
    B = build(L=args.layers, keep=args.keep, keep_zz=args.keep_zz, only_zz=args.only_zz)
    n = N; ok = True

    def check(name, val, tol):
        nonlocal ok
        good = val < tol; ok &= good
        print(f"  [{'PASS' if good else 'FAIL'}] {name:<58} {val:.2e}")

    print("Self-checks")
    sv = Statevector(abstract_circuit(B['th'], L=B['L'])).data
    check("ideal state: physics model vs Qiskit circuit (1 - F)",
          1 - abs(sv.conj() @ B['r0'] @ sv), 1e-10)
    U_abs = Operator(abstract_circuit(B['th'], L=B['L'])).data
    U_nat = frame_unitary(B['frame']) @ native_unitary(B['nat'])
    check("native circuit + final frame vs abstract unitary (1 - |tr|/d)",
          1 - abs(np.trace(U_abs.conj().T @ U_nat)) / 2 ** n, 1e-10)
    U_qk = Operator(native_qiskit(B['nat'], measure=False)).data
    check("qiskit-ionq native gate matrices vs own (1 - |tr|/d)",
          1 - abs(np.trace(U_qk.conj().T @ native_unitary(B['nat']))) / 2 ** n, 1e-10)
    worst = 0.0
    for tag, fold, gi, nat in measurement_circuits(B, readout=False)[:len(B['groups'])]:
        p_nat = np.abs(native_unitary(nat) @ np.eye(2 ** n)[:, 0]) ** 2
        p_abs = np.real(np.diag(basis_rot(B['groups'][gi]) @ B['r0'] @
                                basis_rot(B['groups'][gi]).conj().T))
        worst = max(worst, np.abs(p_nat - p_abs).max())
    check("every measurement circuit: native vs exact distribution", worst, 1e-10)
    check("<H_eff> after endian conversion vs physics model",
          abs(tr(B['Heq'], B['rho']) - float(np.real(np.trace(B['He_b'] @ B['rho_b'])))), 1e-10)
    check("exact Pauli expansion of H_eff reproduces the matrix",
          np.abs(B['He_full'].to_matrix() - B['Heq']).max(), 1e-10)
    zz = [p for nm, _, p in B['nat'] if nm == 'zz']
    print(f"  [INFO] ZZ angles in [{min(zz):+.4f}, {max(zz):+.4f}] turns"
          f"{'  (negative angles present: confirm Forte accepts them)' if min(zz) < 0 else ''}")
    print(f"  overall: {'all checks passed' if ok else 'SOMETHING FAILED, do not submit'}\n")

    cnt = {}
    for nm, _, _ in B['nat']:
        cnt[nm] = cnt.get(nm, 0) + 1
    print(f"Native state preparation: {cnt.get('zz', 0)} ZZ, {cnt.get('gpi2', 0)} GPI2, "
          f"{cnt.get('gpi', 0)} GPI  (rz absorbed into phase frames)")
    print(f"Pauli terms:  H {len(B['H_sp'])}   H_eff full {len(B['He_full'])}, kept "
          f"{len(B['He_sp'])} (truncation: {B['keep']} correction terms, stable-5% rule)")
    mc = measurement_circuits(B)
    print(f"Measurement bases: {len(B['groups'])} unfolded + {len(B['h_groups'])} folded "
          f"+ 2 readout calibration = {len(mc)} circuits")
    if B['Hz_sp'] is not None:
        print(f"ZZ-frame H_eff: {len(B['Hz_full'])} Pauli terms, {len(B['Hz_sp'])} kept")
    print(f"At 500 shots per circuit, debiasing off: ~${sum(circuit_cost(c[3], 500) for c in mc):,.0f} "
          f"(minimum ${MIN_CIRCUIT} per circuit)\n")

    # predictions under both models
    E0 = tr(B['Hq'], B['r0'])
    rows = []
    models = [("derived channel", B['rho'], B['rho3']), ("documented forte-1 depolarising", None, None)]
    if B['rho_zz'] is not None:
        n3, f3 = to_native(B['pops'], fold=3); F3 = frame_unitary(f3)
        models.append(("learned ZZ-frame channel", B['rho_zz'], F3 @ zz_state(n3, ZZCH) @ F3.conj().T))
    for name, rho, rho3 in models:
        if rho is None:
            Fr = frame_unitary(B['frame'])
            rho = Fr @ native_depol_state(B['nat']) @ Fr.conj().T
            n3, f3 = to_native(B['pops'], fold=3)
            F3 = frame_unitary(f3)
            rho3 = F3 @ native_depol_state(n3) @ F3.conj().T
        raw = tr(B['Hq'], rho)
        hz = tr(B['Hz_sp'].to_matrix(), rho) - E0 if B['Hz_sp'] is not None else float('nan')
        rows.append((name, 1 - np.linalg.eigvalsh(rho).max(), raw - E0,
                     (3 * raw - tr(B['Hq'], rho3)) / 2 - E0,
                     tr(B['He_sp'].to_matrix(), rho) - E0, tr(B['Hd_sp'].to_matrix(), rho) - E0, hz))
    print(f"Predicted bias against exact energy E0 = {E0:+.5f}")
    print(f"  {'noise actually present':<33} {'1-lam':>6} {'raw':>9} {'ZNE x3':>9} "
          f"{'H_eff derived':>14} {'H_eff depol':>12} {'H_eff ZZ-frame':>15}")
    for r in rows:
        print(f"  {r[0]:<33} {r[1]:6.3f} {r[2]:+9.4f} {r[3]:+9.4f} {r[4]:+14.4f} {r[5]:+12.4f} {r[6]:+15.4f}")
    print("  At this depth second-order effects dominate both corrections, so comparing the two\n"
          "  corrected columns does NOT identify the noise structure. Use this run for plumbing,\n"
          "  job IDs and the size of the raw bias; characterise the channel separately.\n")

    # shot budget with grouped measurement
    if B['rho_zz'] is not None:
        rho = B['rho_zz']; raw_bias = abs(rows[-1][2])
        print("(shot budget below uses the learned ZZ-frame state and the ZZ-frame H_eff)")
    else:
        rho = B['rho']; raw_bias = abs(rows[0][2])
    V = group_variances(B, rho)
    VH = {g: v for g, v in grouped_var_by_group(B['H_sp'], B['groups'], rho).items()}
    vs = float(np.real(np.trace(B['Hq'] @ B['Hq'] @ rho)) - tr(B['Hq'], rho) ** 2)
    veff = sum(np.sqrt(v) for v in V.values()) ** 2
    print("Hardware shot budget (shots allocated to bases in proportion")
    print("to the square root of each basis's variance for the corrected observable)")
    print(f"  measurement bases {len(B['groups'])}; corrected-observable effective variance "
          f"{veff:.1f} vs single-setting variance of H {vs:.1f}")
    n1 = sum(1 for nm, _, _ in B['nat'] if nm != 'zz') + 5; n2 = sum(1 for nm, _, _ in B['nat'] if nm == 'zz')
    for lab, frac in [("SNR 5 on the raw bias (report's criterion)", 1 / 5),
                      ("SE at 10% of the raw bias (pins down a >=5x reduction)", 1 / 10)]:
        Ntot = veff / (frac * raw_bias) ** 2
        alloc = allocation(B, Ntot, rho)
        nH = len(B['h_groups']); alloc_f = {g: alloc[g] for g in B['h_groups']}   # folded copies of H's bases
        se_c = np.sqrt(sum(V[g] / alloc[g] for g in V))
        se_r = np.sqrt(sum(VH[g] / alloc[g] for g in VH))
        mcs = {(c[1], c[2]): c[3] for c in measurement_circuits(B)}
        cost = (sum(circuit_cost(mcs[(1, g)], sh) for g, sh in alloc.items())
                + sum(circuit_cost(mcs[(3, g)], sh) for g, sh in alloc_f.items())
                + 2 * MIN_CIRCUIT)
        print(f"  {lab}")
        print(f"     total shots {sum(alloc.values()):7d}   SE corrected {se_c:.4f}   SE raw {se_r:.4f}"
              f"   cost ~${cost:,.0f} (minimum ${MIN_CIRCUIT} per circuit; check with IonQ's resource estimator)")


def grouped_var_by_group(sp, groups, rho_q):
    a, _ = assign(sp, groups); out = {}
    for g, terms in a.items():
        S = sum(c * SparsePauliOp(l).to_matrix() for l, c in terms)
        m = np.real(np.trace(S @ rho_q)); out[g] = max(np.real(np.trace(S @ S @ rho_q)) - m * m, 1e-12)
    return out


def group_variances(B, rho_q):
    """Variance per basis for the corrected observable; bases it does not use get a floor."""
    V = grouped_var_by_group(B['Hz_sp'] if B['Hz_sp'] is not None else B['He_sp'], B['groups'], rho_q)
    return {g: V.get(g, 1e-6) for g in range(len(B['groups']))}


def allocation(B, total, rho_q, floor=100):
    V = group_variances(B, rho_q)
    w = {g: np.sqrt(v) for g, v in V.items()}; W = sum(w.values())
    return {g: max(floor, int(np.ceil(total * w[g] / W))) for g in V}


def mode_dryrun(args):
    B = build(L=args.layers, keep=args.keep, verbose=False, keep_zz=args.keep_zz, only_zz=args.only_zz)
    rng = np.random.default_rng(args.seed)
    counts1, counts3 = {}, {}
    alloc = allocation(B, args.total, B['rho_zz'] if B['rho_zz'] is not None else B['rho']) if args.total else None
    counts0 = {}
    pr = args.readout
    for tag, fold, gi, nat in measurement_circuits(B, zne=not args.no_zne):
        shots = alloc[gi] if (alloc and gi >= 0) else args.shots
        if fold == 0:
            p = np.zeros(2 ** N); p[0 if tag == 'ro_0' else 2 ** N - 1] = 1
        else:
            if B['rho_zz'] is not None:
                if 'rho3_zz' not in B:
                    n3, f3 = to_native(B['pops'], fold=3); F3 = frame_unitary(f3)
                    B['rho3_zz'] = F3 @ zz_state(n3, ZZCH) @ F3.conj().T
                rho = B['rho_zz'] if fold == 1 else B['rho3_zz']
            else:
                rho = B['rho'] if fold == 1 else B['rho3']
            R = basis_rot(B['groups'][gi])
            p = np.clip(np.real(np.diag(R @ rho @ R.conj().T)), 0, None); p /= p.sum()
        if pr > 0:                                       # symmetric readout flips
            p = p.reshape([2] * N); M = np.array([[1 - pr, pr], [pr, 1 - pr]])
            for ax in range(N):
                p = np.moveaxis(np.tensordot(M, p, axes=([1], [ax])), 0, ax)
            p = p.reshape(-1)
        k = rng.multinomial(shots, p)
        c = {format(i, f'0{N}b'): int(v) for i, v in enumerate(k) if v}
        {0: counts0, 1: counts1, 3: counts3}[fold][tag if fold == 0 else gi] = c
    src = "learned ZZ-frame model" if B['rho_zz'] is not None else "derived-channel model"
    report(B, counts1, counts3, counts0, label=f"dry run, sampled from the {src}, readout {pr}")
    if B['rho_zz'] is not None:
        print(f"\n  Exact values under that model, which the readout-mitigated estimates should match "
              f"within ~2 SE:\n    <H> noisy {tr(B['Hq'], B['rho_zz']):+.5f}   "
              f"<H> fold-3 {tr(B['Hq'], B['rho3_zz']):+.5f}   "
              f"<H_eff ZZ-frame> {tr(B['Hz_sp'].to_matrix(), B['rho_zz']):+.5f}")
    else:
        print("\n  Exact values the estimates should match within ~2 SE:")
        print(f"    <H> noisy {tr(B['Hq'], B['rho']):+.5f}   <H_eff derived> "
              f"{tr(B['He_sp'].to_matrix(), B['rho']):+.5f}   <H_eff depol> "
              f"{tr(B['Hd_sp'].to_matrix(), B['rho']):+.5f}   <H> fold-3 {tr(B['Hq'], B['rho3']):+.5f}")


def report(B, counts1, counts3, counts0, label):
    E0 = tr(B['Hq'], B['r0'])
    print(f"Results ({label})")
    print(f"  exact energy E0                 {E0:+.5f}")
    E1, s1 = estimate(B['H_sp'], B['groups'], counts1)
    print(f"  raw <H>                         {E1:+.5f} +/- {s1:.5f}   bias {E1 - E0:+.5f}")
    if counts0 and 'ro_0' in counts0 and 'ro_1' in counts0:
        cal = readout_cal(counts0['ro_0'], counts0['ro_1'])
        print("  readout calibration p(1|0), p(0|1) per ion: " +
              " ".join(f"q{q}:{e0:.3f}/{e1:.3f}" for q, (e0, e1) in enumerate(cal)))
        counts1 = {g: ro_invert(c, cal) for g, c in counts1.items()}
        counts3 = {g: ro_invert(c, cal) for g, c in counts3.items()}
        Er, sr = estimate(B['H_sp'], B['groups'], counts1)
        print(f"  raw + readout mitigation        {Er:+.5f} +/- {sr:.5f}   bias {Er - E0:+.5f}")
    else:
        Er, sr = E1, s1
        print("  (no readout calibration circuits in this run; everything below is unmitigated for readout)")
    if counts3:
        E3, s3 = estimate(B['H_sp'], B['groups'], counts3)
        Ez = (3 * Er - E3) / 2
        sz = np.hypot(1.5 * sr, 0.5 * s3)
        print(f"  ZNE (fold 1, 3) + RO            {Ez:+.5f} +/- {sz:.5f}   bias {Ez - E0:+.5f}")
    def covered(sp):
        return all(set(l) == {'I'} or any(covers(b, l) for b in B['groups']) for l in sp.paulis.to_labels())
    if covered(B['He_sp']) and covered(B['Hd_sp']):
        Ee, se = estimate(B['He_sp'], B['groups'], counts1)
        Ed, sd = estimate(B['Hd_sp'], B['groups'], counts1)
        print(f"  H_eff (derived MS channel) + RO {Ee:+.5f} +/- {se:.5f}   bias {Ee - E0:+.5f}")
        print(f"  H_eff (documented depol) + RO   {Ed:+.5f} +/- {sd:.5f}   bias {Ed - E0:+.5f}")
    else:
        print("  (MS-channel and depolarising H_eff not measurable in this --only-zz plan)")
    if B['Hz_sp'] is not None:
        Ezz, szz = estimate(B['Hz_sp'], B['groups'], counts1)
        print(f"  H_eff (learned ZZ-frame) + RO   {Ezz:+.5f} +/- {szz:.5f}   bias {Ezz - E0:+.5f}")
    else:
        print("  H_eff (learned ZZ-frame): not computed (pass --channel zz_channel.json)")


def mode_submit(args):
    from qiskit_ionq import IonQProvider, ErrorMitigation
    if not os.environ.get("IONQ_API_KEY"):
        sys.exit("Set IONQ_API_KEY first.")
    B = build(L=args.layers, keep=args.keep, verbose=False, keep_zz=args.keep_zz, only_zz=args.only_zz)
    provider = IonQProvider()
    backend = provider.get_backend(args.backend, gateset="native")
    mc = measurement_circuits(B, zne=not args.no_zne)
    alloc = allocation(B, args.total, B['rho_zz'] if B['rho_zz'] is not None else B['rho']) if args.total else None
    if args.backend == "simulator":
        backend.set_options(noise_model=args.noise)
    else:
        sh = (lambda gi: alloc[gi] if (alloc and gi >= 0) else args.shots)
        est = sum(circuit_cost(c[3], sh(c[2])) for c in mc)
        print(f"Note: {args.backend} is real hardware. {len(mc)} circuits, estimated ${est:,.0f} "
              f"(minimum ${MIN_CIRCUIT} per circuit).")
        if input("type yes to continue: ").strip() != "yes":
            sys.exit("aborted")
        print("debiasing: OFF (ErrorMitigation.NO_DEBIASING)")
    jobs = dict(layers=args.layers, keep=int(B['keep']), seed=int(B['seed']),
                keep_zz=args.keep_zz,
                only_zz=args.only_zz, zz_angle=ZZ_ANGLE, positive_zz=POSITIVE_ZZ,
                r1=R1Q, r2=R2Q, channel=ZZCH, backend=args.backend,
                noise=args.noise, shots=args.shots, total=args.total,
                groups=B['groups'], h_groups=[int(g) for g in B['h_groups']], jobs=[])
    for tag, fold, gi, nat in mc:
        qc = native_qiskit(nat); qc.name = tag
        shots = alloc[gi] if (alloc and gi >= 0) else (min(args.shots, 1000) if fold == 0 else args.shots)
        kw = {} if args.backend == "simulator" else dict(
            error_mitigation=ErrorMitigation.NO_DEBIASING)
        job = backend.run(qc, shots=shots, **kw)
        jobs['jobs'].append(dict(tag=tag, fold=fold, group=int(gi), shots=int(shots),
                                 job_id=job.job_id()))
        print(f"  submitted {tag:<24} {job.job_id()}")
        with open(args.out, "w") as f:
            json.dump(jobs, f, indent=1)
    print(f"\n{len(jobs['jobs'])} job IDs written to {args.out}")


def mode_collect(args):
    from qiskit_ionq import IonQProvider
    J = json.load(open(args.out))
    if 'r1' in J:
        import rehearsal as _self
        _self.R1Q, _self.R2Q = J['r1'], J['r2']
        globals()['R1Q'], globals()['R2Q'] = J['r1'], J['r2']
        if abs(J['r1'] - 0.0002666666666666667) > 1e-9:
            print(f"using the channel rates recorded at submission: "
                  f"r1 = {J['r1']:.6f}, r2 = {J['r2']:.6f}")
    globals()['ZZ_ANGLE'] = J.get('zz_angle')
    globals()['POSITIVE_ZZ'] = J.get('positive_zz', True)
    if J.get('channel'):
        globals()['ZZCH'] = J['channel']
        print("using the ZZ-frame channel recorded at submission")
    B = rebuild_for(J)
    backend = IonQProvider().get_backend(J.get('backend', 'simulator'), gateset="native")
    counts0, counts1, counts3 = {}, {}, {}

    def merge(dst, key, c):
        acc = dst.setdefault(key, {})
        for b_, n_ in c.items():
            acc[b_] = acc.get(b_, 0) + n_

    live = [j for j in J['jobs'] if not j.get('replaced')]
    for j in live:
        c = parse_counts(backend.retrieve_job(j['job_id']).get_counts())
        if j['fold'] == 0:
            merge(counts0, j['tag'], c)
        else:
            merge(counts1 if j['fold'] == 1 else counts3, j['group'], c)
    report(B, counts1, counts3, counts0,
           label=f"{J.get('backend', 'simulator')}"
                 f"{', noise_model=' + str(J['noise']) if J.get('backend', 'simulator') == 'simulator' else ''}, "
                 f"{sum(j['shots'] for j in live)} shots over {len(live)} jobs")


def rebuild_for(J):
    """Rebuild the measurement plan recorded in a jobs file. Older files stored the number
    of kept correction terms; the energy-ranked truncation is tried if that does not match."""
    tries = [J.get('keep_zz', 'auto')]
    if tries[0] != 'auto':
        tries.append('auto')
    for kz in tries:
        B = build(L=J['layers'], keep=J['keep'], verbose=False, keep_zz=kz,
                  only_zz=J.get('only_zz', False))
        if J['groups'] == B['groups']:
            return B
    sys.exit("Measurement plan changed since submission; refusing to mix results.")


def mode_resubmit(args):
    """Resubmit jobs that failed (for example TooManyShots), split into jobs of at most
    --max-shots shots each. The failed entries are kept and marked as replaced."""
    from qiskit_ionq import IonQProvider, ErrorMitigation
    J = json.load(open(args.out))
    globals()['ZZ_ANGLE'] = J.get('zz_angle')
    globals()['POSITIVE_ZZ'] = J.get('positive_zz', True)
    if J.get('channel'):
        globals()['ZZCH'] = J['channel']
    B = rebuild_for(J)
    mc = {c[0]: c for c in measurement_circuits(B, zne=True)}
    backend = IonQProvider().get_backend(J.get('backend', 'simulator'), gateset="native")
    failed = []
    for j in J['jobs']:
        if j.get('replaced'):
            continue
        try:
            st = backend.retrieve_job(j['job_id']).status().name
        except Exception as e:
            st = 'ERROR'
        if st in ('ERROR', 'CANCELLED'):
            failed.append(j)
    if not failed:
        print("No failed jobs."); return
    plan = []
    for j in failed:
        total = min(j['shots'], 1000) if j['fold'] == 0 else j['shots']   # readout cal needs few
        n = int(np.ceil(total / args.max_shots))
        sizes = [total // n + (1 if i < total % n else 0) for i in range(n)]
        plan.append((j, sizes))
        print(f"  {j['tag']}: {j['shots']} shots -> {n} jobs of {sizes}")
    est = sum(circuit_cost(mc[j['tag']][3], sz) for j, sizes in plan for sz in sizes)
    print(f"estimated cost ${est:,.0f} (minimum ${MIN_CIRCUIT} per job)")
    if J.get('backend', 'simulator') != 'simulator':
        if input("type yes to continue: ").strip() != "yes":
            sys.exit("aborted")
    kw = {} if J.get('backend') == 'simulator' else dict(error_mitigation=ErrorMitigation.NO_DEBIASING)
    for j, sizes in plan:
        qc = native_qiskit(mc[j['tag']][3]); qc.name = j['tag']
        j['replaced'] = True
        for sz in sizes:
            job = backend.run(qc, shots=int(sz), **kw)
            J['jobs'].append(dict(tag=j['tag'], fold=j['fold'], group=j['group'], shots=int(sz),
                                  job_id=job.job_id()))
            print(f"  submitted {j['tag']:<24} {sz:>5} shots  {job.job_id()}")
            json.dump(J, open(args.out, "w"), indent=1)
    print(f"updated {args.out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["plan", "dryrun", "submit", "collect", "resubmit"])
    ap.add_argument("--max-shots", type=int, default=1000,
                    help="largest number of shots per job when resubmitting failed jobs")
    ap.add_argument("--shots", type=int, default=4000, help="shots per measurement basis")
    ap.add_argument("--noise", default="forte-1", help="simulator noise model")
    ap.add_argument("--backend", default="simulator",
                    help="'simulator' (free) or 'qpu.forte-1' (uses credits)")
    ap.add_argument("--readout", type=float, default=0.005,
                    help="readout flip probability simulated in dryrun mode (collect uses the calibration circuits)")
    ap.add_argument("--keep-zz", default="auto",
                    help="correction terms kept for the ZZ-frame H_eff ('auto' = stable-5%% rule)")
    ap.add_argument("--zz-angle", type=float, default=None,
                    help="use this ZZ angle (turns) for every entangling gate, e.g. 0.1")
    ap.add_argument("--allow-negative-zz", action="store_true",
                    help="send ZZ(-t) directly instead of as GPI(0) ZZ(t) GPI(0)")
    ap.add_argument("--only-zz", action="store_true",
                    help="measurement bases for H and the ZZ-frame H_eff only (cheapest hardware plan)")
    ap.add_argument("--channel", default=None,
                    help="zz_channel.json from zzchar.py collect; adds the learned ZZ-frame H_eff")
    ap.add_argument("--seed", type=int, default=7, help="RNG seed for dry run sampling")
    ap.add_argument("--out", default="jobs.json")
    ap.add_argument("--layers", type=int, default=LAYERS,
                    help="circuit layers (4 two-qubit gates each); default 5 = 20 gates")
    ap.add_argument("--keep", default="auto",
                    help="correction terms kept; 'auto' applies the stable-5%% rule")
    ap.add_argument("--total", type=int, default=None,
                    help="total shot budget allocated by variance (instead of --shots per basis)")
    ap.add_argument("--no-zne", action="store_true", help="skip the folded ZNE circuits")
    ap.add_argument("--r1", type=float, default=None,
                    help="override the per-1q-gate depolarising rate (from channel.py fit)")
    ap.add_argument("--r2", type=float, default=None,
                    help="override the per-2q-gate depolarising rate (from channel.py fit)")
    a = ap.parse_args()
    if a.r1 is not None or a.r2 is not None:
        import rehearsal as _self
        if a.r1 is not None:
            _self.R1Q = a.r1
        if a.r2 is not None:
            _self.R2Q = a.r2
        globals()["R1Q"], globals()["R2Q"] = _self.R1Q, _self.R2Q
        print(f"using fitted channel rates: r1 = {globals()['R1Q']:.6f}, "
              f"r2 = {globals()['R2Q']:.6f}")
    if a.keep != 'auto':
        a.keep = None if a.keep == 'none' else int(a.keep)
    if a.allow_negative_zz:
        POSITIVE_ZZ = False
    if a.zz_angle is not None:
        ZZ_ANGLE = a.zz_angle
    if a.keep_zz != 'auto':
        a.keep_zz = None if a.keep_zz == 'none' else int(a.keep_zz)
    if a.channel is None and os.path.exists("zz_channel.json") and a.mode not in ("collect", "resubmit"):
        a.channel = "zz_channel.json"
    if a.channel and a.mode not in ("collect", "resubmit"):
        ZZCH = load_channel(a.channel)
    {"plan": mode_plan, "dryrun": mode_dryrun, "submit": mode_submit,
     "collect": mode_collect, "resubmit": mode_resubmit}[a.mode](a)
