#!/usr/bin/env python3
"""
zzchar.py - learn the full first-order error model of IonQ's ZZ(theta) gate.

Every error generator of a ZZ gate commutes with the gate, so three cheap circuit
families with k repeated gates separate all of them without twirling:

  family  prep     measure   ideal   decays with
  ZZ      |00>     ZZ        1       depolarising p_d only
  XX      |++>     XX        1       p_d and single-ion Z dephasing p_z
  XI/YI   |+0>     X, Y on   cos/sin(2 pi k theta)
                   ion 0             p_d, p_z and ZZ dephasing p_zz (amplitude);
                                     coherent angle shift (phase slope)

Fits:  <ZZ>_k = A_z D^k,   <XX>_k = A_x (D o_z^2)^k,
       <X>_k + i<Y>_k = A_1 (D o_z o_zz)^k exp(+2 pi i k (theta + shift))
with D = 1 - 16 p_d / 15,  o_z = 1 - 2 p_z,  o_zz = 1 - 2 p_zz.  Closed-form inversion.
The old angle-independence test on the XX family is kept.

Usage
  python3 zzchar.py plan
  python3 zzchar.py submit [--backend simulator|qpu.forte-1] [--shots N] [--thetas ..] [--ks ..]
  python3 zzchar.py collect          -> zzchar_results.json, zz_channel.json (read by rehearsal.py)
"""
import argparse
import json
import os
import sys

import numpy as np

THETAS = [0.1, 0.2]

# IonQ billing with debiasing off: each circuit costs the larger of a fixed minimum and a
# per-gate-shot charge. The minimum was confirmed by IonQ in November 2026; the per-gate
# rates are estimates, so check the total with IonQ's resource estimator before submitting.
MIN_CIRCUIT = 25.79
RATE_1Q, RATE_2Q = 0.000220, 0.000975


def circuit_cost(n1, n2, shots):
    return max(MIN_CIRCUIT, (RATE_1Q * n1 + RATE_2Q * n2) * shots)
KS = [0, 16, 64]
SHOTS = 500
FAMILIES = ["ZZ", "XX", "XI", "YI"]

I2 = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.diag([1.0, -1.0]).astype(complex)
P1 = {"I": I2, "X": X, "Y": Y, "Z": Z}


def gpi2(phi):
    return np.array([[1, -1j * np.exp(-2j * np.pi * phi)],
                     [-1j * np.exp(2j * np.pi * phi), 1]]) / np.sqrt(2)


def zz_diag(t):
    z = np.array([1, -1, -1, 1])          # Z(x)Z eigenvalues, little-endian
    return np.exp(-1j * np.pi * t * z)


# GPI2(0.25): |0> -> |+>.   GPI2(0.75): X -> Z.   GPI2(0): Y -> Z.   (checked numerically)
def circuit(fam, theta, k):
    g = []
    if fam in ("XX", "XI", "YI"):
        g.append(("gpi2", 0, 0.25))
    if fam == "XX":
        g.append(("gpi2", 1, 0.25))
    g += [("zz", (0, 1), theta)] * k
    if fam == "XX":
        g += [("gpi2", 0, 0.75), ("gpi2", 1, 0.75)]
    elif fam == "XI":
        g.append(("gpi2", 0, 0.75))
    elif fam == "YI":
        g.append(("gpi2", 0, 0.0))
    return f"{fam}_t{theta}_k{k}", g


def obs_sign(fam):
    """sign of each 2-bit outcome (little-endian index) for the measured observable"""
    if fam in ("ZZ", "XX"):
        return np.array([1, -1, -1, 1])
    return np.array([1, -1, 1, -1])         # ion 0 is the low bit


def exact(fam, gates):
    psi = np.zeros(4, dtype=complex); psi[0] = 1
    for nm, q, p in gates:
        if nm == "zz":
            psi = zz_diag(p) * psi
        else:
            M = np.kron(gpi2(p), I2) if q == 1 else np.kron(I2, gpi2(p))
            psi = M @ psi
    return float((np.abs(psi) ** 2 * obs_sign(fam)).sum())


def ideal(fam, theta, k):
    if fam in ("ZZ", "XX"):
        return 1.0
    return np.cos(2 * np.pi * k * theta) if fam == "XI" else np.sin(2 * np.pi * k * theta)


def to_qiskit(gates):
    from qiskit import QuantumCircuit
    from qiskit_ionq import GPI2Gate, ZZGate
    qc = QuantumCircuit(2)
    for nm, q, p in gates:
        if nm == "zz":
            qc.append(ZZGate(p), [0, 1])
        else:
            qc.append(GPI2Gate(p), [q])
    qc.measure_all()
    return qc


def expectation(counts, fam):
    tot = sum(counts.values()); s = 0
    sg = obs_sign(fam)
    for b, c in counts.items():
        b = str(b).replace(" ", "")
        if b.startswith("0x"):
            b = format(int(b, 16), "02b")
        s += c * sg[int(b[-2:], 2)]
    m = s / tot
    return m, np.sqrt(max(1 - m * m, 1e-6) / tot)


def all_circuits():
    for t in THETAS:
        for fam in FAMILIES:
            for k in KS:
                yield fam, t, k


def unique_circuits():
    """Circuits to run. With k = 0 the circuit does not depend on theta, so it is run once
    and its result is shared by every angle. Returns [(fam, theta, k, [thetas sharing it])]."""
    seen = {}
    for fam, t, k in all_circuits():
        key = (fam, None if k == 0 else t, k)
        seen.setdefault(key, (fam, t, k, []))[3].append(t)
    return list(seen.values())


def plan():
    print("Three circuit families, two ions each\n")
    print(f"  {'circuit':>16} {'1q':>3} {'2q':>4} {'ideal':>8}  check")
    worst = 0.0; n1t = n2t = n = 0
    for fam, t, k in all_circuits():
        nm, g = circuit(fam, t, k)
        e = exact(fam, g); d = abs(e - ideal(fam, t, k)); worst = max(worst, d)
        n1 = sum(1 for x in g if x[0] == "gpi2"); n2 = k
        n1t += n1; n2t += n2; n += 1
        print(f"  {nm:>16} {n1:>3} {n2:>4} {e:>8.4f}  {'ok' if d < 1e-12 else 'MISMATCH'}")
    print(f"\n  {n} circuit settings; ideal values reproduced to {worst:.1e} "
          f"({'PASS' if worst < 1e-12 else 'FAIL'})")
    U = unique_circuits()
    cost = 0.0
    for fam, t, k, _ in U:
        _, g = circuit(fam, t, k)
        cost += circuit_cost(sum(1 for x in g if x[0] == "gpi2"), k, SHOTS)
    print(f"  {len(U)} circuits to run (the k = 0 circuits are shared between angles)")
    print(f"  estimated cost at {SHOTS} shots, debiasing off: ${cost:,.0f} "
          f"(minimum ${MIN_CIRCUIT} per circuit)")
    print("  check this against IonQ's resource estimator before submitting to hardware")


def submit(args):
    from qiskit_ionq import IonQProvider, ErrorMitigation
    if not os.environ.get("IONQ_API_KEY"):
        sys.exit("Set IONQ_API_KEY first.")
    backend = IonQProvider().get_backend(args.backend, gateset="native")
    circs = unique_circuits()
    if args.backend == "simulator":
        backend.set_options(noise_model=args.noise)
    else:
        cost = sum(circuit_cost(sum(1 for x in circuit(f, t, k)[1] if x[0] == "gpi2"), k, args.shots)
                   for f, t, k, _ in circs)
        print(f"Note: {args.backend} is real hardware and will use credits.")
        print(f"{len(circs)} circuits, estimated ${cost:,.0f} at {args.shots} shots "
              f"(minimum ${MIN_CIRCUIT} per circuit)")
        if input("type yes to continue: ").strip() != "yes":
            sys.exit("aborted")
        print("debiasing: OFF (ErrorMitigation.NO_DEBIASING)")
    out = dict(backend=args.backend, noise=args.noise, shots=args.shots, jobs=[])
    for fam, t, k, shared in circs:
        nm, g = circuit(fam, t, k)
        if k == 0:
            nm = f"{fam}_k0"
        qc = to_qiskit(g); qc.name = nm
        kw = {} if args.backend == "simulator" else dict(
            error_mitigation=ErrorMitigation.NO_DEBIASING)
        job = backend.run(qc, shots=args.shots, **kw)
        for th in shared:
            out["jobs"].append(dict(name=nm, fam=fam, theta=th, k=k, job_id=job.job_id()))
        print(f"  {nm:<18} {job.job_id()}")
        json.dump(out, open(args.out, "w"), indent=1)
    print(f"\n{len(circs)} jobs submitted; their IDs are in {args.out}")


def collect(args):
    from qiskit_ionq import IonQProvider
    J = json.load(open(args.out))
    backend = IonQProvider().get_backend(J["backend"], gateset="native")
    rows = []
    cache = {}
    for j in J["jobs"]:
        if j["job_id"] not in cache:
            cache[j["job_id"]] = backend.retrieve_job(j["job_id"]).get_counts()
        m, se = expectation(cache[j["job_id"]], j["fam"])
        rows.append(dict(fam=j["fam"], theta=j["theta"], k=j["k"], val=m, se=se))
    json.dump(rows, open("zzchar_results.json", "w"), indent=1)
    report(rows, J)


# fitting
def fit_decay(ks, ys, ses):
    """y = A r^k, weighted log-linear least squares. Returns A, r, sigma_r."""
    ks = np.array(ks, float); ys = np.array(ys, float); ses = np.array(ses, float)
    m = ys > 0.05
    if m.sum() < 2:
        return np.nan, np.nan, np.nan
    k, y, w = ks[m], np.log(ys[m]), (ys[m] / ses[m]) ** 2
    M = np.vstack([np.ones_like(k), k]).T
    cov = np.linalg.inv(M.T @ (M * w[:, None]))
    c = cov @ (M.T @ (y * w))
    return np.exp(c[0]), np.exp(c[1]), np.exp(c[1]) * np.sqrt(cov[1, 1])


def learn(rows, theta):
    R = {f: {r["k"]: r for r in rows if r["fam"] == f and r["theta"] == theta} for f in FAMILIES}
    ks = sorted(R["ZZ"])
    Az, D, sD = fit_decay(ks, [R["ZZ"][k]["val"] for k in ks], [R["ZZ"][k]["se"] for k in ks])
    Ax, fx, sfx = fit_decay(ks, [R["XX"][k]["val"] for k in ks], [R["XX"][k]["se"] for k in ks])
    c = np.array([R["XI"][k]["val"] + 1j * R["YI"][k]["val"] for k in ks])
    sc = np.array([np.hypot(R["XI"][k]["se"], R["YI"][k]["se"]) for k in ks])
    A1, f1, sf1 = fit_decay(ks, np.abs(c), sc)
    ph = np.unwrap(np.angle(c * np.exp(-2j * np.pi * np.array(ks) * theta)))
    good = np.abs(c) > 0.05
    if good.sum() >= 2:
        sl = np.polyfit(np.array(ks)[good], ph[good], 1)[0]
        shift = sl / (2 * np.pi)
    else:
        shift = np.nan
    oz = np.sqrt(max(fx / D, 1e-9)); ozz = f1 / (D * oz)
    out = dict(theta=theta, ref=theta,
               p_d=(1 - D) * 15 / 16, p_z=(1 - oz) / 2, p_zz=(1 - ozz) / 2,
               shift=shift, delta=shift / theta,
               A_zz=Az, A_xx=Ax, A_x1=A1, D=D, f_xx=fx, f_x1=f1,
               sigma=dict(D=sD, f_xx=sfx, f_x1=sf1))
    out["p_read"] = (1 - np.sqrt(max(Az, 1e-9))) / 2       # ZZ parity: (1-2p)^2
    return out


def report(rows, J):
    print(f"Measured on {J['backend']}"
          f"{', noise_model=' + J['noise'] if J['backend'] == 'simulator' else ''}, "
          f"{J['shots']} shots per circuit.\n")
    ths = sorted({r["theta"] for r in rows}, reverse=True)
    ks = sorted({r["k"] for r in rows})
    for fam in FAMILIES:
        print(f"  {fam:<3} theta \\ k " + "".join(f"{k:>9}" for k in ks))
        for t in ths:
            line = f"      {t:>7} "
            for k in ks:
                v = [r for r in rows if r["fam"] == fam and r["theta"] == t and r["k"] == k]
                line += f"{v[0]['val']:>9.4f}" if v else f"{'':>9}"
            print(line)
    print()
    chan = {}
    print(f"  {'theta':>6} {'p_d':>8} {'p_z':>8} {'p_zz':>8} {'shift(turns)':>13} "
          f"{'delta=shift/theta':>18} {'p_read':>7} {'total 2q err':>12}")
    for t in ths:
        L = learn(rows, t); chan[str(t)] = L
        tot = L["p_d"] + 2 * L["p_z"] + L["p_zz"]
        print(f"  {t:>6} {L['p_d']:>8.5f} {L['p_z']:>8.5f} {L['p_zz']:>8.5f} {L['shift']:>+13.5f} "
              f"{L['delta']:>+18.4f} {L['p_read']:>7.4f} {tot:>12.5f}")
    print("\n  p_d: depolarising prob per gate (from ZZ on |00>)")
    print("  p_z: Z-dephasing prob per ion per gate (XX on |++>, after removing p_d)")
    print("  p_zz: ZZ-dephasing prob per gate (|X|+i|Y| amplitude on |+0>, after removing both)")
    print("  shift: coherent angle error per gate, from the phase slope; delta is its fraction of theta")
    print("  a negative rate means that term is consistent with zero at this shot count")
    if len(ths) >= 2:
        ps = np.array([chan[str(t)]["p_d"] + 2 * chan[str(t)]["p_z"] + chan[str(t)]["p_zz"] for t in ths])
        ts = np.array(ths)
        print(f"\n  angle test: spread of total error = {ps.max() / ps.min():.2f}x, "
              f"spread of error/theta = {(ps / ts).max() / (ps / ts).min():.2f}x "
              f"(the flat one is what the hardware obeys)")
    json.dump(dict(backend=J["backend"], noise=J.get("noise"), shots=J["shots"], channels=chan),
              open("zz_channel.json", "w"), indent=1)
    print("\n  wrote zz_channel.json  (rehearsal.py reads it: --channel zz_channel.json)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["plan", "submit", "collect"])
    ap.add_argument("--backend", default="simulator")
    ap.add_argument("--noise", default="forte-1")
    ap.add_argument("--shots", type=int, default=500)
    ap.add_argument("--out", default="zzjobs.json")
    ap.add_argument("--thetas", default=None, help="e.g. 0.1,0.25")
    ap.add_argument("--ks", default=None, help="e.g. 0,2,8,32,64")
    ap.add_argument("--families", default=None, help="subset of ZZ,XX,XI,YI")
    a = ap.parse_args()
    if a.thetas:
        THETAS = [float(x) for x in a.thetas.split(",")]
    if a.ks:
        KS = [int(x) for x in a.ks.split(",")]
    if a.families:
        FAMILIES = a.families.split(",")
    SHOTS = a.shots
    {"plan": plan, "submit": submit, "collect": collect}[a.mode](a) if a.mode != "plan" else plan()
