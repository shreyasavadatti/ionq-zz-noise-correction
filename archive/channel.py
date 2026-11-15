#!/usr/bin/env python3
"""
channel.py - what is the forte-1 noise model actually doing?

The jobs already submitted carry far more information than one energy number.
Each measurement basis gives every Pauli operator supported inside it, so one
run yields hundreds of measured Pauli expectation values. Comparing each one
against its ideal value gives a damping factor, and how that damping varies
with the shape of the Pauli identifies the channel:

  flat in everything                  -> global depolarising
  falls with Pauli weight             -> local depolarising and/or readout error
  X/Y damped more than Z              -> dephasing
  falls with the gate depth it sees   -> gate-rate driven rather than time driven

Usage
  python3 channel.py fetch     read counts for the jobs in jobs.json, save to counts.json
  python3 channel.py           analyse counts.json (no network)
  python3 channel.py fit       fit a channel model to counts.json -> channel_fit.json

Reuses rehearsal.py for the circuit, the ideal state and the model predictions.
"""
import itertools
import json
import sys

import numpy as np
from qiskit.quantum_info import Pauli

import rehearsal as R

N = R.N


# data
def fetch(jobs_file="jobs.json", out="counts.json"):
    from qiskit_ionq import IonQProvider
    J = json.load(open(jobs_file))
    backend = IonQProvider().get_backend("simulator", gateset="native")
    out_d = dict(meta={k: v for k, v in J.items() if k != "jobs"}, counts={})
    for i, j in enumerate(J["jobs"], 1):
        c = R.parse_counts(backend.retrieve_job(j["job_id"]).get_counts())
        out_d["counts"][j["tag"]] = dict(fold=j["fold"], group=j["group"],
                                         shots=sum(c.values()), counts=c)
        print(f"  [{i}/{len(J['jobs'])}] {j['tag']}")
    json.dump(out_d, open(out, "w"))
    print(f"\nsaved {len(out_d['counts'])} records to {out}")


# analysis
def measured(label, cnt, n=N):
    """<P> and its standard error from one basis's counts."""
    sup = [q for q in range(n) if label[n - 1 - q] != 'I']
    shots = sum(cnt.values())
    s = 0
    for bits, c in cnt.items():
        par = -1 if sum(bits[n - 1 - q] == '1' for q in sup) % 2 else 1
        s += par * c
    m = s / shots
    return m, np.sqrt(max(1 - m * m, 0) / shots)


def labels_in(basis, n=N):
    """Every non-identity Pauli measurable in this basis."""
    pos = [i for i, c in enumerate(basis) if c != 'I']
    out = []
    for k in range(1, len(pos) + 1):
        for sub in itertools.combinations(pos, k):
            l = ['I'] * n
            for i in sub:
                l[i] = basis[i]
            out.append(''.join(l))
    return out


def collect_rows(D, B, min_ideal):
    """Measured vs ideal <P> for every Pauli resolvable in the unfolded bases.
    Uses the basis list recorded at submission, not a rebuilt one, so the
    analysis is unaffected by later changes to the correction."""
    groups = D["meta"].get("groups") or B["groups"]
    rows = []
    for tag, rec in D["counts"].items():
        if rec["fold"] != 1:
            continue
        basis = groups[rec["group"]]
        for l in labels_in(basis):
            P = Pauli(l).to_matrix()
            ideal = float(np.real(np.trace(P @ B["r0"])))
            if abs(ideal) < min_ideal:
                continue
            m, se = measured(l, rec["counts"])
            rows.append(dict(label=l, P=P, w=sum(1 for c in l if c != 'I'),
                             ideal=ideal, meas=m, se=se))
    return rows


def fit(counts_file="counts.json", out="channel_fit.json", min_ideal=0.15):
    """Fit per-1q-gate and per-2q-gate depolarising rates, plus readout error,
    to the measured Pauli expectation values. Uses the same channel simulator
    rehearsal.py already applies, so the fitted rates can be fed straight back in."""
    from scipy.optimize import minimize
    D = json.load(open(counts_file))
    meta = D["meta"]
    B = R.build(L=meta.get("layers", R.LAYERS), keep=meta.get("keep", "auto"), verbose=False)
    rows = collect_rows(D, B, min_ideal)
    Fr = R.frame_unitary(B["frame"])
    print(f"fitting to {len(rows)} measured Pauli expectation values")

    def predict(r1, r2, p):
        R.R1Q, R.R2Q = r1, r2
        rho = Fr @ R.native_depol_state(B["nat"]) @ Fr.conj().T
        out = []
        for r in rows:
            v = float(np.real(np.trace(r["P"] @ rho))) * (1 - 2 * p) ** r["w"]
            out.append(v)
        return np.array(out)

    meas = np.array([r["meas"] for r in rows])
    sig = np.array([max(r["se"], 1e-3) for r in rows])

    def chi2(x):
        r1, r2, p = 1 / (1 + np.exp(-x[0])), 1 / (1 + np.exp(-x[1])), 1 / (1 + np.exp(-x[2]))
        r1, r2, p = r1 * 0.05, r2 * 0.05, p * 0.2
        return float(np.sum(((predict(r1, r2, p) - meas) / sig) ** 2))

    def inv(v, hi):
        q = np.clip(v / hi, 1e-6, 1 - 1e-6)
        return np.log(q / (1 - q))

    best = None
    for start in [(R.R1Q, R.R2Q, 0.005), (0.005, 0.004, 0.005), (0.001, 0.005, 0.05)]:
        x0 = [inv(start[0], 0.05), inv(start[1], 0.05), inv(start[2], 0.2)]
        res = minimize(chi2, x0, method="Nelder-Mead",
                       options=dict(maxiter=400, xatol=1e-4, fatol=1e-2))
        if best is None or res.fun < best.fun:
            best = res
    r1 = 0.05 / (1 + np.exp(-best.x[0]))
    r2 = 0.05 / (1 + np.exp(-best.x[1]))
    p = 0.2 / (1 + np.exp(-best.x[2]))
    R.R1Q, R.R2Q = r1, r2
    pred = predict(r1, r2, p)
    resid = (pred - meas) / sig
    print(f"\n  per-1q-gate depolarising r1 = {r1:.5f}   (documented 0.00027, "
          f"{r1 / 0.0002666666666666667:.1f}x)")
    print(f"  per-2q-gate depolarising r2 = {r2:.5f}   (documented 0.00495, "
          f"{r2 / 0.004949333333333333:.2f}x)")
    print(f"  readout error per qubit  p  = {p:.5f}   (published SPAM 0.005, "
          f"{p / 0.005:.1f}x)")
    print(f"\n  reduced chi2 = {best.fun / (len(rows) - 3):.1f}   "
          f"median |residual| = {np.median(np.abs(resid)):.2f} sigma")
    print(f"  mean predicted damping {np.mean(pred / [r['ideal'] for r in rows]):.4f} "
          f"vs measured {np.mean(meas / [r['ideal'] for r in rows]):.4f}")
    json.dump(dict(r1=r1, r2=r2, p_readout=p, layers=meta.get("layers", R.LAYERS),
                   n_operators=len(rows)), open(out, "w"), indent=1)
    print(f"\n  written to {out}")
    print("  feed these back with:  python3 rehearsal.py plan --r1 %.6f --r2 %.6f" % (r1, r2))


def analyse(counts_file="counts.json", min_ideal=0.15):
    D = json.load(open(counts_file))
    meta = D["meta"]
    B = R.build(L=meta.get("layers", R.LAYERS), keep=meta.get("keep", "auto"),
                verbose=False)

    # model states, all in Qiskit convention
    Fr = R.frame_unitary(B["frame"])
    rho_dep = Fr @ R.native_depol_state(B["nat"]) @ Fr.conj().T
    states = {"ideal": B["r0"], "documented depol": rho_dep, "derived": B["rho"]}

    groups = D["meta"].get("groups") or B["groups"]
    rows = []
    for tag, rec in D["counts"].items():
        if rec["fold"] != 1:
            continue
        basis = groups[rec["group"]]
        for l in labels_in(basis):
            P = Pauli(l).to_matrix()
            ideal = float(np.real(np.trace(P @ states["ideal"])))
            if abs(ideal) < min_ideal:
                continue
            m, se = measured(l, rec["counts"])
            w = sum(1 for c in l if c != 'I')
            nxy = sum(1 for c in l if c in 'XY')
            rows.append(dict(label=l, w=w, nxy=nxy, ideal=ideal, meas=m, se=se,
                             damp=m / ideal, dse=se / abs(ideal),
                             dep=float(np.real(np.trace(P @ states["documented depol"]))) / ideal,
                             der=float(np.real(np.trace(P @ states["derived"]))) / ideal))
    if not rows:
        sys.exit("No Pauli terms passed the |ideal| cut; lower --min.")

    def agg(sel, key="damp"):
        """Inverse-variance weighted mean. The same weights are applied to the model
        columns so measured and predicted are compared like for like."""
        if not sel:
            return None
        wgt = 1 / np.array([r["dse"] for r in sel]) ** 2
        d = np.array([r[key] for r in sel])
        return (float(np.sum(d * wgt) / np.sum(wgt)), float(np.sqrt(1 / np.sum(wgt))),
                float(np.std(d)), len(sel))

    print(f"Pauli operators with |<P>_ideal| > {min_ideal}: {len(rows)} "
          f"from {len([1 for r in D['counts'].values() if r['fold'] == 1])} bases\n")

    all_ = agg(rows)
    print(f"Overall damping <P>_measured / <P>_ideal = {all_[0]:.4f} +/- {all_[1]:.4f}"
          f"   (spread across operators {all_[2]:.3f})")
    for nm, k in (("documented depol", "dep"), ("derived", "der")):
        print(f"  same quantity in the {nm} model: {agg(rows, k)[0]:.4f}")

    print("\nBy Pauli weight   (flat => global depolarising; falling => local noise or readout)")
    print(f"  {'w':>2} {'n':>5} {'measured':>18} {'documented depol':>17} {'derived':>9}")
    for w in sorted({r["w"] for r in rows}):
        sel = [r for r in rows if r["w"] == w]
        a = agg(sel)
        print(f"  {w:>2} {a[3]:>5} {a[0]:>11.4f} +/-{a[1]:.4f} "
              f"{agg(sel, 'dep')[0]:>17.4f} {agg(sel, 'der')[0]:>9.4f}")

    print("\nRatio measured / documented-model, per weight")
    print("  flat  => the extra noise is weight-independent (global, or circuit-duration based)")
    print("  falls => the extra noise is local (higher per-gate rate, or readout)")
    for w in sorted({r["w"] for r in rows}):
        sel = [r for r in rows if r["w"] == w]
        rr = agg(sel)[0] / agg(sel, "dep")[0]
        print(f"  w={w}  n={len(sel):>4}   ratio {rr:.4f}")

    print("\nBy number of X/Y letters at fixed weight   (falling => dephasing, not depolarising)")
    print(f"  {'w':>2} {'n_xy':>5} {'n':>5} {'measured':>18} {'documented depol':>17}")
    for w in sorted({r["w"] for r in rows}):
        for nxy in sorted({r["nxy"] for r in rows if r["w"] == w}):
            sel = [r for r in rows if r["w"] == w and r["nxy"] == nxy]
            if len(sel) < 3:
                continue
            a = agg(sel)
            print(f"  {w:>2} {nxy:>5} {a[3]:>5} {a[0]:>11.4f} +/-{a[1]:.4f} "
                  f"{agg(sel, 'dep')[0]:>17.4f}")

    # fit: damping = A * b^weight   (A = global part, b = per-qubit part)
    sel = [r for r in rows if r["damp"] > 0]
    w = np.array([r["w"] for r in sel], float)
    y = np.log([r["damp"] for r in sel])
    sig = np.array([r["dse"] / r["damp"] for r in sel])      # sigma of log(damp)
    sw = 1 / sig ** 2
    Amat = np.vstack([np.ones_like(w), w]).T
    cov = np.linalg.inv(Amat.T @ (Amat * sw[:, None]))
    coef = cov @ (Amat.T @ (y * sw))
    A, b = np.exp(coef[0]), np.exp(coef[1])
    eA, eb = A * np.sqrt(cov[0, 0]), b * np.sqrt(cov[1, 1])
    print(f"\nFit  damping = A * b^weight :  A = {A:.4f} +/- {eA:.4f}   "
          f"b = {b:.4f} +/- {eb:.4f}")
    print(f"  A is the weight-independent part (global depolarising over the whole circuit)")
    print(f"  b is the per-qubit part; readout error p would give b = 1-2p -> "
          f"p = {(1 - b) / 2:.4f} +/- {eb / 2:.4f}")
    print(f"  Forte's published SPAM is 0.5% per qubit, i.e. b = 0.99")
    print("  Caveat: b mixes readout error with local gate noise, which also damps")
    print("  high-weight Paulis more. At these shot counts b resolves to about +/-0.004,")
    print("  so it separates a several-percent effect but not 0.5% cleanly.")

    E0 = R.tr(B["Hq"], B["r0"])
    print(f"\nImplied effective per-ZZ-gate error if all weight-independent damping were gate noise:")
    nzz = sum(1 for nm, _, _ in B["nat"] if nm == "zz")
    print(f"  {nzz} ZZ gates, A = {A:.4f}  ->  r_2q_eff = {1 - A ** (1 / nzz):.5f}"
          f"   (documented r_2q = {R.R2Q:.5f}, ratio {(1 - A ** (1 / nzz)) / R.R2Q:.2f}x)")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:]]
    if args and args[0] == "fetch":
        fetch()
    elif args and args[0] == "fit":
        fit()
    else:
        mi = 0.15
        if "--min" in args:
            mi = float(args[args.index("--min") + 1])
        analyse(min_ideal=mi)
