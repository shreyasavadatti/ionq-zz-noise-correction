#!/usr/bin/env python3
"""
Figures and summary numbers for the write-up.

  python3 make_figures.py        writes paper/figures/*.pdf and results/simulation_summary.json

The IonQ simulator figure uses the IonQ cloud simulator run of zzchar.py (results/ionq_simulator_zzchar.md).
The depth and coherent-error figures use the local density-matrix study in zzmodel_sim.py.
"""
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import zzmodel_sim as zm

OUT = os.path.join("paper", "figures")
os.makedirs(OUT, exist_ok=True)
os.makedirs("results", exist_ok=True)

INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
C = dict(corr="#2a78d6", zne="#eb6834", ro="#1baf7a", raw="#8a8985")
M = dict(corr="o", zne="s", ro="^", raw="D")
LAB = dict(raw="raw", ro="readout mitigation", zne="ZNE + readout", corr="this work + readout")

plt.rcParams.update({
    "font.family": "serif", "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
    "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.6,
    "lines.markersize": 5, "savefig.bbox": "tight",
})


# figure 1
def figure_ionq_simulator():
    ks = np.array([0, 4, 16, 64])
    data = {
        0.1: dict(ZZ=[1, .912, .812, .444], XX=[1, .936, .860, .420],
                  XI=[1, -.760, -.584, -.392], YI=[.040, .576, -.464, .200],
                  p_d=0.01239, p_z=0.0, p_zz=0.00045),
        0.2: dict(ZZ=[1, .904, .828, .448], XX=[1, .908, .768, .428],
                  XI=[1, .212, .268, -.024], YI=[-.032, -.952, .772, -.336],
                  p_d=0.01196, p_z=0.00047, p_zz=0.00118),
    }
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.5), sharey=True)
    kk = np.linspace(0, 64, 200)
    fams = [("ZZ", r"$\langle ZZ\rangle$ from $|00\rangle$", C["corr"], "o"),
            ("XX", r"$\langle XX\rangle$ from $|{+}{+}\rangle$", C["zne"], "s"),
            ("X1", r"$|\langle X_1\rangle + i\langle Y_1\rangle|$ from $|{+}0\rangle$", C["ro"], "^")]
    for ax, th in zip(axs, (0.1, 0.2)):
        d = data[th]
        D = 1 - 16 * d["p_d"] / 15
        oz, ozz = 1 - 2 * d["p_z"], 1 - 2 * d["p_zz"]
        amp = np.hypot(d["XI"], d["YI"])
        model = dict(ZZ=D ** kk, XX=(D * oz * oz) ** kk, X1=(D * oz * ozz) ** kk)
        meas = dict(ZZ=d["ZZ"], XX=d["XX"], X1=amp)
        se = np.sqrt(np.clip(1 - np.array(meas["ZZ"]) ** 2, 1e-4, None) / 500)
        for key, lab, col, mk in fams:
            ax.plot(kk, model[key], color=col, lw=1.2, alpha=0.9)
            ax.errorbar(ks, meas[key], yerr=se, fmt=mk, color=col, ms=5, capsize=0,
                        mec="white", mew=0.8, label=lab)
        ax.set_title(rf"gate angle $\theta = {th}$ turns", color=INK)
        ax.set_xlabel(r"number of ZZ($\theta$) gates, $k$")
        ax.set_xticks(ks)
        ax.set_ylim(0, 1.08)
    axs[0].set_ylabel("measured signal")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.08))
    fig.subplots_adjust(bottom=0.25)
    fig.savefig(os.path.join(OUT, "fig_ionq_simulator.pdf"))
    plt.close(fig)


# shared study
TRUE = dict(p_zz=0.004, p_z=0.002, p_d=0.003, p1=3e-4)    # rates at theta = 0.25
T, PR, SHOTS = 0.1, 0.006, 500
KS = [0, 1, 2, 4, 8, 16, 32, 64]


def learned_params(true_nm, seed):
    est, _, _ = zm.learn(T, KS, true_nm, PR, SHOTS, np.random.default_rng(seed))
    return dict(delta=est["delta"], p_zz=est["p_zz"], p_z=est["p_z"], p_d=est["p_d"], ref=T)


def biases(n, layers, nm, params, H, seed):
    L = zm.tfim_layers(n, layers, T, seed)
    exact = zm.ev(zm.run(n, L, nm, exact=True), H)
    r1, r3 = zm.run(n, L, nm, 1), zm.run(n, L, nm, 3)
    raw = zm.measure_with_readout(r1, H, n, PR, False)
    ro = zm.measure_with_readout(r1, H, n, PR, True)
    e3 = zm.measure_with_readout(r3, H, n, PR, True)
    zne = ro + (ro - e3) / 2
    corr = zm.measure_with_readout(r1, zm.H_eff(n, L, params, H), n, PR, True)
    return dict(raw=abs(raw - exact), ro=abs(ro - exact), zne=abs(zne - exact), corr=abs(corr - exact))


def figure_depth(n=5, seeds=8):
    nm = zm.ZZNoise(delta=0.01, **TRUE)
    params = learned_params(nm, 11)
    H = zm.hamiltonian(n, "tfim")
    depths = [2, 4, 6, 8, 10]
    res = {k: [] for k in LAB}
    for Ld in depths:
        rows = [biases(n, Ld, nm, params, H, s) for s in range(seeds)]
        for k in LAB:
            v = np.array([r[k] for r in rows])
            res[k].append((float(np.median(v)), float(np.percentile(v, 25)), float(np.percentile(v, 75))))
        print(f"  depth {Ld:2d} layers: " + "  ".join(f"{k} {res[k][-1][0]:.4f}" for k in LAB))
    gates = [4 * d for d in depths]
    fig, ax = plt.subplots(figsize=(3.4, 2.7))
    for k in ("raw", "ro", "zne", "corr"):
        med = np.array([r[0] for r in res[k]])
        lo = np.array([r[1] for r in res[k]]); hi = np.array([r[2] for r in res[k]])
        ax.fill_between(gates, lo, hi, color=C[k], alpha=0.12, lw=0)
        ax.plot(gates, med, marker=M[k], color=C[k], mec="white", mew=0.8, label=LAB[k])
    ax.set_yscale("log")
    ax.set_xlabel("ZZ gates in the circuit")
    ax.set_ylabel(r"|bias| in $\langle H\rangle$")
    ax.set_xticks(gates)
    ax.legend(frameon=False, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 1.0))
    fig.savefig(os.path.join(OUT, "fig_depth.pdf"))
    plt.close(fig)
    return dict(depth_layers=depths, zz_gates=gates, seeds=seeds, median_iqr=res, learned=params)


def figure_coherent(n=5, seeds=8):
    H = zm.hamiltonian(n, "tfim")
    deltas = [0.0, 0.01, 0.02, 0.05, 0.1]
    res = {k: [] for k in LAB}
    for dl in deltas:
        nm = zm.ZZNoise(delta=dl, **TRUE)
        params = learned_params(nm, 21)
        rows = [biases(n, 5, nm, params, H, s) for s in range(seeds)]
        for k in LAB:
            v = np.array([r[k] for r in rows])
            res[k].append((float(np.median(v)), float(np.percentile(v, 25)), float(np.percentile(v, 75))))
        print(f"  delta {dl:.2f}: " + "  ".join(f"{k} {res[k][-1][0]:.4f}" for k in LAB))
    x = [100 * d for d in deltas]
    fig, ax = plt.subplots(figsize=(3.4, 2.7))
    for k in ("raw", "ro", "zne", "corr"):
        med = np.array([r[0] for r in res[k]])
        lo = np.array([r[1] for r in res[k]]); hi = np.array([r[2] for r in res[k]])
        ax.fill_between(x, lo, hi, color=C[k], alpha=0.12, lw=0)
        ax.plot(x, med, marker=M[k], color=C[k], mec="white", mew=0.8, label=LAB[k])
    ax.set_yscale("log")
    ax.set_xlabel(r"coherent over-rotation of each ZZ gate (% of $\theta$)")
    ax.set_ylabel(r"|bias| in $\langle H\rangle$")
    ax.set_xticks(x)
    ax.legend(frameon=False, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 1.0))
    fig.savefig(os.path.join(OUT, "fig_coherent.pdf"))
    plt.close(fig)
    return dict(deltas=deltas, seeds=seeds, layers=5, median_iqr=res)


def replot():
    """Redraw the depth and coherent-error figures from results/simulation_summary.json without rerunning."""
    S = json.load(open("results/simulation_summary.json"))
    for key, x, xlabel, fname in [
            ("depth", S["depth"]["zz_gates"], "ZZ gates in the circuit", "fig_depth.pdf"),
            ("coherent", [100 * d for d in S["coherent"]["deltas"]],
             r"coherent over-rotation of each ZZ gate (% of $\theta$)", "fig_coherent.pdf")]:
        res = S[key]["median_iqr"]
        fig, ax = plt.subplots(figsize=(3.4, 2.7))
        for k in ("raw", "ro", "zne", "corr"):
            med = np.array([r[0] for r in res[k]])
            lo = np.array([r[1] for r in res[k]]); hi = np.array([r[2] for r in res[k]])
            ax.fill_between(x, lo, hi, color=C[k], alpha=0.12, lw=0)
            ax.plot(x, med, marker=M[k], color=C[k], mec="white", mew=0.8, label=LAB[k])
        ax.set_yscale("log"); ax.set_xlabel(xlabel); ax.set_ylabel(r"|bias| in $\langle H\rangle$")
        ax.set_xticks(x)
        ax.legend(frameon=False, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 1.0))
        fig.savefig(os.path.join(OUT, fname)); plt.close(fig)


if __name__ == "__main__":
    import sys
    if "--replot" in sys.argv:
        figure_ionq_simulator(); replot(); sys.exit()
    print("Figure 1: IonQ simulator characterization")
    figure_ionq_simulator()
    print("Figure 2: bias against circuit depth")
    dep = figure_depth()
    print("Figure 3: bias against coherent miscalibration")
    coh = figure_coherent()
    json.dump(dict(depth=dep, coherent=coh), open("results/simulation_summary.json", "w"), indent=1)
    print("wrote paper/figures/ and results/simulation_summary.json")
