"""
CONTROL: does my VD implementation help under the noise it was designed for?

ESD/VD estimates <H> in the DOMINANT EIGENVECTOR of rho via Tr[H rho^2]/Tr[rho^2].
It works when the dominant eigenvector ~ ideal state, which holds for
depolarising-like (high-entropy) noise. If my implementation shows VD helping
under depolarising noise and hurting under collective dephasing, the earlier
result is real. If it hurts everywhere, I have a bug.
"""
import numpy as np
from qgt_analytic import op_on, expm_pauli, X, Y, Z
from verify_mitigation import jz_vec, make_ops, tfim, dbl_comm

n, layers = 5, 1
pairs = [(i, i + 1) for i in range(n - 1)]
ops, npar = make_ops(n, layers, pairs)
JZ = jz_vec(n)
H = tfim(n)
d = 2 ** n
theta = np.random.default_rng(11).uniform(0, 2 * np.pi, npar)
Paulis = {q: [op_on(n, {q: P}) for P in (X, Y, Z)] for q in range(n)}
Zs = [op_on(n, {q: Z}) for q in range(n)]


def evolve(noise, s):
    rho = np.zeros((d, d), dtype=complex); rho[0, 0] = 1.0
    rho0 = rho.copy()
    dj = JZ[:, None] - JZ[None, :]
    damp = np.exp(-0.5 * s * dj ** 2)
    for op in ops:
        if op[0] == 'u':
            U = expm_pauli(op[1], theta[op[2]])
            rho = U @ rho @ U.conj().T
            rho0 = U @ rho0 @ U.conj().T
        else:
            if noise == 'collective':
                rho = rho * damp
            elif noise == 'depolarising':      # local depolarising on all qubits
                for q in range(n):
                    rho = (1 - s) * rho + (s / 3) * sum(
                        P @ rho @ P for P in Paulis[q])
            elif noise == 'independent_deph':
                for Zq in Zs:
                    rho = (1 - s / 2) * rho + (s / 2) * (Zq @ rho @ Zq)
            elif noise == 'global_depol':
                rho = (1 - s) * rho + s * np.eye(d, dtype=complex) / d
    return rho, rho0


print("=" * 90)
print("Does VD (Tr[H rho^2]/Tr[rho^2]) help, per noise type?")
print("errors are |estimate - ideal|; 'gain' = unmitigated / VD  (>1 means VD helps)")
print("=" * 90)
print(f"{'noise':>19} {'s':>7} {'1-lam':>8} {'|unmit|':>11} {'|VD|':>11} "
      f"{'gain':>8} {'entropy':>8} {'domvec ovlp':>12}")

for noise in ['global_depol', 'depolarising', 'independent_deph', 'collective']:
    for s in [0.01, 0.03]:
        rho, rho0 = evolve(noise, s)
        E0 = float(np.real(np.trace(H @ rho0)))
        w, V = np.linalg.eigh(rho)
        o = np.argsort(w)[::-1]; w = np.clip(w[o], 0, None); V = V[:, o]
        ww = w[w > 1e-14]
        ent = float(-(ww * np.log(ww)).sum())
        psi0 = np.linalg.eigh(rho0)[1][:, -1]
        ovlp = float(abs(V[:, 0].conj() @ psi0) ** 2)
        e_raw = abs(float(np.real(np.trace(H @ rho))) - E0)
        r2 = rho @ rho
        e_vd = abs(float(np.real(np.trace(H @ r2) / np.trace(r2))) - E0)
        print(f"{noise:>19} {s:7.3f} {1-w[0]:8.4f} {e_raw:11.3e} {e_vd:11.3e} "
              f"{e_raw/e_vd:8.2f} {ent:8.4f} {ovlp:12.8f}")

print("\n" + "=" * 90)
print("Interpretation: VD converges to <H> in the dominant eigenvector.")
print("'domvec ovlp' = |<dominant eigenvector | ideal state>|^2.")
print("VD can only help when that overlap is ~1.")
