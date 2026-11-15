"""
THEOREM (minimal counterexample, one qubit, two dephasing points).

Circuit:  |0> --RY(pi/2)--> |+> --deph(lam1)--> --RY(theta)--> --deph(lam2)-->

The qubit SLD quantum Fisher information splits as
      F = T1 + T2,   T1 = |d_th r|^2,   T2 = (r . d_th r)^2 / (1 - |r|^2).
T1 is polynomial in (lam1, lam2).  T2 is not: near purity both (r.d_th r)^2
and (1 - |r|^2) vanish, at orders lambda^2 and lambda respectively, so T2 is a
RATIO of noise strengths.

Result: along lam = t*(c1, c2) the limit D(c1,c2) = lim_{t->0+} [F - F0]/t
exists for every direction but is NOT linear in (c1, c2).  Hence no
lambda-independent matrices M^(i) can satisfy
      F = F^(0) - sum_i lam_i M^(i) + O(lam^2).
"""
import sympy as sp
import numpy as np

th, l1, l2, t, c1, c2 = sp.symbols('theta lambda_1 lambda_2 t c_1 c_2',
                                   nonnegative=True)

# Bloch vector.  |+> = (1,0,0); dephasing shrinks x,y by (1-lam);
# RY(theta): x -> x cos th + z sin th,  z -> -x sin th + z cos th
x1, z1 = (1 - l1), sp.Integer(0)
x2 = x1 * sp.cos(th) + z1 * sp.sin(th)
z2 = -x1 * sp.sin(th) + z1 * sp.cos(th)
r = sp.Matrix([(1 - l2) * x2, sp.Integer(0), z2])
dr = r.diff(th)

T1 = sp.simplify((dr.T * dr)[0])
eps = sp.simplify(1 - (r.T * r)[0])
num = sp.simplify((r.T * dr)[0]) ** 2

print("=" * 72)
print("Structure of the two terms")
print("=" * 72)
print(f"  T1 = |d_th r|^2  = {sp.expand(T1)}")
print(f"  1 - |r|^2        = {sp.expand(eps)}")
print(f"  (r . d_th r)^2   = {sp.factor(sp.expand(num))}")

sub = {l1: c1 * t, l2: c2 * t}
print("\n  leading order along lam = t*(c1,c2):")
print(f"    1 - |r|^2      ~ {sp.expand(sp.series(eps.subs(sub), t, 0, 2).removeO())}")
print(f"    (r . d_th r)^2 ~ {sp.expand(sp.series(num.subs(sub), t, 0, 3).removeO())}")
print("    -> numerator O(t^2), denominator O(t):  T2 = O(t), a RATIO of c1,c2")

F0 = sp.simplify(T1.subs({l1: 0, l2: 0}))
print(f"\n  F(lambda=0) = {F0}")

D1 = sp.simplify(sp.limit((T1.subs(sub) - F0) / t, t, 0, '+'))
D2 = sp.simplify(sp.trigsimp(
    sp.limit((num.subs(sub) / eps.subs(sub)) / t, t, 0, '+')))

print("\n" + "=" * 72)
print("Directional derivative  D(c1,c2) = lim_{t->0+} [F(t c1, t c2) - F0]/t")
print("=" * 72)
print(f"\n  from T1 (benign)   : {sp.expand(D1)}")
print(f"  from T2 (singular) : {D2}")

D = sp.simplify(D1 + D2)
print(f"\n  D(c1,c2) = {D}")

mixed = sp.simplify(sp.diff(D, c1, c2))
print(f"\n  d^2 D / dc1 dc2 = {mixed}")
print(f"  identically zero (i.e. additive)?  {sp.simplify(mixed) == 0}")

D10 = sp.simplify(sp.trigsimp(D.subs({c1: 1, c2: 0})))
D01 = sp.simplify(sp.trigsimp(D.subs({c1: 0, c2: 1})))
D11 = sp.simplify(sp.trigsimp(D.subs({c1: 1, c2: 1})))
defect = sp.simplify(sp.trigsimp(D11 - D10 - D01))
print(f"\n  D(1,0)          = {D10}")
print(f"  D(0,1)          = {D01}")
print(f"  D(1,1)          = {D11}")
print(f"  D(1,0)+D(0,1)   = {sp.simplify(D10 + D01)}")
print(f"\n  ADDITIVITY DEFECT = {defect}")
print(f"  identically zero? {sp.simplify(defect) == 0}")

# numerical check
print("\n" + "=" * 72)
print("Check against exact density-matrix SLD QFI (no Bloch formula used)")
print("=" * 72)

Zm = np.array([[1, 0], [0, -1]], dtype=complex)


def ry(a):
    return np.array([[np.cos(a / 2), -np.sin(a / 2)],
                     [np.sin(a / 2), np.cos(a / 2)]], dtype=complex)


def build(theta, lam1, lam2):
    rho = np.array([[1, 0], [0, 0]], dtype=complex)
    U = ry(np.pi / 2); rho = U @ rho @ U.conj().T
    p = lam1 / 2; rho = (1 - p) * rho + p * (Zm @ rho @ Zm)
    U = ry(theta); rho = U @ rho @ U.conj().T
    p = lam2 / 2; rho = (1 - p) * rho + p * (Zm @ rho @ Zm)
    return rho


def qfi(theta, lam1, lam2, h=1e-6):
    rho = build(theta, lam1, lam2)
    d = (build(theta + h, lam1, lam2) - build(theta - h, lam1, lam2)) / (2 * h)
    p, V = np.linalg.eigh(rho)
    p = np.clip(p, 0, None)
    A = V.conj().T @ d @ V
    tot = 0.0
    for m in range(2):
        for n in range(2):
            s = p[m] + p[n]
            if s > 1e-15:
                tot += 2 * abs(A[m, n]) ** 2 / s
    return tot


tv, F0n = 0.7, float(F0)
print(f"\n  theta = {tv},  F0 = {F0n}")
print(f"  {'t':>10} {'D(1,1)':>12} {'D(1,0)':>12} {'D(0,1)':>12} {'defect':>12}")
for s in [1e-4, 1e-5, 1e-6, 1e-7]:
    d11 = (qfi(tv, s, s) - F0n) / s
    d10 = (qfi(tv, s, 0.0) - F0n) / s
    d01 = (qfi(tv, 0.0, s) - F0n) / s
    print(f"  {s:10.1e} {d11:12.6f} {d10:12.6f} {d01:12.6f} {d11-d10-d01:12.6f}")

fD11, fD10 = sp.lambdify(th, D11, 'numpy'), sp.lambdify(th, D10, 'numpy')
fD01, fdef = sp.lambdify(th, D01, 'numpy'), sp.lambdify(th, defect, 'numpy')
print(f"\n  closed form at theta={tv}:  D(1,1)={float(fD11(tv)):.6f}  "
      f"D(1,0)={float(fD10(tv)):.6f}  D(0,1)={float(fD01(tv)):.6f}")
print(f"  predicted defect = {float(fdef(tv)):.6f}")

print("\n  defect across theta (zero everywhere would mean additivity holds):")
print(f"  {'theta':>9} {'defect':>12}")
for a in [0.1, 0.4, 0.7, np.pi / 4, 1.0, 1.3]:
    print(f"  {a:9.4f} {float(fdef(a)):12.6f}")

# overlap contrast
print("\n" + "=" * 72)
print("Contrast: overlap metric on the same circuit")
print("=" * 72)
g = sp.simplify((dr.T * dr)[0] / 2)
gD = sp.expand(sp.limit((g.subs(sub) - g.subs({l1: 0, l2: 0})) / t, t, 0, '+'))
print(f"\n  g = {sp.expand(g)}     (polynomial in lam1, lam2)")
print(f"  directional derivative = {gD}")
print(f"  d^2/dc1 dc2 = {sp.simplify(sp.diff(gD, c1, c2))}  -> linear, additive")
