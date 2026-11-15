"""
Is D(0,1) = 0 general, or an artifact of the earlier circuit?

D(0,1) is the first-order response of the SLD QFI to a single dephasing
channel placed at the END of the circuit, acting on an otherwise pure state.

Bloch analysis.  Let r = (x, y, z) be a unit vector (pure), and let dephasing
shrink the x,y components by (1 - lam).  Then to first order in lam:

    1 - |r'|^2      = 2 lam (x^2 + y^2)
    r' . d_th r'    = -2 lam (x xdot + y ydot)
    |d_th r'|^2     = F0 - 2 lam (xdot^2 + ydot^2)

so   D(0,1) = -2 (xdot^2 + ydot^2) + 2 (x xdot + y ydot)^2 / (x^2 + y^2)
            = -2 * || component of (xdot,ydot) PERPENDICULAR to (x,y) ||^2

By Cauchy-Schwarz this is <= 0 (as the data-processing inequality demands),
and it is ZERO exactly when the parameter velocity is RADIAL within the
dephasing plane, i.e. (xdot, ydot) parallel to (x, y).

The earlier circuit kept the state in the xz-plane (y = ydot = 0), where the
2D Cauchy-Schwarz is tight automatically.  That is why D(0,1) vanished.
Any circuit that generates a y-component should give D(0,1) < 0.
"""
import sympy as sp
import numpy as np

th, l2, t, phi = sp.symbols('theta lambda_2 t phi', real=True)


def analyse(rx, ry, rz, label, subs=None):
    """rx,ry,rz: pure-state Bloch components as functions of theta."""
    r0 = sp.Matrix([rx, ry, rz])
    norm = sp.simplify(sp.expand_trig(sp.simplify((r0.T * r0)[0])))
    r = sp.Matrix([(1 - l2) * rx, (1 - l2) * ry, rz])
    dr = r.diff(th)
    T1 = (dr.T * dr)[0]
    eps = 1 - (r.T * r)[0]
    num = (r.T * dr)[0] ** 2
    F0 = sp.simplify(T1.subs(l2, 0))
    D1 = sp.limit((T1.subs(l2, t) - F0) / t, t, 0, '+')
    D2 = sp.limit((num.subs(l2, t) / eps.subs(l2, t)) / t, t, 0, '+')
    D = sp.simplify(sp.trigsimp(sp.simplify(D1 + D2)))

    # geometric prediction: -2 * |perp component of (xdot,ydot) wrt (x,y)|^2
    xd, yd = sp.diff(rx, th), sp.diff(ry, th)
    pred = sp.simplify(sp.trigsimp(
        -2 * ((xd**2 + yd**2) - (rx*xd + ry*yd)**2 / (rx**2 + ry**2))))

    if subs:
        D = sp.simplify(sp.trigsimp(D.subs(subs)))
        pred = sp.simplify(sp.trigsimp(pred.subs(subs)))
    print(f"\n  {label}")
    print(f"    |r|^2 (should be 1)  : {norm}")
    print(f"    D(0,1)               : {D}")
    print(f"    geometric prediction : {pred}")
    print(f"    agree?               : "
          f"{sp.simplify(sp.trigsimp(D - pred)) == 0}")
    return D


print("=" * 72)
print("Does D(0,1) = 0 generalise?")
print("=" * 72)

# Case A: original circuit.  |+> then RY(theta).  Stays in the xz-plane.
analyse(sp.cos(th), sp.Integer(0), -sp.sin(th),
        "A: xz-plane only  (the original circuit)")

# Case B: give the state a y-component.
# |+> -> RZ(phi) -> (cos phi, sin phi, 0) -> RX(theta) rotates y into z.
analyse(sp.cos(phi),
        sp.sin(phi) * sp.cos(th),
        sp.sin(phi) * sp.sin(th),
        "B: with a y-component, phi = pi/3", subs={phi: sp.pi / 3})

# Case C: generic point on the sphere, rotation about z (pure azimuthal motion)
analyse(sp.sin(phi) * sp.cos(th),
        sp.sin(phi) * sp.sin(th),
        sp.cos(phi),
        "C: rotation about z, phi = pi/3", subs={phi: sp.pi / 3})

print("\n" + "=" * 72)
print("Numerical confirmation with exact density matrices")
print("=" * 72)

Zm = np.array([[1, 0], [0, -1]], dtype=complex)


def bloch_to_rho(r):
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    return 0.5 * (np.eye(2, dtype=complex) + r[0]*X + r[1]*Y + r[2]*Zm)


def qfi_from_bloch(rfun, theta, lam, h=1e-6):
    def st(a):
        r = np.array(rfun(a), dtype=float)
        r = np.array([(1 - lam) * r[0], (1 - lam) * r[1], r[2]])
        return bloch_to_rho(r)
    rho = st(theta)
    d = (st(theta + h) - st(theta - h)) / (2 * h)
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


cases = {
    "A  xz-plane": lambda a: (np.cos(a), 0.0, -np.sin(a)),
    "B  with y  ": lambda a: (np.cos(np.pi/3),
                              np.sin(np.pi/3)*np.cos(a),
                              np.sin(np.pi/3)*np.sin(a)),
    "C  about z ": lambda a: (np.sin(np.pi/3)*np.cos(a),
                              np.sin(np.pi/3)*np.sin(a),
                              np.cos(np.pi/3)),
}
tv = 0.7
print(f"\n  theta = {tv}")
print(f"  {'case':<12} {'F0':>10} {'D(0,1) at t=1e-6':>20}")
for name, f in cases.items():
    F0 = qfi_from_bloch(f, tv, 0.0)
    s = 1e-6
    D = (qfi_from_bloch(f, tv, s) - F0) / s
    print(f"  {name:<12} {F0:10.6f} {D:20.6f}")

print("\n  Case A gives 0; B and C do not.  D(0,1) = 0 is NOT general.")
print("  Correct statement: D(0,1) = -2 |perp component of the parameter")
print("  velocity within the dephasing plane|^2  <= 0, vanishing exactly when")
print("  the velocity is radial in that plane.")
