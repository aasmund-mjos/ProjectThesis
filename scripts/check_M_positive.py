# /// script
# requires-python = ">=3.9"
# dependencies = ["numpy"]
# ///
"""
Check positive definiteness of M_A(q) = Gamma_-[K1,K2] and M_B(q) = Gamma_+[J1,J2]
(6-spin cell, eq. frustrated_Gamma) on n_vals q-points spread uniformly over the
Brillouin zone -pi/(6a) <= q < pi/(6a).

Usage:  uv run check_M_positive.py   (set J2, D, n_vals, a, t_kind in the __main__ block)

Parameters: J1 is fixed by the pitch condition J1 = -(2 J2 + D/sqrt(3)), and
    K1 = J1 cos(pi/3) - D sin(pi/3),  K2 = J2 cos(2pi/3),  A0 = J2 - J1 + sqrt(3) D.
t(q):
    trunc : t(q) = 1 + 3iqa - 9(qa)^2        (the gradient expansion, as in the thesis)
    exact : t(q) = (1 + exp(6iqa))/2          (the lattice expression it expands)
The overall prefactor S^2/(6a) > 0 is left out, since it does not change the signs.
"""
import numpy as np

def couplings(J2, D):
    J1 = -(2*J2 + D/np.sqrt(3))
    K1 = J1*np.cos(np.pi/3) - D*np.sin(np.pi/3)
    K2 = J2*np.cos(2*np.pi/3)
    A0 = J2 - J1 + np.sqrt(3)*D
    return J1, K1, K2, A0

def Gamma(X1, X2, sign, t, A0):
    """Gamma_{sign}[X1,X2] with T -> t, T^dagger -> conj(t)."""
    tc = np.conj(t)
    return np.array([
        [A0,              X1 + sign*X2*tc, X2 + sign*X1*tc],
        [X1 + sign*X2*t,  A0,              X1 + sign*X2*tc],
        [X2 + sign*X1*t,  X1 + sign*X2*t,  A0             ]])

def t_of_q(q, a, kind):
    if kind == "trunc":
        return 1 + 3j*q*a - 9*(q*a)**2
    return (1 + np.exp(6j*q*a))/2

def check(J2, D, n_vals, kind, a=1.0, tol=0.0):
    J1, K1, K2, A0 = couplings(J2, D)
    qs = np.linspace(-np.pi/(6*a), np.pi/(6*a), n_vals, endpoint=False)
    print(f"\n=== t(q) = {kind}:  J2={J2}, D={D}  ->  J1={J1:.6g}, K1={K1:.6g}, K2={K2:.6g}, A0={A0:.6g}")
    found = False
    for name, (X1, X2, sign) in {"M_A": (K1, K2, -1), "M_B": (J1, J2, +1)}.items():
        eigs = np.array([np.linalg.eigvalsh(Gamma(X1, X2, sign, t_of_q(q, a, kind), A0)) for q in qs])
        lam_min = eigs.min(axis=1)
        i = lam_min.argmin()
        print(f"{name}: smallest eigenvalue {lam_min[i]:.6g} at qa = {qs[i]*a:.6g}")
        neg = qs[lam_min <= tol]
        if neg.size:
            found = True
            print(f"  NEGATIVE eigenvalue found at {neg.size} of {n_vals} q-points, "
                  f"closest to q=0 at |qa| = {np.abs(neg).min()*a:.4g}")
        else:
            print(f"  positive definite at all {n_vals} q-points")
    return found

if __name__ == "__main__":
    J2 = 1.0          # next-nearest-neighbour coupling
    D = 1.0           # DMI strength
    n_vals = 1000     # number of q-points in the Brillouin zone
    a = 1.0           # lattice constant
    t_kind = "both"   # "trunc", "exact" or "both"

    kinds = ["trunc", "exact"] if t_kind == "both" else [t_kind]
    results = {k: check(J2, D, n_vals, k, a) for k in kinds}
    print("\nSummary:", ", ".join(f"{k}: {'NEGATIVE eigenvalue found' if v else 'all positive'}"
                                  for k, v in results.items()))
