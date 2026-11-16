"""
Simple sympy script: analytic magnon spectrum to O(q^2)
  (1) from the field theory:  det K(q, omega) = 0, with K as in eq. (6spin_Kmatrix)
  (2) from defolding the single-spin LSWT band of section 5:  omega~(q + m pi/3a)
and prints both, so the coefficients can be compared.

Units S = a = J2 = 1. With the pitch condition everything is rational in u = D/(sqrt3 J2):
  J1 = -(2+u), K1 = -(1+2u), K2 = -1/2, A0 = 3+4u.
"""
import sympy as sp

u = sp.symbols('u', positive=True)              # u = D/(sqrt3 J2)
q, w, k = sp.symbols('q omega k', real=True)
Dl, b, g, c = sp.symbols('Delta beta gamma c', real=True)

# ------------------------------------------------------------------ couplings
J2 = sp.Integer(1); J1 = -(2 + u); K1 = -(1 + 2*u); K2 = sp.Rational(-1, 2); A0 = 3 + 4*u

# ------------------------------------------------------------------ the K matrix (eq. 6spin_Kmatrix, S = a = 1)
T = sp.Matrix([[0, 1, -1], [1, 0, 1], [-1, 1, 0]]); U = sp.ones(3, 3) - sp.eye(3)
AA = sp.Matrix([[0, K2, K1], [-K2, 0, K2], [-K1, -K2, 0]]);  SA = -sp.Matrix([[0, K2, K1], [K2, 0, K2], [K1, K2, 0]])
AB = -sp.Matrix([[0, J2, J1], [-J2, 0, J2], [-J1, -J2, 0]]); SB = sp.Matrix([[0, J2, J1], [J2, 0, J2], [J1, J2, 0]])
LA = (A0*sp.eye(3) + (K1 - K2)*T).inv()          # Lambda_A = (M_A^(0))^-1
LB = (A0*sp.eye(3) + (J1 + J2)*U).inv()          # Lambda_B = (M_B^(0))^-1
NA0 = A0*sp.eye(3) + (K1 + K2)*U
NB0 = A0*sp.eye(3) + (J1 - J2)*T

Minv = lambda L, A, S_: L - 3*sp.I*q*L*A*L + 9*q**2*(L*S_*L - L*A*L*A*L)          # M(q)^-1
Ntil = lambda N0, L, A, S_: N0 - 3*sp.I*q*A + 9*q**2*(S_ - S_*L*S_)               # N~(q)
G = lambda L, S_: L*S_
H = lambda L, A, S_: 3*(L*A - L*A*L*S_)
calG = G(LB, SB) - G(LA, SA).T
calH = H(LB, AB, SB) + H(LA, AA, SA).T

K = sp.Matrix(sp.BlockMatrix([
    [w**2*Minv(LB, AB, SB) - Ntil(NA0, LA, AA, SA), 3*w*(q*calG + sp.I*q**2*calH)],
    [3*w*(q*calG.T - sp.I*q**2*calH.T),              w**2*Minv(LA, AA, SA) - Ntil(NB0, LB, AB, SB)]]))

# rotate to the q = 0 eigenvectors of U (pi^x) and T (pi^y): there K(q=0) is diagonal
O = sp.diag(sp.Matrix([[1, 1, 1], [1, -1, 0], [1, 1, -2]]).T, sp.Matrix([[1, -1, 1], [1, 1, 0], [-1, 1, 2]]).T)
K = (O.T*K*O).applyfunc(sp.expand)
# order of modes: 0 phason | 1,2 Delta_2 pair | 3 Delta_3 | 4,5 Delta_1 pair


# ------------------------------------------------------------------ helpers
def cut(e, n):                                   # keep powers q^0 ... q^n
    e = sp.expand(e)
    return sum(e.coeff(q, i)*q**i for i in range(n + 1))


def red(e, D2):
    """write e as a polynomial in Delta, beta, gamma, c, use Delta^2 = D2, and simplify each coefficient (rational in u)"""
    e = sp.expand(e)
    if D2 is not None and e.has(Dl):
        e = sp.expand(sum(cf*D2**(n//2)*Dl**(n % 2) for (n,), cf in sp.Poly(e, Dl).terms()))
    gens = [x for x in (Dl, b, g, c) if e.has(x)]
    if not gens:
        return sp.cancel(e)
    return sum(sp.cancel(cf)*sp.prod([x**n for x, n in zip(gens, mon)]) for mon, cf in sp.Poly(e, *gens).terms())


def det_near_mode(Kq, p, n, D2=None):
    """det of the Schur complement K_eff = K_pp - K_pr K_rr^-1 K_rp, as a series in q up to q^n.
    Its zeros are the zeros of det K near the chosen mode(s) p, since K_rr is invertible there.
    Everything is done order by order in q:  K = C0 + q C1 + q^2 C2 + ...,  C0 diagonal."""
    r = [i for i in range(6) if i not in p]
    E = Kq.applyfunc(sp.expand)
    C = [E.applyfunc(lambda e: red(e.coeff(q, i), D2)) for i in range(n + 1)]       # C[i] = coefficient of q^i
    pp = [x.extract(p, p) for x in C]; pr = [x.extract(p, r) for x in C]
    rp = [x.extract(r, p) for x in C]; rr = [x.extract(r, r) for x in C]
    # K_rr^-1 = X0 + q X1 + q^2 X2 + ...  with X0 = C0_rr^-1 (diagonal) and X_i = -X0 * sum_j C_j X_(i-j)
    X = [sp.diag(*[sp.cancel(1/rr[0][i, i]) for i in range(len(r))])]
    for i in range(1, n + 1):
        X.append((-X[0]*sum((rr[j]*X[i - j] for j in range(1, i + 1)), sp.zeros(len(r)))).applyfunc(lambda e: red(e, D2)))
    # K_eff order by order (K_pr and K_rp start at q^1)
    Keff = sp.zeros(len(p))
    for i in range(n + 1):
        term = pp[i] - sum((pr[a_]*X[b_]*rp[i - a_ - b_] for a_ in range(1, i) for b_ in range(0, i - a_) if i - a_ - b_ >= 1),
                           sp.zeros(len(p)))
        Keff += term.applyfunc(lambda e: red(e, D2))*q**i
    det = cut(Keff.det(method='berkowitz'), n)
    return sum(red(det.coeff(q, i), D2)*q**i for i in range(n + 1))


# ------------------------------------------------------------------ (2) defolded LSWT band
f = 4*(-K1*(1 - sp.cos(k)) - K2*(1 - sp.cos(2*k)))*(-(K1 + K2) + J1*sp.cos(k) + J2*sp.cos(2*k))   # omega~(k)^2


def lswt(m):
    """omega~(m pi/3 + q) = Delta + beta q + gamma q^2"""
    f0, f1, f2 = [sp.nsimplify(sp.expand(f.diff(k, n).subs(k, m*sp.pi/3))) for n in range(3)]
    D_ = sp.sqrt(sp.factor(f0))
    return D_, sp.simplify(f1/(2*D_)), sp.simplify(f2/(4*D_) - f1**2/(8*D_**3))


def show(name, ft, ls):
    print(f'\n{name}')
    for lab, x, y in zip(['Delta', 'beta ', 'gamma'], ft, ls):
        x, y = sp.factor(sp.simplify(x)), sp.factor(sp.simplify(y))
        print(f'   {lab}  field theory: {x}\n          defolded LSWT: {y}\n          equal: {sp.simplify(x - y) == 0}')


# ------------------------------------------------------------------ (1) field theory, mode by mode
gap2 = [sp.factor(sp.cancel(-K[i, i].subs({q: 0, w: 0})/K[i, i].subs(q, 0).diff(w, 2)*2)) for i in range(6)]

for name, p, m in [('Delta_1 pair (LSWT m = +1)', [4, 5], 1), ('Delta_2 pair (LSWT m = +2)', [1, 2], 2)]:
    D2 = gap2[p[0]]
    det = det_near_mode(K.subs(w, Dl + b*q + g*q**2), p, 3, D2)    # = q^2 F2(beta) + q^3 F3(beta, gamma)
    Dm, bm, gm = lswt(m)
    beta = [x for x in sp.solve(det.coeff(q, 2), b) if abs(sp.N((x.subs(Dl, Dm) - bm).subs(u, 1))) < 1e-9][0]   # branch matching m
    gamma = sp.solve(det.coeff(q, 3).subs(b, beta), g)[0]
    show(name, [sp.sqrt(D2), beta.subs(Dl, sp.sqrt(D2)), gamma.subs(Dl, sp.sqrt(D2))], [Dm, bm, gm])
    print('   (the other branch, m -> -m, has beta -> -beta and the same gamma)')

D2 = gap2[3]                                                          # Delta_3, non-degenerate
det = det_near_mode(K.subs(w, Dl + b*q + g*q**2), [3], 2, D2)         # = q F1(beta) + q^2 F2(beta, gamma)
beta = sp.solve(det.coeff(q, 1), b)[0]
gamma = sp.solve(det.coeff(q, 2).subs(b, beta), g)[0]
show('Delta_3 (LSWT m = 3)', [sp.sqrt(D2), beta, gamma.subs(Dl, sp.sqrt(D2))], lswt(3))

det = det_near_mode(K.subs(w, q*(c + g*q)), [0], 3)                  # phason: omega = c q + gamma q^2
cval = max(sp.solve(det.coeff(q, 2), c), key=lambda x: x.subs(u, 1))
gamma = sp.solve(det.coeff(q, 3).subs(c, cval), g)[0]
cL = sp.sqrt(sp.factor(sp.limit(f/k**2, k, 0)))
show('Phason (LSWT m = 0):  Delta = 0, beta = c', [0, cval, gamma], [0, cL, 0])
