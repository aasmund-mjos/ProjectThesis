"""
Simple sympy script: analytic magnon spectrum to O(q^2)
  (1) from the field theory:  det K(q, omega) = 0, with K as in eq. (6spin_Kmatrix)
  (2) from defolding the single-spin LSWT band of section 5:  omega~(q + m pi/3a)
and prints both, so the coefficients can be compared.

(3) NEW: the modes (null vectors of K) to O(q^0), O(q^1), O(q^2) for every branch, with a numerical check.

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

RUN_SPECTRUM = True      # part (1) takes ~10 min; set False to only compute the modes (~7 min), which re-check
                         # Delta, beta, gamma anyway (the mode equations are only solvable with the right omega(q))
if RUN_SPECTRUM:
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


# ================================================================== (3) the modes (eigenvectors) to O(q^2)
"""
For a branch omega(q) = w0 + w1 q + w2 q^2 + w3 q^3 we solve K(q, omega(q)) v(q) = 0 order by order,
    K(q, omega(q)) = C0 + q C1 + q^2 C2 + ...,     v(q) = v0 + q v1 + q^2 v2 + ...
in the rotated basis, where C0 is diagonal and vanishes exactly on the mode indices p of the branch.
  * rows r (the other modes):  C0_rr v_k[r] = - sum_{j=1..k} C_j[r,:] v_{k-j}       -> v_k[r]
  * rows p (the mode itself):  sum_{j=1..k+1} C_j[p,:] v_{k+1-j} = 0                -> v_k[p]  (and w_{k+1})
Normalisation: the component v[p[0]] = 1 to all orders. For a degenerate pair (p = [p0, p1]) the
second component v[p1] is fixed one order later; at k = 0 this is the null vector of C1_pp (it picks the
+beta or -beta branch), and v2[p1] needs the q^3 coefficient w3 of omega, which comes out as a by-product.
Every p-row equation that is not used to fix an unknown is checked to vanish, which re-checks Delta, beta, gamma.
The vector is finally rotated back to the fields (pi^x_1, pi^x_2, pi^x_3, pi^y_1, pi^y_2, pi^y_3) with O.
"""
w3 = sp.Symbol('omega_3')
NUM = {u: sp.Rational(7, 10)}                    # test point for numerical checks / choosing equations


def num(e, D2):
    if D2 is not None:
        e = e.subs(Dl, sp.sqrt(D2))
    return complex(sp.N(e.subs(NUM)))


def in_Dl(x, D2):
    """write a closed form x (Delta, beta or gamma of a gapped branch) as (rational) * Delta, with Delta = sqrt(D2)"""
    return sp.factor(sp.radsimp(sp.simplify(x*sp.sqrt(D2))))/sp.factor(D2)*Dl


def redf(e, D2):
    """like red, but also allows Delta in a denominator: 1/(a + b Delta) = (a - b Delta)/(a^2 - b^2 D2)"""
    nu, de = sp.fraction(sp.together(e))
    if D2 is None or not de.has(Dl):
        return red(nu/de, D2) if de.has(Dl) is False else red(e, D2)
    de = sp.expand(red(de, D2)); a, b_ = de.coeff(Dl, 0), de.coeff(Dl, 1)
    return red(sp.expand(red(nu, D2)*(a - b_*Dl))/sp.cancel(a**2 - b_**2*D2), D2)


def mode_series(Kq, p, wser, N, D2):
    """null vector of K(q, omega(q)) to O(q^N) in the rotated basis. wser = omega(q) (may contain w3)."""
    n_ = Kq.shape[0]
    r = [i for i in range(n_) if i not in p]
    E = Kq.subs(w, wser).applyfunc(sp.expand)
    C = [E.applyfunc(lambda e: red(e.coeff(q, i), D2)) for i in range(N + 2)]
    for i in r:
        assert C[0][i, i] != 0
    for i in p:
        assert all(red(C[0][i, j], D2) == 0 for j in range(n_)), 'C0 must vanish on the mode rows'
    x = [[sp.Symbol(f'x_{k}_{i}') for i in p[1:]] for k in range(N + 1)]
    v, sol_all = [], {}
    for k in range(N + 1):
        vk = sp.zeros(n_, 1)
        vk[p[0]] = 1 if k == 0 else 0
        for i, s in zip(p[1:], x[k]):
            vk[i] = s
        rhs = sum((C[j][r, :]*v[k - j] for j in range(1, k + 1)), sp.zeros(len(r), 1))
        for a, i in enumerate(r):
            vk[i] = red(-rhs[a]/C[0][i, i], D2)
        v.append(vk)
        if k == N and len(p) == 1:                          # nothing left to fix (omega_3 is not needed here)
            break
        # p rows at order k+1
        eqs = [red(e, D2) for e in sum((C[j][p, :]*v[k + 1 - j] for j in range(1, k + 2)), sp.zeros(len(p), 1))]
        unk = list(x[k]) + ([w3] if any(e.has(w3) for e in eqs) else [])
        sol = {}
        if unk:
            # pick |unk| equations with a non-singular Jacobian at the test point, solve them (linear)
            Jac = sp.Matrix([[e.diff(s) for s in unk] for e in eqs])
            import itertools
            for rows in itertools.combinations(range(len(eqs)), len(unk)):
                if abs(num(Jac.extract(list(rows), list(range(len(unk)))).det(), D2)) > 1e-9:
                    break
            s_ = sp.solve([eqs[i_] for i_ in rows], unk, dict=True)[0]
            sol = {s: redf(val, D2) for s, val in s_.items()}
            sol_all.update(sol)
            for kk in range(k + 1):
                v[kk] = v[kk].applyfunc(lambda e: red(e.subs(sol), D2))
            C = [Ci.applyfunc(lambda e: red(e.subs(sol), D2)) for Ci in C]
        for e in eqs:                                       # all p-row equations must now vanish
            res = num(red(e.subs(sol), D2), D2)
            assert abs(res) < 1e-9, f'p-row equation at order {k+1} does not vanish: {res}'
        if k == N:                                          # the q^(N+1) p-rows were only needed for v_N[p]
            break
    vec = sum((v[k]*q**k for k in range(N + 1)), sp.zeros(n_, 1))
    return vec, sol_all


def nice(e):
    """real part + i * imaginary part, each factored (u > 0)"""
    e = sp.expand_complex(sp.expand(e))
    re_, im_ = [sp.factor(sp.radsimp(sp.simplify(x))) for x in (sp.re(e), sp.im(e))]
    return re_ + sp.I*im_


def show_mode(name, vec, D2, N, basis_names):
    print(f'\n{name}')
    vec = (O*vec).applyfunc(sp.expand)                    # back to (pi^x, pi^y)
    # overall normalisation: largest q^0 component = 1
    v0 = vec.applyfunc(lambda e: e.coeff(q, 0))
    i0 = max(range(len(v0)), key=lambda i: abs(num(v0[i], D2)))
    vec = (vec/v0[i0]).applyfunc(lambda e: red(cut(e, N), D2))
    for nm, e in zip(basis_names, vec):
        e = sp.expand(e.subs(Dl, sp.sqrt(D2)) if D2 is not None else e)
        terms = [nice(e.coeff(q, i)) for i in range(N + 1)]
        print(f'   {nm:8s} = ' + '  +  '.join(f'({t})*q^{i}' if i else f'({t})' for i, t in enumerate(terms)))
    return vec


import mpmath, numpy as np
Kf = sp.lambdify((u, q, w), K, 'mpmath')


def check_numeric(vec, p, wser, sol, D2):
    """independent check at u = 7/10: exact root omega(q) of det K and exact null vector (normalised v[p0] = 1)
    against the series; the error must scale as q^3"""
    D_ = sp.sqrt(D2) if D2 is not None else 0
    wn = sp.expand(sp.N(wser.subs(sol).subs(Dl, D_).subs(NUM)))
    vn_ = sp.N(vec.subs(Dl, D_).subs(NUM))
    f_w = lambda qq: mpmath.mpf(sp.re(sp.N(wn.subs(q, qq))))          # omega(q) is real
    f_v = lambda qq: np.array([complex(sp.N(e.subs(q, qq))) for e in vn_])
    u0 = mpmath.mpf(str(sp.N(NUM[u]))); errs = []
    for qq in (0.02, 0.01):
        W = mpmath.findroot(lambda W_: mpmath.det(Kf(u0, qq, W_)), f_w(qq))
        _, s_, Vh = np.linalg.svd(np.array(Kf(u0, qq, W).tolist(), dtype=complex))
        vn = Vh[-1].conj(); vn = vn/vn[p[0]]
        errs.append(np.max(np.abs(vn - f_v(qq))))
    print(f'   numerical check (u = 7/10): |v_exact - v_series| = {errs[0]:.2e} (q = 0.02), {errs[1]:.2e} (q = 0.01),'
          f' ratio {errs[0]/errs[1]:.1f} (8 = O(q^3) error)')


names6 = ['pi^x_1', 'pi^x_2', 'pi^x_3', 'pi^y_1', 'pi^y_2', 'pi^y_3']
print('\n\n================ modes: K(q, omega(q)) v = 0, v = (pi^x_1, pi^x_2, pi^x_3, pi^y_1, pi^y_2, pi^y_3) ================')
print('(the largest q^0 component is set to 1; pi(x, t) = Re[v e^{i(qx - omega t)}], q in units of 1/a)')
NQ = 2
for name, p, m in [('Delta_1 pair', [4, 5], 1), ('Delta_2 pair', [1, 2], 2)]:
    D2 = gap2[p[0]]
    for sgn in (+1, -1):
        Dm, bm, gm = lswt(sgn*m)                      # omega = Delta + beta q + gamma q^2 (= field theory, shown above)
        wser = Dl + in_Dl(bm, D2)*q + in_Dl(gm, D2)*q**2 + w3*q**3
        # pick the null vector of C1_pp that belongs to this beta: solved inside mode_series
        vec, sol = mode_series(K, p, wser, NQ, D2)
        show_mode(f'{name}, branch m = {sgn*m:+d}:  omega = Delta {"+" if sgn > 0 else "-"} beta q + gamma q^2'
                  + (f' + omega_3 q^3,  omega_3 = {nice(sol[w3].subs(Dl, sp.sqrt(D2)))}' if w3 in sol else ''),
                  vec, D2, NQ, names6)
        check_numeric(vec, p, wser, sol, D2)

D2 = gap2[3]
Dm, bm, gm = lswt(3)
wser = Dl + in_Dl(gm, D2)*q**2
vec, _ = mode_series(K, [3], wser, NQ, D2)
show_mode('Delta_3 (m = 3):  omega = Delta + gamma q^2', vec, D2, NQ, names6)
check_numeric(vec, [3], wser, {}, D2)

cL = sp.sqrt(sp.factor(sp.limit(f/k**2, k, 0)))
vec, _ = mode_series(K, [0], cL*q, NQ, None)
show_mode('Phason (m = 0):  omega = c q', vec, None, NQ, names6)
check_numeric(vec, [0], cL*q, {}, None)
