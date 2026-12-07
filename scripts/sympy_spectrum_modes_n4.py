"""
Analytic magnon spectrum and modes to O(q^2) for the 4-spin cell (Section 4, no nearest-neighbour J1):
  (1) spectrum from the field theory, det M(q, omega) = 0, with M as in eq. (eq:Mmatrix), basis (pi1, phi2, pi2, phi1),
      compared with the closed forms of eq. (eq:smallq-coeffs);
  (2) the modes (null vectors of M) to O(q^0), O(q^1), O(q^2) for every branch, with a numerical check.
No LSWT here.

Units S = a = J = 1, so everything depends on d = D/J only; q is in units of 1/a and omega in units of SJ.
Restore units with  omega -> S J * (...),  q -> q a.
"""
import itertools
import mpmath
import numpy as np
import sympy as sp

d = sp.symbols('d', positive=True)               # d = D/J
q, w = sp.symbols('q omega', real=True)
Dl, b, g, c = sp.symbols('Delta beta gamma c', real=True)

# ------------------------------------------------------------------ coefficients, eqs. (eq:lamdefs) and (eq:coeffs), S = a = J = 1
J, D = sp.Integer(1), d
A0 = 4*J + 2*D
kap = 1/(8*(2*J + D)); m = D/2
rho_perp = 2*J*(J + D)/(2*J + D); rho_par = (4*J**2 + 4*J*D - D**2)/(2*(2*J + D))
eta = 2*D**2/(2*J + D); gam = D/(2*(2*J + D))
zeta = D*(J + D)/(2*J + D)**2; xi = D**2/(2*(2*J + D)**2)
lam_par = 8*J/A0; lam_perp = 8*J/A0 + 4*D**2/A0**2; mu = 2*D/A0; nu = 4*D/A0

# ------------------------------------------------------------------ the M matrix (eq:Mmatrix), basis (pi1, phi2, pi2, phi1)
E_par = 2*kap*w**2*(1 + lam_par*q**2) - 2*rho_par*q**2 - 2*m
E_perp = 2*kap*w**2*(1 + lam_perp*q**2) - 2*rho_perp*q**2 - 2*m
c_par = -2*m + eta*q**2 + sp.I*D*q
M = sp.Matrix([
    [E_par,                           c_par,                           sp.I*xi*w*q**2,                     -gam*w*q + sp.I*zeta*w*q**2],
    [sp.conjugate(c_par),             E_par,                           gam*w*q + sp.I*zeta*w*q**2,         sp.I*xi*w*q**2],
    [-sp.I*xi*w*q**2,                 gam*w*q - sp.I*zeta*w*q**2,      E_perp,                             2*kap*w**2*(sp.I*mu*q + nu*q**2)],
    [-gam*w*q - sp.I*zeta*w*q**2,     -sp.I*xi*w*q**2,                 2*kap*w**2*(-sp.I*mu*q + nu*q**2),  E_perp]])
assert sp.simplify(M - M.H) == sp.zeros(4, 4)     # Hermitian for real q, omega

# rotate to the q = 0 eigenvectors: there M(q=0) is diagonal
#   0: pi1 - phi2 (phason, omega = 0) | 1: pi1 + phi2 (omega^2 = 2 Delta^2) | 2, 3: pi2, phi1 (Delta pair)
O = sp.Matrix([[1, 1, 0, 0], [-1, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
K = (O.T*M*O).applyfunc(sp.expand)
assert all(K[i, j].subs(q, 0) == 0 for i in range(4) for j in range(4) if i != j)


# ------------------------------------------------------------------ helpers
def cut(e, n):                                   # keep powers q^0 ... q^n
    e = sp.expand(e)
    return sum(e.coeff(q, i)*q**i for i in range(n + 1))


def red(e, D2):
    """write e as a polynomial in Delta, beta, gamma, c, use Delta^2 = D2, and simplify each coefficient (rational in d)"""
    e = sp.expand(e)
    if D2 is not None and e.has(Dl):
        e = sp.expand(sum(cf*D2**(n//2)*Dl**(n % 2) for (n,), cf in sp.Poly(e, Dl).terms()))
    gens = [x for x in (Dl, b, g, c) if e.has(x)]
    if not gens:
        return sp.cancel(e)
    return sum(sp.cancel(cf)*sp.prod([x**n for x, n in zip(gens, mon)]) for mon, cf in sp.Poly(e, *gens).terms())


def det_near_mode(Kq, p, n, D2=None):
    """det of the Schur complement K_eff = K_pp - K_pr K_rr^-1 K_rp, as a series in q up to q^n.
    Its zeros are the zeros of det K near the chosen mode(s) p, since K_rr is invertible there."""
    r = [i for i in range(Kq.shape[0]) if i not in p]
    E = Kq.applyfunc(sp.expand)
    C = [E.applyfunc(lambda e: red(e.coeff(q, i), D2)) for i in range(n + 1)]
    pp = [x.extract(p, p) for x in C]; pr = [x.extract(p, r) for x in C]
    rp = [x.extract(r, p) for x in C]; rr = [x.extract(r, r) for x in C]
    X = [sp.diag(*[sp.cancel(1/rr[0][i, i]) for i in range(len(r))])]
    for i in range(1, n + 1):
        X.append((-X[0]*sum((rr[j]*X[i - j] for j in range(1, i + 1)), sp.zeros(len(r)))).applyfunc(lambda e: red(e, D2)))
    Keff = sp.zeros(len(p))
    for i in range(n + 1):
        term = pp[i] - sum((pr[a_]*X[b_]*rp[i - a_ - b_] for a_ in range(1, i) for b_ in range(0, i - a_) if i - a_ - b_ >= 1),
                           sp.zeros(len(p)))
        Keff += term.applyfunc(lambda e: red(e, D2))*q**i
    det = cut(Keff.det(method='berkowitz'), n)
    return sum(red(det.coeff(q, i), D2)*q**i for i in range(n + 1))


def show(name, ft, th):
    print(f'\n{name}')
    for lab, x, y in zip(['Delta', 'beta ', 'gamma'], ft, th):
        x, y = sp.factor(sp.simplify(x)), sp.factor(sp.simplify(y))
        print(f'   {lab}  field theory: {x}\n          eq. (smallq-coeffs): {y}\n          equal: {sp.simplify(x - y) == 0}')


# ------------------------------------------------------------------ closed forms of eq. (eq:smallq-coeffs), S = a = J = 1
th = dict(c=sp.sqrt(2)*sp.sqrt((d + 2)*(d + 4)), Delta=2*sp.sqrt(d*(d + 2)), beta=d**sp.Rational(3, 2)/sp.sqrt(d + 2),
          gamma=(32 + 16*d - d**3)/(4*sp.sqrt(d*(d + 2))*(d + 2)), delta=(8 - 6*d - d**2)/(2*sp.sqrt(2)*sp.sqrt(d*(d + 2))))

# ------------------------------------------------------------------ (1) spectrum, mode by mode
gap2 = [sp.factor(sp.cancel(-K[i, i].subs({q: 0, w: 0})/K[i, i].subs(q, 0).diff(w, 2)*2)) for i in range(4)]
print('omega^2 at q = 0 in the rotated basis:', gap2)
spec = {}

D2 = gap2[2]                                                          # Delta pair (pi2, phi1)
det = det_near_mode(K.subs(w, Dl + b*q + g*q**2), [2, 3], 3, D2)      # = q^2 F2(beta) + q^3 F3(beta, gamma)
for sgn in (+1, -1):
    beta = [x for x in sp.solve(det.coeff(q, 2), b) if sgn*sp.N((x.subs(Dl, sp.sqrt(D2))).subs(d, 1)) > 0][0]
    gamma = sp.solve(det.coeff(q, 3).subs(b, beta), g)[0]
    spec[sgn] = (sp.sqrt(D2), beta.subs(Dl, sp.sqrt(D2)), gamma.subs(Dl, sp.sqrt(D2)))
    show(f'omega_{"+" if sgn > 0 else "-"} = Delta {"+" if sgn > 0 else "-"} beta q + gamma q^2', spec[sgn],
         [th['Delta'], sgn*th['beta'], th['gamma']])

D2 = gap2[1]                                                          # omega_4, non-degenerate
det = det_near_mode(K.subs(w, Dl + b*q + g*q**2), [1], 2, D2)         # = q F1(beta) + q^2 F2(beta, gamma)
beta = sp.solve(det.coeff(q, 1), b)[0]
gamma = sp.solve(det.coeff(q, 2).subs(b, beta), g)[0]
spec[4] = (sp.sqrt(D2), beta, gamma.subs(Dl, sp.sqrt(D2)))
show('omega_4 = sqrt2 Delta + delta q^2', spec[4], [sp.sqrt(2)*th['Delta'], 0, th['delta']])

det = det_near_mode(K.subs(w, q*(c + g*q)), [0], 3)                  # phason: omega = c q + gamma q^2
cval = max(sp.solve(det.coeff(q, 2), c), key=lambda x: x.subs(d, 1))
gamma = sp.solve(det.coeff(q, 3).subs(c, cval), g)[0]
spec[0] = (0, cval, gamma)
show('omega_1 (phason) = c q + gamma q^2:  Delta = 0, beta = c', spec[0], [0, th['c'], 0])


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
The vector is finally rotated back to the fields (pi1, phi2, pi2, phi1) with O.
"""
w3 = sp.Symbol('omega_3')
NUM = {d: sp.Rational(7, 10)}                    # test point for numerical checks / choosing equations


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
    """real part + i * imaginary part, each factored (d > 0)"""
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


Kf = sp.lambdify((d, q, w), K, 'mpmath')


def check_numeric(vec, p, wser, sol, D2):
    """independent check at d = 7/10: exact root omega(q) of det K and exact null vector (normalised v[p0] = 1)
    against the series; the error must scale as q^3"""
    D_ = sp.sqrt(D2) if D2 is not None else 0
    wn = sp.expand(sp.N(wser.subs(sol).subs(Dl, D_).subs(NUM)))
    vn_ = sp.N(vec.subs(Dl, D_).subs(NUM))
    f_w = lambda qq: mpmath.mpf(sp.re(sp.N(wn.subs(q, qq))))          # omega(q) is real
    f_v = lambda qq: np.array([complex(sp.N(e.subs(q, qq))) for e in vn_])
    u0 = mpmath.mpf(str(sp.N(NUM[d]))); errs = []
    for qq in (0.02, 0.01):
        W = mpmath.findroot(lambda W_: mpmath.det(Kf(u0, qq, W_)), f_w(qq))
        _, s_, Vh = np.linalg.svd(np.array(Kf(u0, qq, W).tolist(), dtype=complex))
        vn = Vh[-1].conj(); vn = vn/vn[p[0]]
        errs.append(np.max(np.abs(vn - f_v(qq))))
    print(f'   numerical check (d = 7/10): |v_exact - v_series| = {errs[0]:.2e} (q = 0.02), {errs[1]:.2e} (q = 0.01),'
          f' ratio {errs[0]/errs[1]:.1f} (8 = O(q^3) error)')



names4 = ['pi1', 'phi2', 'pi2', 'phi1']
print('\n\n================ modes: M(q, omega(q)) v = 0, v = (pi1, phi2, pi2, phi1) ================')
print('(the largest q^0 component is set to 1; field(x, t) = Re[v e^{i(qx - omega t)}], q in units of 1/a)')
NQ = 2
D2 = gap2[2]
for sgn in (+1, -1):
    Dm, bm, gm = spec[sgn]
    wser = Dl + in_Dl(bm, D2)*q + in_Dl(gm, D2)*q**2 + w3*q**3
    vec, sol = mode_series(K, [2, 3], wser, NQ, D2)
    show_mode(f'omega_{"+" if sgn > 0 else "-"} = Delta {"+" if sgn > 0 else "-"} beta q + gamma q^2 + omega_3 q^3,'
              f'  omega_3 = {nice(sol[w3].subs(Dl, sp.sqrt(D2)))}', vec, D2, NQ, names4)
    check_numeric(vec, [2, 3], wser, sol, D2)

D2 = gap2[1]
wser = Dl + in_Dl(spec[4][2], D2)*q**2
vec, _ = mode_series(K, [1], wser, NQ, D2)
show_mode('omega_4 = sqrt2 Delta + delta q^2', vec, D2, NQ, names4)
check_numeric(vec, [1], wser, {}, D2)

wser = spec[0][1]*q + spec[0][2]*q**2
vec, _ = mode_series(K, [0], wser, NQ, None)
show_mode('omega_1 (phason) = c q', vec, None, NQ, names4)
check_numeric(vec, [0], wser, {}, None)
