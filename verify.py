#!/usr/bin/env python3
"""Companion checks for main.tex. No inputs, network, or file writes.

Run with Python 3.9+ and SymPy, NumPy and SciPy. The algebraic identities
are exact. Quadrature, ODE and Rayleigh-Ritz checks are finite diagnostics.
They do not replace the analytic form-domain and asymptotic arguments.
"""
import os

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"

from math import comb, factorial
from decimal import Decimal, localcontext

import sympy as sp
import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import eigh
from scipy.special import roots_jacobi, roots_legendre, eval_gegenbauer


def check(test, label):
    if not test:
        raise ArithmeticError(label)


def zero(expression, label):
    value = sp.cancel(expression)
    if value != 0 and sp.simplify(value) != 0:
        raise ArithmeticError(f"{label} residual: {value}")


def exact_geometry():
    s, t, p, mu, E = sp.symbols("s t p mu E")
    u = 1 - t**2
    F = sp.sqrt(u)
    A = 1 + s*t*u

    def dx(f):
        return -F*sp.diff(f, t)/A

    def ds(f):  # fixed x, since x = acos(t) + s F^3 / 3
        return sp.diff(f, s) + u**2 * sp.diff(f, t)/(3*A)

    x = sp.acos(t) + s*F**3/3
    zero(dx(x) - 1, "meridian arclength")
    zero(ds(x), "fixed arclength derivative")
    zero((A**2-1)/u - (2*s*t+s**2*t**2*u), "pole extension")
    zero(A + A.subs(t, -t) - 2, "odd cancellation")
    zero(dx(F) - t/A, "F prime")
    kr = (1+2*s*t**3)/A**3
    ka = (1+2*s*t+s**2*t**2*u)/A**2
    zero(-dx(dx(F))/F - kr, "radial curvature")
    zero((1-dx(F)**2)/u - ka, "angular curvature")
    zero(ka - 1 - (2*s*t**3 + s**2*t**4*u)/A**2, "angular difference")
    for pole in [-1, 1]:
        for curv in [kr, ka]:
            zero(curv.subs(t, pole) - (1+2*pole*s), "pole curvature")
    zero(ds(F)+F**3*dx(F)/3, "deformation of radius")
    zero(ds(1/u)-2*dx(F)/3, "deformation of inverse square")
    c = mu + p*(p-1)
    # Expand the original radial form after f = F^(-p) w.
    a = -p*dx(F)/F
    V = p*(1-kr) + p*(p-1)*(1-ka)
    zero(a**2-dx(a)+mu/u - (c/u-p**2+V), "radial conjugation")
    P = E - c/u
    X = c*F/(3*E)
    zero(ds(P) + X*dx(P) + 2*dx(X)*P, "transport incl. turning points")
    # Final substitution in the even part of the angle integral in (6).
    b, w = sp.symbols("b w")
    zero(b/(1+w**2)/(1-(1-b**2)*w**2/(1+w**2))
         - b/(1+b**2*w**2), "angle integral")
    print("PASS exact geometry, curvature, radial conjugation and transport")


def exact_profiles():
    """Check the integral identity for a general profile and sample powers."""
    h, u, v, F, Fp, E = sp.symbols("h u v F Fp E")
    B = sp.Function("B")
    Z = sp.Function("Z")
    integrand = B(h+v**2*(u-h))
    zero(sp.diff(v*integrand, v)-integrand-2*(u-h)*sp.diff(integrand, u),
         "profile derivative under the integral")
    P = E*(1-h/F**2)
    X = F*Z(F**2)
    Fs = -F**3*B(F**2)*Fp
    target = Z(u)+2*(u-h)*sp.diff(Z(u), u)-h*B(u)
    zero(sp.diff(P, F)*(Fs+X*Fp) + 2*sp.diff(X, F)*Fp*P
         - 2*E*Fp*target.subs(u, F**2), "general profile transport")
    for m in range(7):
        # b(u)=u^m gives a polynomial extension also for negative h.
        B0 = u**m/(2*m+3)
        zero(sp.diff(F**3*B0.subs(u, F**2), F) - F**(2*m+2),
             "general meridian arclength")
        z = h*sp.integrate(sp.expand(B0.subs(u, h+v**2*(u-h))), (v, 0, 1))
        zero(z+2*(u-h)*sp.diff(z, u)-h*B0, "polynomial profile field")
        if not m:
            zero(z-h/3, "standard profile normalization")
    print("PASS general radial profile transport and seven exact monomial tests")


def exact_form_change():
    J, H, T, a, b, c = sp.symbols("J H T a b c")
    # J, H, T are the first three x derivatives of chi.
    # a, b, c are the first three derivatives of X evaluated at chi.
    S = T/J - sp.Rational(3, 2)*(H/J)**2
    derivatives = (a*J, b*J**2 + a*H, c*J**3 + 3*b*J*H + a*T)
    zero(sum(sp.diff(S, z)*dz for z, dz in zip((J, H, T), derivatives))
         - c*J**2, "Schwarzian evolution")
    f = H/(2*J)
    fprime = sp.diff(f, J)*H + sp.diff(f, H)*T
    zero(f*f - fprime + S/2, "integrated cross term")
    q = sp.Rational
    A0, s0 = q(3, 4), q(1, 4)
    check((5+3*s0+s0**2)/A0**3 <= 14, "Kr difference")
    check((2+s0)/A0**2 <= 4, "Ka difference")
    kr_max = (1+2*s0)/A0**3
    kt_max = 6*s0/A0**3 + 3*(1+2*s0)*2*s0/A0**4
    check(kr_max == q(32, 9) and kt_max == q(32, 3), "curvature bounds")
    check((kr_max+kt_max)/A0 == q(512, 27) < 20, "third derivative")
    j2 = 1/(1-2*s0/(3*A0))
    check(j2 == q(9, 7), "Jacobian squared bound")
    p = sp.Symbol("p")
    cost = j2*(14*p+4*p*abs(p-1)+q(10, 3))
    check(cost.subs(p, q(1, 2)) == q(102, 7) < 16, "critical mode")
    # All coefficients nonnegative after the substitution p = 1 + z.
    z = sp.Symbol("z", nonnegative=True)
    slack = sp.expand(4*(2*(1+z)+1)**2-cost.subs(p, 1+z))
    check(all(x > 0 for x in sp.Poly(slack, z).all_coeffs()), "all d >= 3")
    zero(slack - (76*(1+z)**2 + 22*(1+z)-2)/7, "printed slack")
    print("PASS exact Schwarzian, shifted form and dimension-uniform inequalities")


def choose(n, k):
    return comb(n, k) if n >= k >= 0 else 0


def exact_counts():
    # Unit volumes by the recurrence omega_n = 2 pi omega_(n-2) / n.
    vol = [sp.Integer(1), sp.Integer(2)]
    for n in range(2, 16):
        vol.append(2*sp.pi*vol[n-2]/n)
    for n in range(1, 15):
        zero(vol[n]*(n+1)*vol[n+1]/(2*sp.pi)**n
             - sp.Rational(2, factorial(n)), "ball/sphere normalization")
    d, u, delta = sp.symbols("d u delta")
    zero((d+1)/2-delta-(d-1)/2-u - (1-2*delta)/2 - (sp.Rational(1, 2)-u),
         "sawtooth coefficient")
    for d in range(2, 15):
        total = [0, 0]
        for k in range(81):
            mult = []
            for delta in (0, 1):
                # Count angular sectors m = 0,...,k of each parity.
                a = sum(choose(m+d-2-delta, d-2) for m in range(k+1))
                check(a == choose(k+d-1-delta, d-1), "parity multiplicity")
                total[delta] += a
                check(total[delta] == choose(k+d-delta, d), "cumulative count")
                mult.append(a)
            check(sum(mult) == choose(k+d, d)-choose(k+d-2, d), "whole sphere")
    print("PASS exact parity and counting formulas, d = 2..14, k = 0..80")


def gap_checks():
    # Gap counts are evaluated from both comparison thresholds.
    with localcontext() as ctx:
        ctx.prec = 60
        maxerr = Decimal(0)
        k = 10**7
        for d in range(2, 13):
            p = Decimal(d-1)/2
            C = d*d   # s = 1/4
            center = k*(k+d-1)
            phases = [(Decimal(center-C-1), k-1, Decimal("-0.5")),
                      (Decimal(center+C+1), k, Decimal("0.5"))]
            for phase in ("0.125", "0.5", "0.875"):
                u = Decimal(phase)
                phases.append(((k+p+u)**2-p**2, k, Decimal("0.5")-u))
            for lam, j, target in phases:
                check(j*(j+d-1) < lam-C and lam+C < (j+1)*(j+d),
                      "both thresholds in the same gap")
                for delta in (0, 1):
                    root = lam.sqrt()
                    n = choose(j+d-delta, d)
                    scaled = Decimal(n*factorial(d-1))/root**(d-1)
                    scaled -= root/d + Decimal(1-2*delta)/2
                    maxerr = max(maxerr, abs(scaled-target))
        check(maxerr < Decimal("0.00002"), "boundary-scale gap diagnostic")
        print(f"PASS high-precision gap diagnostics, max scaled error {maxerr:.3E}")


def dynamics_and_flow():
    nodes, weights = roots_legendre(192)
    v = nodes*np.pi/2
    err = 0.0
    for b in (0.14, 0.35, 0.67, 0.91, 0.9999):
        t = np.sqrt(1-b*b)*np.sin(v)
        A = 1 + 0.25*t*(1-t*t)
        for y in (A, b*A/(1-t*t)):
            err = max(err, abs((np.pi/2)*np.dot(weights, y)-np.pi))
    check(err < 5e-11, "time/angle quadrature")
    # Track the flow in the r coordinate, with J in the arclength coordinate.
    # Values h near 0 and 1, the negative critical case and exact turns included.
    r0 = np.array([.12, .42, .87, 1.3, np.pi/2, 2.24, 2.92])
    h = np.array([-1., 0., .02, .4, .8, .99999, 1.])
    turns = r0.copy()
    h, r0 = (v.ravel() for v in np.meshgrid(h, r0))
    h = np.r_[h, np.sin(turns)**2]
    r0 = np.r_[r0, turns]
    n = len(r0)

    def ode(s, state):
        r, J = state[:n], state[n:]
        F, t = np.sin(r), np.cos(r)
        A = 1 + s*t*F**2
        return np.r_[F*(h-F**2)/(3*A), J*h*t/(3*A)]

    sol = solve_ivp(ode, (0, .25), np.r_[r0, np.ones(n)], method="DOP853",
                    rtol=1e-12, atol=1e-14, max_step=.05)
    check(sol.success, "ODE solver")
    r, J = sol.y[:n], sol.y[n:]
    check(np.all((J > 0) & (J**2 <= 9/7)), "Jacobian bounds")
    first = 1-h/np.sin(r0)**2
    transformed = J**2*(1-h[:, None]/np.sin(r)**2)
    residual = np.max(np.abs(first[:, None]-transformed))
    check(residual < 1e-10, "conserved quadratic differential")
    print(f"PASS numerical time/angle error {err:.2e}, flow residual {residual:.2e}")


def ritz(d, m, s, size):
    # Independent calculation in t=cos(r), before radial conjugation.
    # f=(1-t^2)^(m/2) times a polynomial. The energy weight after
    # differentiation is (1-t^2)^(alpha-1). At d=2,m=0 the numerator
    # cancels the apparent singularity and we use Legendre quadrature.
    alpha = m + (d-2)/2
    beta = alpha-1 if alpha > 0 else 0.
    t, w = roots_jacobi(2*size+20, beta, beta)
    u = 1-t**2
    A = 1 + s*t*u
    nu = alpha + .5
    n = np.arange(size)[:, None]
    B = eval_gegenbauer(n, nu, t[None, :])
    Bp = np.zeros_like(B)
    Bp[1:] = 2*nu*eval_gegenbauer(n[:-1], nu+1, t[None, :])
    G = u*Bp-m*t*B
    wm = w*u**(alpha-beta)*A
    we = w*u**(alpha-beta-1)
    M = (B*wm) @ B.T
    K = (G*(we/A)) @ G.T + m*(m+d-2)*(B*(we*A)) @ B.T
    norm = np.sqrt(np.diag(M))
    scale = np.outer(norm, norm)
    return eigh(K/scale, M/scale, eigvals_only=True, subset_by_index=(0, 7))


def spectral_checks():
    errors = []
    for d in (2, 3, 5, 8):
        for m in (0, 1, 4, 12):
            k = m + np.arange(8)
            exact = k*(k+d-1)
            round_values = ritz(d, m, 0., 24)
            v = ritz(d, m, .25, 24)
            w = ritz(d, m, .25, 36)
            errors.append((np.max(abs(round_values-exact)),
                           np.max(abs(v-w)), np.max(abs(w-exact))))
            check(errors[-1][2] <= d*d, "Ritz spectral displacement")
    calibration, refinement, shift = np.max(errors, axis=0)
    check(calibration < 1e-8 and refinement < 1e-8, "Ritz calibration/refinement")
    check(shift > 1e-4, "nontrivial deformation test")
    print("PASS 128 radial eigenvalue diagnostics in original coordinates")
    print(f"     round error {calibration:.2e}, refinement {refinement:.2e}, "
          f"max sampled displacement {shift:.6g}")


def exact_tube():
    t, a, b, w, D = sp.symbols("t a b w D")
    p1, p2 = w-a, w-b
    wp2, wpp = 4*w*(w-1), 4*w-2
    zero(1 - wpp/(2*p1) + wp2/(4*p1**2) + a*(1-a)/p1**2,
         "vertical sectional curvature on the axis")
    zero(1 + ((a*(1-a)*p2 - b*(1-b)*p1)/(b-a)-wp2/4)/(p1*p2),
         "horizontal sectional curvature on the axis")
    zero(D*wpp-2*a*(1-a)*D/p1-D*wp2/(2*p1)-2*D*p1,
         "transverse Hessian Schur complement")
    cubic = t*(t-1)*(t-a)
    dot = sp.diff(cubic, t)
    zero(2*(cubic.subs(t, w)-cubic) - (w-t)*(dot.subs(t, w)+dot) + (w-t)**3,
         "curvature correction on the slice")
    S, y = sp.symbols("S y", positive=True)
    # tan(theta(a)) = S sqrt(a/(1-a)) = y for y=tan(pi r/2)>0.
    aa = y**2/(y**2 + S**2)
    zero(S**2*aa/(1-aa)-y**2, "node choice")
    # The positive substitution avoids ambiguity in symbolic square roots.
    t = y**2/(1+y**2)
    I = 2*(1+y**2)*sp.atan(S*y)/y
    zero(sp.diff(I, S) - 2/(1-t+t*S**2), "axial integral derivative")
    # Longitudinal change of variables: f=a(y)u(v(y)), a=p^(-1/2), v'=p.
    p = sp.Symbol("p", positive=True)
    amp = p**(-sp.Rational(1, 2))
    zero(2*sp.diff(amp, p)*p+amp, "no first derivative after Liouville change")
    # The oscillator eigenvalue and phase normalization.
    z, h = sp.symbols("z h")
    for n in range(9):
        poly = z**n
        op = -h*h*sp.diff(poly, z, 2) + 2*h*z*sp.diff(poly, z) + h*poly
        zero(op.coeff(z, n)-(2*n+1)*h, "oscillator diagonal")
    print("PASS exact tube curvatures, Hessian, tuning and oscillator identities")


def exact_lattice_and_weights():
    from fractions import Fraction as Q
    from itertools import product
    from math import prod

    def det(M):
        # Small exact determinants with determinant-preserving row additions.
        a = [list(row) for row in M]
        sign = 1
        for i in range(len(a)):
            n = next((j for j in range(i, len(a)) if a[j][i]), None)
            if n is None:
                return Q(0)
            if i != n:
                sign = -sign
                a[i], a[n] = a[n], a[i]
            for j in range(i+1, len(a)):
                rat = a[j][i]/a[i][i]
                a[j] = [y-rat*x for x, y in zip(a[i], a[j])]
        return sign*prod(a[i][i] for i in range(len(a)))

    def vand(z):
        return prod(z[j]-z[i] for j in range(len(z)) for i in range(j))

    for d in range(2, 8):
        k = d-1
        # Compare the two geometric normalizations of (36) with pi^k
        # factored out and unit transverse action volume.
        for q in (d, d+5):
            ell = Q(11, 13)
            length = 4*q*ell
            mu = 2**d*(2*ell)
            check(mu/(length*2**k) == Q(1, q), "cluster coefficient")
        # Two rational nodes in each of d disjoint intervals.
        nodes = [[Q(5*i+1, 7), Q(5*i+3, 7)] for i in range(d)]
        z = [pair[0] for pair in nodes]
        Delta = [prod(u-v for v in z if v != u) for u in z]
        check(vand(z)**2 == prod(abs(Di) for Di in Delta), "volume density")
        for i, di in enumerate(Delta):
            check((-1)**(k-i)*di > 0, "ordered metric signs")
            check(vand(z)/abs(di) == vand(z[:i]+z[i+1:]), "missing variable")
        for m in range(d):
            check(sum(t**m/di for t, di in zip(z, Delta)) == int(m == k),
                  "Lagrange interpolation velocity")
        # Signed discrete measures with one shared annihilating polynomial.
        def P(x):
            return x**k+2*x+3
        for singular in (False, True):
            weights = [[P(v), -P(u) if singular else P(u)] for u, v in nodes]
            rows = [[sum(w*x**j for x, w in zip(pair, ws)) for j in range(d)]
                    for pair, ws in zip(nodes, weights)]
            integral = sum(vand([nodes[i][b] for i, b in enumerate(bits)]) *
                           prod(weights[i][b] for i, b in enumerate(bits))
                           for bits in product((0, 1), repeat=d))
            check(integral == det(rows), "product-integral determinant")
            check(integral == 0 if singular else integral > 0,
                  "exact orthogonality or positive Jacobian")
        for q in (d, d+3):
            # Exhaust complete blocks for n1, varying all other coordinates.
            for tail in product(range(3), repeat=k-1):
                j = 2000+sum(tail)
                rem = j-sum(i*n for i, n in enumerate(tail, start=2))
                good = [n for n in range(2*q, 5*q) if (rem-n) % q == 0]
                check(len(good) == 3, "one admissible residue per block")
                n = [good[0], *tail]
                m = (rem-n[0])//q
                phase = q*m + sum(i*(v+Q(1, 2)) for i, v in enumerate(n, start=1))
                check(phase == j+Q(k*(k+1), 4), "half-integer phase shift")
    print("PASS exact interpolation, volume, orthogonality, lattice and phase normalization samples")


def action_diagnostics():
    # Compute (23) and (24) directly from the separated metric. Change
    # v_i=sqrt(beta_i-a_i) sin(theta) resolves each integrable turn.
    t, wt = roots_legendre(80)
    worst, worst_grad = 0., 0.
    for d, q, ell in [(2, 2, .7), (3, 5, 1.1), (4, 6, .45), (6, 8, .8)]:
        k = d-1
        rates = np.arange(1, d)/q
        S = np.tanh(ell)
        tan2 = np.tan(np.pi*rates/2)**2
        nodes = tan2/(S*S + tan2)
        widths = np.diff(np.r_[nodes, 1.])*np.linspace(.03, .15, k)
        roots = nodes+widths
        e = 1.13
        actions, gradients = [], []
        for i in range(d):
            if i < k:
                phi = np.pi*t/2
                z = nodes[i]+widths[i]*np.sin(phi)**2
                dz = np.sqrt(widths[i])*np.cos(phi)*np.pi/2
                I = 2*np.arctan(S*np.sqrt(z/(1-z)))/np.sqrt(z*(1-z))
                other = np.delete(nodes, i)
                Ai = np.abs(np.prod(z[:, None]-other[None, :], axis=1))
                measure = wt*dz*I/(np.pi*rates[i]*np.sqrt(Ai))
            else:
                z = np.cosh(ell*t)**2
                measure = wt*ell/np.sqrt(np.prod(z[:, None]-nodes, axis=1))
            eta = (-1)**(k-i)
            factors = z[:, None]-roots[None, :]
            if i < k:
                # Evaluate the vanishing factor before subtractive cancellation.
                factors[:, i] = -widths[i]*np.cos(phi)**2
            Q = eta*e*np.prod(factors, axis=1)
            check(Q.min() > 0, "allowed action integrand")
            actions.append(measure @ np.sqrt(Q))
            gradients.append([eta*.5*(measure @ (z**j/np.sqrt(Q))) for j in range(d)])
        w = np.r_[rates, 1.]
        actual = w @ np.array(gradients)
        expected = np.r_[np.zeros(k), ell/np.sqrt(e)]
        worst = max(worst, abs(w@actions - 2*ell*np.sqrt(e)))
        worst_grad = max(worst_grad, np.max(abs(actual-expected)))
        sign = np.linalg.slogdet(gradients)[0]
        check(sign == (-1)**(k*(k+1)//2), "nonzero action Jacobian sign")
    check(worst < 1e-11 and worst_grad < 5e-10, "action and derivative integrals")
    print(f"PASS action quadrature, residual {worst:.2e}, derivative {worst_grad:.2e}")


def tube_flights():
    """Integrate Hamilton's equations directly between wall patches.

    Coordinates are signed v_i and b for position, but the conjugate
    momenta are for x_i and y in (18). No translation in angles is used.
    """
    maxdefect = 0.
    for d, q, ell in [(2, 3, .83), (3, 3, .6), (4, 5, .7)]:
        k = d-1
        S = np.tanh(ell)
        rates = np.arange(1, d)/q
        tan2 = np.tan(np.pi*rates/2)**2
        nodes = tan2/(S**2+tan2)
        deltas = np.diff(np.r_[nodes, 1.])*np.linspace(.002, .006, k)
        roots = nodes+deltas
        signs = (-1)**np.arange(d-1, -1, -1)
        ident = np.eye(d)

        def geo(b, v):
            t = nodes+v*v
            w = np.cosh(b)**2
            z = np.r_[t, w]
            diffs = z[:, None]-z[None, :]+ident
            G = signs*np.prod(diffs, axis=1)
            I = 2*np.arctan(S*np.sqrt(t/(1-t)))/np.sqrt(t*(1-t))
            factors = t[:, None]-nodes[None, :]
            np.fill_diagonal(factors, 1.)
            Ai = np.prod(factors, axis=1)
            dx = I/(np.pi*rates*np.sqrt(abs(Ai)))
            dy = 1/np.sqrt(np.prod(w-nodes))
            dz = np.r_[2*v/dx, np.sinh(2*b)/dy]
            return G, dx, dy, dz, 1/diffs-ident

        def ode(b, state):
            v = state[:k]
            xi = state[k:k+d]
            G, dx, dy, dz, inv = geo(b, v)
            dt_db = dy*G[-1]/xi[-1]
            speed_terms = xi**2/G
            dxi_dt = .5*dz*np.sum(inv*(speed_terms[:, None]+speed_terms[None, :]), axis=1)
            return dt_db*np.r_[xi[:k]/(G[:k]*dx), dxi_dt, 1.]

        b = -ell
        v = np.sqrt(deltas)*np.linspace(.2, .57, k)
        z = np.r_[nodes+v*v, np.cosh(b)**2]
        xi = np.sqrt(signs*np.prod(z[:, None]-roots[None, :], axis=1))
        initial = np.r_[v, xi, 0.]
        state = initial.copy()
        for flight in range(1, 2*q+1):
            sol = solve_ivp(ode, (b, -b), state, method="DOP853",
                            atol=2e-13, rtol=2e-12)
            check(sol.success, "flight integration")
            state = sol.y[:, -1].copy()
            b = -b
            state[k+d-1] *= -1
            G = geo(b, state[:k])[0]
            speed_defect = abs(np.sum(state[k:k+d]**2/G)-1)
            maxdefect = max(maxdefect, speed_defect)
            if flight < 2*q and flight % 2 == 0:
                check(np.linalg.norm(initial[:-1]-state[:-1]) > 1e-4, "premature return")
        maxdefect = max(maxdefect, abs(state[-1]-4*q*ell),
                        np.max(abs(initial[:-1]-state[:-1])))
    check(maxdefect < 1e-8, "direct Hamiltonian diagnostics")
    print(f"PASS direct wall-to-wall returns and lengths in d=2,3,4, error {maxdefect:.2e}")


def separated_ritz():
    """Recover simultaneous separated modes on an auxiliary 2D rectangle.

    Work directly in the variables v and b from section 9. This diagnostic
    concerns the pair of one-dimensional equations, not the smoothed ball.
    In d=q=2, e/h^2 = Lambda, and the separation constant is Lambda*beta.
    """
    from scipy.linalg import cholesky, solve_triangular
    from scipy.special import eval_legendre
    from scipy.optimize import brentq

    ell, q = np.arctanh(.6), 2
    S = np.tanh(ell)
    a = 1/(1+S*S)

    def pencil(dim, vertical, neumann=False):
        t, wt = roots_legendre(2*dim+8)
        deg = np.arange(dim+2)
        P = eval_legendre(deg[:, None], t[None, :])
        U = P[:-2]-P[2:]
        derivative = -(2*deg[:dim, None]+3)*P[1:-1]
        if neumann:
            # H^1 on the full interval requires both endpoint degrees of freedom.
            U = np.vstack([P[:2], U[:-2]])
            derivative = np.vstack([np.zeros_like(t), np.ones_like(t), derivative[:-2]])
        if vertical:
            z = np.cosh(ell*t)**2
            J = ell/np.sqrt(z-a)
            sign = -1
        else:
            radius = .49
            z = a+(radius*t)**2
            I = 2*np.arctan(S*np.sqrt(z/(1-z)))/np.sqrt(z*(1-z))
            J = radius*q*I/np.pi
            sign = 1
        M = (U*(wt*J)) @ U.T
        A = (derivative*(wt/J)) @ derivative.T
        V = sign*(U*(wt*J*z)) @ U.T
        W = solve_triangular(cholesky(M, lower=True), np.eye(dim), lower=True)
        return W@A@W.T, W@V@W.T

    def level(pencil, energy, index):
        ka, va = pencil
        return eigh(ka+energy*va, eigvals_only=True, subset_by_index=(index, index),
                    check_finite=False)[0]

    def sample(dim):
        X = pencil(dim, False)
        out = []
        defects = []
        inner_products = []
        nodes, weights = roots_legendre(100)
        for neumann in (False, True):
            Y = pencil(dim, True, neumann)
            previous = None
            for j, n in ((48, 0), (48, 2), (80, 2), (80, 4)):
                R = np.pi*(j+.5)/(2*q*ell)
                m = (j-n)//q
                index = m if neumann else m-1
                def secular(delta):
                    energy = R*R+delta
                    return level(X, energy, n)+level(Y, energy, index)
                shift = brentq(secular, -10., 10., xtol=1e-8)
                energy = R*R+shift
                beta = level(X, energy, n)/energy
                check(a < beta < a+.49**2, "two interior turns on auxiliary box")
                # Reintegrate both actions at the spectral solution.
                phi = np.pi*nodes/2
                T = a + (beta-a)*np.sin(phi)**2
                I = 2*np.arctan(S*np.sqrt(T/(1-T)))/np.sqrt(T*(1-T))
                Jx = q*(beta-a)/2*np.dot(weights, np.cos(phi)**2*I)
                W = np.cosh(ell*nodes)**2
                Jy = ell*np.dot(weights, np.sqrt((W-beta)/(W-a)))
                targets = np.pi*np.array([n+.5, m])
                defects.append(R*np.max(abs(np.sqrt(energy)*np.array([Jx, Jy])-targets)))
                # Product inner product for volume density W-T, with the
                # matrices in the same mass-orthonormal coordinates.
                vecs = [eigh(A+energy*V, subset_by_index=(l, l))[1][:, 0]
                        for (A, V), l in [(X, n), (Y, index)]]
                if previous is not None and previous[0] == j:
                    x, y = vecs
                    x0, y0 = previous[1]
                    ip = -(x0 @ x)*(y0 @ Y[1] @ y) - (x0 @ X[1] @ x)*(y0 @ y)
                    inner_products.append(abs(ip))
                previous = (j, vecs)
                out.append(shift)
        return np.array(out), max(defects), max(inner_products)

    coarse, _, _ = sample(96)
    fine, defect, overlap = sample(128)
    check(max(abs(fine)) < 2., "sampled squared-frequency displacement")
    check(defect < 2., "sampled action error divided by h^2")
    check(overlap < 1e-8, "sampled product orthogonality")
    error = np.max(abs(coarse-fine))
    check(error < 1e-5, "separated Ritz refinement")
    print(f"PASS eight coupled rectangular modes, both wall conditions, refinement {error:.2e}")
    print(f"     max action error / h^2 {defect:.6g}, product inner product {overlap:.2e}")


if __name__ == "__main__":
    exact_geometry()
    exact_profiles()
    exact_form_change()
    exact_counts()
    gap_checks()
    dynamics_and_flow()
    spectral_checks()
    exact_tube()
    exact_lattice_and_weights()
    action_diagnostics()
    tube_flights()
    separated_ritz()
    print("PASS all checks. The theorems and limiting arguments are analytic.")
