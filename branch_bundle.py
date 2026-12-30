#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
branch_bundle.py  --  Elementary 'skeleton' bundle for the branches of
the inverse of  s = x*cot(pi/x).

Contents
  (1) symbolic expansion of  Delta_0(s) = x_0(s) - sqrt(pi*(s+pi/3))
  (2) symbolic derivation of the optimal shift  alpha_k = 2/(pi*k^2)
      for the hyperbolic bundle  E_k(s) = 1/k - 1/(pi*k^3*(s+alpha_k))
  (3) two-point global elementary bridges  G_k(s)  (k=0,1,2,3)
  (4) unified parametric meta-formula  F(s;k)  (Mobius image of the parabola)
  (5) max relative error over s in [0, +inf) for k=0,1,2,3
  (6) two-panel figure branch_bundle.png

See BRANCH_BUNDLE.md for the full derivation.
"""

import sympy as sp
from fractions import Fraction
from mpmath import (mp, mpf, mpc, pi, sqrt, cot, csc, tan, findroot)
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

mp.dps = 40

# ======================================================================
#  exact rational series machinery (fast Lagrange reversion)
# ======================================================================
def binom_minus_half(m):
    num, den = 1, 1
    for k in range(m):
        num *= -(2 * k + 1)
        den *= 2 * (k + 1)
    return Fraction(num, den)


def mul_frac(A, B, N):
    C = [Fraction(0)] * (N + 1)
    for i in range(N + 1):
        if A[i]:
            for j in range(N + 1 - i):
                if B[j]:
                    C[i + j] += A[i] * B[j]
    return C


def _power_step(cur, f, n):
    new = [Fraction(0)] * (n + 1)
    for i in range(1, n + 1):
        if cur[i]:
            for j in range(1, n - i + 1):
                if j < len(f) and f[j]:
                    new[i + j] += cur[i] * f[j]
    return new


def coeff_pow_frac(f, k, n):
    cur = [Fraction(0)] * (n + 1)
    for j in range(1, n + 1):
        if j < len(f):
            cur[j] = f[j]
    for _ in range(2, k + 1):
        cur = _power_step(cur, f, n)
    return cur[n]


def revert_frac(a, N):
    a1 = a[0]
    b = [Fraction(1, 1) / a1]
    f = [None, b[0]]
    for n in range(2, N + 1):
        tot = Fraction(0)
        for kk in range(2, n + 1):
            ak = a[kk - 1] if kk - 1 < len(a) else Fraction(0)
            if ak:
                tot += ak * coeff_pow_frac(f, kk, n)
        bn = -tot / a1
        b.append(bn)
        f.append(bn)
    return b


def series_binom_minus_half_frac(R, N):
    S = [Fraction(0)] * (N + 1)
    cur = [Fraction(0)] * (N + 1)
    cur[0] = Fraction(1)
    Rp1 = [Fraction(0)] * (N + 1)
    for j in range(1, N + 1):
        if j - 1 < len(R):
            Rp1[j] = R[j - 1]
    for m in range(N + 1):
        c = binom_minus_half(m)
        if c:
            for j in range(N + 1):
                S[j] += c * cur[j]
        if m < N:
            cur = mul_frac(cur, Rp1, N)
    return S


def compute_pn(N=10):
    """rational core p_n:  x(s)=sqrt(pi*s)*(1 + sum p_n*(pi/s)^n)."""
    z = sp.symbols('z')
    ztan = sp.expand(sp.series(z * sp.tan(z), z, 0, 2 * N + 1).removeO())
    a = []
    for n in range(1, N + 1):
        rn = sp.Rational(sp.simplify(ztan.coeff(z, 2 * n)))
        a.append(Fraction(rn.p, rn.q))
    b = revert_frac(a, N)
    S = series_binom_minus_half_frac(b[1:], N)
    return [S[n] for n in range(1, N + 1)]


# ======================================================================
#  mpmath: f and derivatives
# ======================================================================
def f_mp(z):
    return z * mp.cot(mp.pi / z)


def fp_mp(z):
    return mp.cot(mp.pi / z) + (mp.pi / z) * mp.csc(mp.pi / z) ** 2


# ======================================================================
#  (1) Delta_0 expansion
# ======================================================================
def delta0_expansion(p, Nterms=6):
    """Delta_0(s) = sqrt(pi)*sum_{n} [p_n pi^n - C(1/2,n)(pi/3)^n] s^{1/2-n}."""
    s = sp.symbols('s', positive=True)
    p0 = sp.Integer(1)
    expr = sp.Integer(0)
    terms = []
    for n in range(Nterms + 1):
        pn = p0 if n == 0 else sp.Rational(p[n - 1].numerator, p[n - 1].denominator)
        cn = sp.binomial(sp.Rational(1, 2), n)
        coeff = sp.sqrt(sp.pi) * (pn * sp.pi ** n - cn * (sp.pi / 3) ** n)
        if sp.simplify(coeff) == 0:
            continue
        terms.append((sp.Rational(1, 2) - n, sp.simplify(coeff)))
    return terms


# ======================================================================
#  (2) optimal shift alpha_k
# ======================================================================
def derive_alpha_k():
    k, s = sp.symbols('k s', positive=True)
    # exact first two coefficients of the pole branch x_k(s)=1/k+sum d_n s^-n
    d1 = -sp.Rational(1) / (sp.pi * k ** 3)
    d2 = sp.Rational(2) / (sp.pi ** 2 * k ** 5)
    alpha = sp.symbols('alpha', positive=True)
    # E_k(s) = 1/k - 1/(pi*k^3*(s+alpha)) expanded in 1/s
    E_series = sp.series(sp.Rational(1) / k - sp.Rational(1) / (sp.pi * k ** 3 * (s + alpha)),
                         s, sp.oo, 3).removeO()
    coeff_s2 = sp.expand(E_series).coeff(1 / s ** 2)   # coefficient of s^-2 in E_k
    # demand E_k matches x_k to O(s^-3):  coeff of s^-2 must equal d2
    alpha_sol = sp.solve(sp.Eq(coeff_s2, d2), alpha)[0]
    return d1, d2, alpha_sol


# ======================================================================
#  (3) global two-point bridges
# ======================================================================
def solve_G0():
    """G_0^2 = pi*s + pi^2/3 + A/(s+B) with G_0(0)=2, G_0'(0)=2/pi."""
    s = sp.symbols('s', positive=True)
    A, B = sp.symbols('A B', positive=True)
    G2 = sp.pi * s + sp.pi ** 2 / 3 + A / (s + B)
    cond1 = sp.Eq(G2.subs(s, 0), 4)               # G0(0)^2 = 4
    cond2 = sp.Eq(sp.diff(G2, s).subs(s, 0), sp.Rational(8) / sp.pi)  # 2*G0*G0' = 8/pi
    sol = sp.solve([cond1, cond2], [A, B], dict=True)[0]
    return sp.simplify(sol[A]), sp.simplify(sol[B])


def solve_Gk(k):
    """Rational two-point bridge G_k(s)=1/k + (a s+b)/(s^2+c s+d)."""
    s = sp.symbols('s', positive=True)
    a, b, c, d = sp.symbols('a b c d')
    # data
    x0 = sp.Rational(2, 2 * k + 1)               # x_k(0)
    m0 = sp.Rational(2) / (sp.pi * (2 * k + 1))  # x_k'(0)
    d1 = -sp.Rational(1) / (sp.pi * k ** 3)
    d2 = sp.Rational(2) / (sp.pi ** 2 * k ** 5)
    G = sp.Rational(1) / k + (a * s + b) / (s ** 2 + c * s + d)
    eq1 = sp.Eq(a, d1)                          # s^-1 asymptotics
    eq2 = sp.Eq(b - a * c, d2)                  # s^-2 asymptotics
    eq3 = sp.Eq(G.subs(s, 0), x0)               # value at 0
    eq4 = sp.Eq(sp.diff(G, s).subs(s, 0), m0)   # slope at 0
    sol = sp.solve([eq1, eq2, eq3, eq4], [a, b, c, d], dict=True)[0]
    return (sp.simplify(sol[a]), sp.simplify(sol[b]),
            sp.simplify(sol[c]), sp.simplify(sol[d]))


# ======================================================================
#  numeric evaluation of the bridges
# ======================================================================
def to_mp(expr):
    return mp.mpf(str(sp.N(expr, mp.dps + 5)))


def G0_mp(s, A0, B0):
    return mp.sqrt(mp.pi * s + mp.pi ** 2 / 3 + A0 / (s + B0))


def Gk_mp(s, a, b, c, d, k):
    return mp.mpf(1) / k + (a * s + b) / (s ** 2 + c * s + d)


def F_meta(s, k):
    """Unified Mobius-transformed-parabola skeleton (k>=0 integer)."""
    if k == 0:
        return mp.sqrt(mp.pi * (s + mp.pi / 3))
    R = mp.mpf(1) / (mp.pi * k * k)
    P = R - mp.pi / 3
    Q = s + 2 * R
    disc = Q * Q - 4 * P * R
    y = (Q - mp.sqrt(disc)) / (2 * P)
    return (1 - y) / k


def exact_xk_via_parametric(k, xvals):
    """Given branch samples x, return (s, x) with s=f(x). k unused, kept for API."""
    return [f_mp(x) for x in xvals]


# ======================================================================
#  max relative error over s in [0, +inf)
# ======================================================================
def sample_x_clustered(a, b, n1=3000, n2=3000, edge_eps=None):
    """dense samples clustered near both endpoints a,b (a<b)."""
    if edge_eps is None:
        edge_eps = (b - a) * 1e-8
    lo = np.linspace(a + edge_eps, a + (b - a) * 0.2, n1)
    hi = np.linspace(b - (b - a) * 0.2, b - edge_eps, n1)
    mid = np.linspace(a + (b - a) * 0.2, b - (b - a) * 0.2, n2)
    return np.concatenate([lo, mid, hi])


def max_rel_err_k(k, Gfun, n=6000):
    if k == 0:
        a, b = mp.mpf('2.0'), mp.mpf('1e4')
    else:
        a, b = mp.mpf(2) / mp.mpf(2 * k + 1), mp.mpf(1) / mp.mpf(k)
    xs = sample_x_clustered(float(a), float(b), n1=n // 3, n2=n // 3)
    best = mp.mpf(0)
    best_s = mp.mpf(0)
    for xf in xs:
        x = mp.mpf(xf)
        s = f_mp(x)
        g = Gfun(s)
        rel = abs(g - x) / x
        if rel > best:
            best = rel
            best_s = s
    return best, best_s


# ======================================================================
#  main
# ======================================================================
def main():
    N = 10
    p = compute_pn(N)

    print("=" * 78)
    print("(1) Expansion of  Delta_0(s) = x_0(s) - sqrt(pi*(s + pi/3))")
    print("=" * 78)
    terms = delta0_expansion(p, Nterms=6)
    print("  Delta_0(s) =")
    for pw, coeff in terms:
        print("      %s * s^(%s)" % (coeff, pw))
    print("  At s = 0+:  Delta_0(0) = 2 - pi/sqrt(3) =",
          mp.nstr(mp.mpf(2) - mp.pi / mp.sqrt(3), 8))

    print()
    print("=" * 78)
    print("(2) Optimal shift alpha_k for the hyperbolic bundle")
    print("=" * 78)
    d1, d2, alpha_k = derive_alpha_k()
    print("  pole-branch coefficients: d_1 =", d1, "   d_2 =", d2)
    print("  E_k(s) = 1/k - 1/(pi*k^3*(s+alpha_k)) matches x_k(s) to O(s^-3)")
    print("  if  alpha_k =", sp.simplify(alpha_k))

    print()
    print("=" * 78)
    print("(3) Global two-point bridges")
    print("=" * 78)
    A0, B0 = solve_G0()
    print("  G_0(s) = sqrt( pi*s + pi^2/3 + A0/(s+B0) )")
    print("    A0 =", sp.simplify(A0))
    print("    B0 =", sp.simplify(B0))
    A0n = to_mp(A0)
    B0n = to_mp(B0)
    print("    (A0, B0) ~= (%.8f, %.8f)" % (float(A0n), float(B0n)))

    Gk_coeffs = {}
    for k in (1, 2, 3):
        a, b, c, d = solve_Gk(k)
        Gk_coeffs[k] = (a, b, c, d)
        print("\n  G_%d(s) = 1/%d + (a s + b)/(s^2 + c s + d)" % (k, k))
        print("    a =", a)
        print("    b =", b)
        print("    c =", c)
        print("    d =", d)

    print()
    print("=" * 78)
    print("(4) Unified meta-formula  F(s;k)  (Mobius image of the parabola)")
    print("=" * 78)
    print("  For k>=1:  F(s;k) = (1 - y)/k,  y = (Q - sqrt(Q^2-4PR))/(2P),")
    print("      P = 1/(pi*k^2) - pi/3,  Q = s + 2/(pi*k^2),  R = 1/(pi*k^2).")
    print("  For k=0:   F(s;0) = sqrt(pi*(s+pi/3)).")
    # quick check: F(0;k) vs x_k(0)
    for k in (1, 2, 3):
        F0 = F_meta(mp.mpf(0), k)
        x0 = mp.mpf(2) / mp.mpf(2 * k + 1)
        print("    k=%d: F(0;k)=%.8f  vs  x_k(0)=%s" % (k, float(F0), mp.nstr(x0, 8)))

    print()
    print("=" * 78)
    print("(5) Max relative error over s in [0,+inf)  [%]")
    print("=" * 78)
    print("  %-4s | %-14s | %-14s" % ("k", "max rel err %", "at s~"))
    print("  " + "-" * 40)
    # k = 0
    best0, bests0 = max_rel_err_k(0, lambda s: G0_mp(s, A0n, B0n))
    print("  %-4s | %14.6f | %14.4f" % (0, float(best0) * 100, float(bests0)))
    for k in (1, 2, 3):
        a, b, c, d = Gk_coeffs[k]
        an, bn, cn, dn = to_mp(a), to_mp(b), to_mp(c), to_mp(d)
        best, bests = max_rel_err_k(k, lambda s, an=an, bn=bn, cn=cn, dn=dn, k=k:
                                    Gk_mp(s, an, bn, cn, dn, k))
        print("  %-4s | %14.6f | %14.4f" % (k, float(best) * 100, float(bests)))

    # figure
    plot_bundle(A0n, B0n, Gk_coeffs)
    print("\n  Saved plot -> branch_bundle.png")


# ======================================================================
#  plotting
# ======================================================================
def f_np(x):
    return x / np.tan(np.pi / x)


def plot_bundle(A0n, B0n, Gk_coeffs):
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(15, 6))

    # ---- left: exact branches + elementary bundle ----
    pos = [(2.0, 8.0), (2 / 3, 1.0), (2 / 5, 0.5), (2 / 7, 1 / 3)]
    cols = plt.cm.viridis(np.linspace(0, 0.8, 4))
    labs = ['k=0', 'k=1', 'k=2', 'k=3']
    for (a, b), lab, col in zip(pos, labs, cols):
        xs = np.linspace(a + 1e-3, b - 1e-3, 1200)
        axL.plot(f_np(xs), xs, lw=1.6, color=col, label=lab + ' exact')
    # negative-s branches
    neg = [(1.0, 2.0), (0.5, 2 / 3)]
    nlab = ['k=-1', 'k=-2']
    for (a, b), lab in zip(neg, nlab):
        xs = np.linspace(a + 1e-3, b - 1e-3, 1200)
        axL.plot(f_np(xs), xs, lw=1.2, color='0.5', alpha=0.7, label=lab + ' exact')

    # elementary bundle G_k (dashed)
    sgrid = np.linspace(0.0, 18.0, 400)
    g0 = [float(G0_mp(mp.mpf(sv), A0n, B0n)) for sv in sgrid]
    axL.plot(sgrid, g0, '--', lw=1.6, color=cols[0], label='G_0')
    for k, col in zip((1, 2, 3), cols[1:]):
        a, b, c, d = Gk_coeffs[k]
        an, bn, cn, dn = to_mp(a), to_mp(b), to_mp(c), to_mp(d)
        gk = [float(Gk_mp(mp.mpf(sv), an, bn, cn, dn, k)) for sv in sgrid]
        axL.plot(sgrid, gk, '--', lw=1.4, color=col, label='G_%d' % k)

    axL.set_xlim(-12, 20)
    axL.set_ylim(0, 5)
    axL.set_xlabel('s')
    axL.set_ylabel('x(s)')
    axL.set_title('Exact branches (solid) and elementary bundle G_k (dashed)')
    axL.grid(alpha=0.3)
    axL.legend(loc='upper left', fontsize=7)

    # ---- right: relative error (%) for the main branch ----
    # parametric sampling x in [2, 18] -> s = f(x) in [0, ~100], monotone
    xR = np.linspace(2.0 + 1e-6, 18.0, 4000)
    sR = []
    err_sqrt_pi = []
    err_envelope = []
    err_G0 = []
    for xf in xR:
        x = mp.mpf(xf)
        s = f_mp(x)
        if s > mp.mpf('100'):
            break
        e1 = abs(mp.sqrt(mp.pi * s) - x) / x
        e2 = abs(mp.sqrt(mp.pi * (s + mp.pi / 3)) - x) / x
        e3 = abs(G0_mp(s, A0n, B0n) - x) / x
        sR.append(float(s))
        err_sqrt_pi.append(float(e1) * 100)
        err_envelope.append(float(e2) * 100)
        err_G0.append(float(e3) * 100)
    axR.semilogy(sR, err_sqrt_pi, label=r'$\sqrt{\pi s}$')
    axR.semilogy(sR, err_envelope, label=r'$\sqrt{\pi(s+\pi/3)}$')
    axR.semilogy(sR, err_G0, label=r'$G_0(s)$')
    axR.set_xlabel('s')
    axR.set_ylabel('relative error (%)')
    axR.set_title('Main branch k=0: relative error')
    axR.grid(alpha=0.3, which='both')
    axR.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig('branch_bundle.png', dpi=150)


if __name__ == "__main__":
    main()
