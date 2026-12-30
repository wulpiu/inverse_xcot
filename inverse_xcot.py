#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Inverse of the transcendental function   s = x * cot(pi/x).

See MATH_DERIVATION.md for the full analytic derivation.

  (A) Lagrange--Buermann inversion for |s| -> infinity  (main branch x -> +infinity)
        x(s) = sqrt(pi*s) * ( 1 + sum_{n>=1} c_n s^{-n} ),   c_n = p_n * pi^n
  (B) Lagrange inversion near an arbitrary pole x = 1/k
        x(s) = 1/k + sum_{n>=1} d_n s^{-n}
  (C) Pade approximants [M/M] for the normalized function  D(v)=sqrt(v/pi)*x(1/v),
        v = pi/s  (rational coefficients)
  (D) Cauchy contour-integral representation (argument principle) via mpmath
        x(s) = (1/(2*pi*i)) * oint  z*f'(z)/(f(z)-s) dz
  (E) Newton and Halley iteration for cross-checking
  (F) residual table and branch plot (branches.png)
"""

import sympy as sp
from fractions import Fraction
from mpmath import (mp, mpf, mpc, pi, sqrt, cot, csc, tan, exp, j,
                    findroot, diff)
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

mp.dps = 50


# ======================================================================
#  exact rational series machinery (fast, for the large-s reversion)
# ======================================================================
def binom_minus_half(m):
    """(-1/2 choose m) = (-1)^m (2m-1)!! / (2^m m!)  as an exact Fraction."""
    num = 1
    den = 1
    for k in range(m):
        num *= -(2 * k + 1)
        den *= 2 * (k + 1)
    return Fraction(num, den)


def mul_series_frac(A, B, N):
    C = [Fraction(0)] * (N + 1)
    for i in range(N + 1):
        if A[i] == 0:
            continue
        for j in range(N + 1 - i):
            if B[j] == 0:
                continue
            C[i + j] += A[i] * B[j]
    return C


def coeff_power_frac(f, k, n):
    """coefficient of x^n in F^k, F = sum_{j>=1} f[j] x^j (f[1..n-1] known)."""
    cur = [Fraction(0)] * (n + 1)
    for jj in range(1, n + 1):
        if jj < len(f):
            cur[jj] = f[jj]
    for _ in range(2, k + 1):
        cur = _power_step(cur, f, n)
    return cur[n]


def _power_step(cur, f, n):
    new = [Fraction(0)] * (n + 1)
    for i in range(1, n + 1):
        if cur[i] == 0:
            continue
        for jj in range(1, n - i + 1):
            if jj < len(f) and f[jj] != 0:
                new[i + jj] += cur[i] * f[jj]
    return new


def revert_frac(a, N):
    """Invert  y = a1 x + a2 x^2 + ...  (a1 != 0),  a = [a1, a2, ..., aN].
    Returns b = [b1, ..., bN] with x = b1 y + ... + bN y^N."""
    a1 = a[0]
    b = [Fraction(1, 1) / a1]
    f = [None, b[0]]
    for n in range(2, N + 1):
        total = Fraction(0)
        for kk in range(2, n + 1):
            ak = a[kk - 1] if kk - 1 < len(a) else Fraction(0)
            if ak == 0:
                continue
            total += ak * coeff_power_frac(f, kk, n)
        bn = -total / a1
        b.append(bn)
        f.append(bn)
    return b


def series_binomial_minus_half_frac(R, N):
    """S = (1 + sum_{j>=1} R[j-1] x^j)^(-1/2)  up to x^N, returns S[0..N]."""
    S = [Fraction(0)] * (N + 1)
    cur = [Fraction(0)] * (N + 1)   # R^m
    cur[0] = Fraction(1)
    Rp1 = [Fraction(0)] * (N + 1)   # R^1
    for jj in range(1, N + 1):
        if jj - 1 < len(R):
            Rp1[jj] = R[jj - 1]
    for m in range(N + 1):
        c = binom_minus_half(m)
        if c != 0:
            for jj in range(N + 1):
                S[jj] += c * cur[jj]
        if m < N:
            cur = mul_series_frac(cur, Rp1, N)
    return S


def F_to_sp(fr):
    return sp.Rational(fr.numerator, fr.denominator)


# ======================================================================
#  (A) large-|s| Lagrange series
# ======================================================================
def lagrange_large_s(N=10):
    """Returns dict with:
       c      : exact sympy list,  x(s) = sqrt(pi*s)*(1 + sum c_n s^-n), c_n=p_n pi^n
       p      : exact Fraction list p_n (rational core)
       Y      : sympy series  Y(mu)=z^2 = mu + b2 mu^2 + ...,  mu = pi/s
       P      : sympy series  P(mu) = (Y/mu)^(-1/2) = 1 + p1 mu + ...
    """
    z = sp.symbols('z')
    mu = sp.symbols('mu')
    ztan = sp.expand(sp.series(z * sp.tan(z), z, 0, 2 * N + 1).removeO())

    a = []
    for n in range(1, N + 1):
        rn = sp.Rational(sp.simplify(ztan.coeff(z, 2 * n)))
        a.append(Fraction(rn.p, rn.q))

    b = revert_frac(a, N)                 # b_n, b_1 = 1
    R = b[1:]                             # R_j = b_{j+1}, j = 1..N-1
    S = series_binomial_minus_half_frac(R, N)   # p_n = S[n]

    p = [S[n] for n in range(1, N + 1)]
    c = [F_to_sp(p[n - 1]) * sp.pi ** n for n in range(1, N + 1)]
    Y = sp.Add(*[F_to_sp(b[n - 1]) * mu ** n for n in range(1, N + 1)])
    P = sp.Add(*[F_to_sp(S[n]) * mu ** n for n in range(N + 1)])
    return {'c': c, 'p': p, 'Y': Y, 'P': P}


# ======================================================================
#  (B) series near a pole x = 1/k   (symbolic k)
# ======================================================================
def coeff_power_sym(f, k, n):
    cur = [sp.Integer(0)] * (n + 1)
    for jj in range(1, n + 1):
        if jj < len(f):
            cur[jj] = f[jj]
    for _ in range(2, k + 1):
        new = [sp.Integer(0)] * (n + 1)
        for i in range(1, n + 1):
            if cur[i] == 0:
                continue
            for jj in range(1, n - i + 1):
                if jj < len(f) and f[jj] != 0:
                    new[i + jj] += cur[i] * f[jj]
        cur = new
    return cur[n]


def revert_sym(a, rho, N):
    a1 = a[0]
    b = [None] * (N + 1)
    b[1] = sp.cancel(1 / a1)
    f = [None, b[1]]
    for n in range(2, N + 1):
        total = sp.Integer(0)
        for kk in range(2, n + 1):
            ak = a[kk - 1]
            if ak == 0:
                continue
            total += ak * coeff_power_sym(f, kk, n)
        b[n] = sp.cancel(-total / a1)
        f.append(b[n])
    return sp.Add(*[b[n] * rho ** n for n in range(1, N + 1)])


def series_reciprocal_sym(E, rho, N):
    """1/(1+E) up to rho^N, E starts at O(rho)."""
    e = [sp.expand(E).coeff(rho, j) for j in range(1, N + 1)]
    w = [None] * (N + 1)
    w[0] = sp.Integer(1)
    for n in range(1, N + 1):
        w[n] = -sp.expand(sum(e[j - 1] * w[n - j] for j in range(1, n + 1)))
    return sp.Add(*[w[n] * rho ** n for n in range(N + 1)])


def lagrange_pole(k, N=10):
    """Return list d_n (sympy in k) with  x(s) = 1/k + sum_{n=1}^N d_n s^-n."""
    eta = sp.symbols('eta')
    rho = sp.symbols('rho')
    zs = sp.symbols('zs')

    tan_series = sp.tan(zs).series(zs, 0, 2 * N + 1).removeO()
    # 1/f = y*tan(pi*y), y = 1/x = k + eta  =>  g(eta) = (k+eta)*tan(pi*eta)
    G = sp.expand(sp.series((k + eta) * tan_series.subs(zs, sp.pi * eta),
                            eta, 0, N + 1).removeO())
    a = [sp.cancel(sp.expand(G).coeff(eta, n)) for n in range(1, N + 1)]
    F = revert_sym(a, rho, N)                     # eta = F(rho)
    W = series_reciprocal_sym(sp.expand(F / k), rho, N)   # 1/(1+eta/k)
    d = [sp.cancel(sp.expand(W).coeff(rho, n) / k) for n in range(1, N + 1)]
    return d


# ======================================================================
#  (C) Pade [M/N]
# ======================================================================
def pade_coeffs(c, M, Nden=None):
    if Nden is None:
        Nden = M
    q = sp.symbols('q1:%d' % (Nden + 1))
    qlist = list(q)
    eqs = []
    for k in range(M + 1, M + Nden + 1):
        lhs = c[k]
        for jn in range(1, Nden + 1):
            if k - jn >= 0:
                lhs += qlist[jn - 1] * c[k - jn]
        eqs.append(lhs)
    sol = sp.solve(eqs, qlist, dict=True)[0]
    Q = [sp.Integer(1)] + [sp.simplify(sol[qlist[jn - 1]]) for jn in range(1, Nden + 1)]
    P = []
    for i in range(M + 1):
        val = 0
        for jn in range(min(i, Nden) + 1):
            val += Q[jn] * c[i - jn]
        P.append(sp.simplify(val))
    return P, Q


# ======================================================================
#  mpmath: f, f', f''
# ======================================================================
def f_mp(z):
    return z * mp.cot(mp.pi / z)


def fp_mp(z):
    return mp.cot(mp.pi / z) + (mp.pi / z) * mp.csc(mp.pi / z) ** 2


def fpp_mp(z):
    u = mp.pi / z
    return (2 * u ** 3 / mp.pi) * mp.csc(u) ** 2 * mp.cot(u)


# ======================================================================
#  numeric evaluation helpers
# ======================================================================
def to_mp(expr):
    return mp.mpf(str(sp.N(expr, mp.dps + 10)))


def lagrange_val(s, p_mp, N):
    v = mp.pi / s
    acc = mp.mpf(1)
    for n in range(1, N + 1):
        acc += p_mp[n - 1] * v ** n
    return mp.sqrt(mp.pi * s) * acc


def pade_val(s, P_mp, Q_mp, M):
    v = mp.pi / s
    num = sum(P_mp[i] * v ** i for i in range(M + 1))
    den = sum(Q_mp[i] * v ** i for i in range(M + 1))
    return mp.sqrt(mp.pi * s) * num / den


def newton_solve(s, x0, tol=None, maxit=100):
    if tol is None:
        tol = mp.mpf('1e-45')
    x = x0
    for i in range(maxit):
        fx = f_mp(x) - s
        xn = x - fx / fp_mp(x)
        if abs(xn - x) <= tol * max(1, abs(x)):
            return xn, i + 1
        x = xn
    return x, maxit


def halley_solve(s, x0, tol=None, maxit=100):
    if tol is None:
        tol = mp.mpf('1e-45')
    x = x0
    for i in range(maxit):
        fx = f_mp(x) - s
        fpx = fp_mp(x)
        fppx = fpp_mp(x)
        xn = x - 2 * fx * fpx / (2 * fpx ** 2 - fx * fppx)
        if abs(xn - x) <= tol * max(1, abs(x)):
            return xn, i + 1
        x = xn
    return x, maxit


def cauchy_val(s, center, radius, N=400):
    """x(s) = (1/(2 pi i)) oint z f'(z)/(f(z)-s) dz  (trapezoidal rule)."""
    total = mpc(0, 0)
    for k in range(N):
        t = 2 * mp.pi * k / N
        z = center + radius * mp.exp(mp.j * t)
        total += z * fp_mp(z) / (f_mp(z) - s) * radius * mp.exp(mp.j * t)
    return total / N


def residual(x, s):
    return abs(f_mp(x) - s)


# ======================================================================
#  main
# ======================================================================
def main():
    N = 10
    print("=" * 78)
    print("A) Lagrange--Buermann coefficients for  x(s) = sqrt(pi*s)*(1+sum c_n s^-n)")
    print("=" * 78)
    L = lagrange_large_s(N)
    c = L['c']
    p = L['p']
    for n in range(1, N + 1):
        print("  c_%d = %s" % (n, c[n - 1]))

    print("\n  rational core  p_n = c_n / pi^n :")
    print("   ", [str(Fraction(pn.numerator, pn.denominator)) for pn in p])

    print("\n  Inverse series Y(mu) with mu=pi/s,  z^2 = Y  (z = pi/x):")
    print("   Y =", L['Y'])

    print()
    print("=" * 78)
    print("B) Lagrange inversion near pole x = 1/k  (symbolic k)")
    print("=" * 78)
    k = sp.symbols('k', positive=True, integer=True)
    d = lagrange_pole(k, N)
    for n in range(1, N + 1):
        print("  d_%d = %s" % (n, d[n - 1]))
    print("   =>  x(s) = 1/k + sum d_n s^-n")

    print()
    print("   Numeric example k=1 (pole at x=1):")
    d1 = [sp.simplify(di.subs(k, 1)) for di in d]
    for n in range(1, N + 1):
        print("   d_%d(k=1) = %s" % (n, d1[n - 1]))

    print()
    print("=" * 78)
    print("C) Pade [M/M] for  D(v) = sqrt(v/pi)*x(1/v),  v = pi/s  (rational coeffs)")
    print("=" * 78)
    M = 5
    v = sp.symbols('v')
    cc = [sp.Integer(1)] + [F_to_sp(pn) for pn in p]     # D(v) = 1 + p1 v + ...
    Ppad, Qpad = pade_coeffs(cc, M, M)
    Dnum = sum(Ppad[i] * v ** i for i in range(M + 1))
    Dden = sum(Qpad[i] * v ** i for i in range(M + 1))
    print("  D(v) = (numerator)/(denominator);  x(s) ~ sqrt(pi*s)*D(pi/s)")
    print("   num =", sp.expand(Dnum))
    print("   den =", sp.expand(Dden))

    # numeric lists
    p_mp = [mp.mpf(str(Fraction(pn.numerator, pn.denominator))) for pn in p]
    P_mp = [to_mp(pi_) for pi_ in Ppad]
    Q_mp = [to_mp(qi) for qi in Qpad]

    print()
    print("=" * 78)
    print("D) Verification of closed-form f''(z) against mp.diff")
    print("=" * 78)
    zt = mp.mpf('3.7')
    err_fpp = abs(fpp_mp(zt) - mp.diff(lambda zz: fp_mp(zz), zt))
    print("  |f''_closed(3.7) - diff(f',3.7)| =", mp.nstr(err_fpp, 5))

    print()
    print("=" * 78)
    print("E) Cauchy integral vs Newton vs Halley vs Lagrange vs Pade")
    print("=" * 78)
    test_s = [mp.mpf('0.5'), mp.mpf('2'), mp.mpf('10'), mp.mpf('100'), mpc(5, 3)]
    for s in test_s:
        guess = lagrange_val(s, p_mp, N)
        xref = mp.findroot(lambda z: f_mp(z) - s, guess)
        xn, itn = newton_solve(s, guess)
        xh, ith = halley_solve(s, guess)
        radius = min(mp.mpf('0.5'), abs(xref) * mp.mpf('0.2'))
        if radius < mp.mpf('0.1'):
            radius = mp.mpf('0.1')
        xc = cauchy_val(s, xref, radius)
        xp = pade_val(s, P_mp, Q_mp, M)
        print("\n  s =", mp.nstr(s, 20))
        print("    guess(Lagrange)     =", mp.nstr(guess, 25))
        print("    root(findroot/ref)  =", mp.nstr(xref, 40))
        print("    Newton iters = %2d  x =" % itn, mp.nstr(xn, 40))
        print("    Halley iters = %2d  x =" % ith, mp.nstr(xh, 40))
        print("    Cauchy(contour)     =", mp.nstr(xc, 40))
        print("    Pade                =", mp.nstr(xp, 40))
        print("    residuals |x cot(pi/x)-s|:")
        print("      Lagrange :", mp.nstr(residual(guess, s), 8))
        print("      Pade     :", mp.nstr(residual(xp, s), 8))
        print("      Cauchy   :", mp.nstr(residual(xc, s), 8))
        print("      Newton   :", mp.nstr(residual(xn, s), 8))
        print("      Halley   :", mp.nstr(residual(xh, s), 8))

    print()
    print("=" * 78)
    print("F) residual table  |x*cot(pi/x) - s|")
    print("=" * 78)
    hdr = " %-9s | %-9s | %-9s | %-9s | %-9s | %-9s | %-9s" % (
        's', 'Lagrange', 'Pade', 'Cauchy', 'Newton', 'Halley', 'reference')
    print(hdr)
    print("-" * len(hdr))
    for s in test_s:
        guess = lagrange_val(s, p_mp, N)
        xref = mp.findroot(lambda z: f_mp(z) - s, guess)
        xn, _ = newton_solve(s, guess)
        xh, _ = halley_solve(s, guess)
        radius = min(mp.mpf('0.5'), abs(xref) * mp.mpf('0.2'))
        if radius < mp.mpf('0.1'):
            radius = mp.mpf('0.1')
        xc = cauchy_val(s, xref, radius)
        xp = pade_val(s, P_mp, Q_mp, M)
        print(" %-9s | %.3e | %.3e | %.3e | %.3e | %.3e | %.3e" % (
            mp.nstr(s, 6),
            float(residual(guess, s)), float(residual(xp, s)),
            float(residual(xc, s)), float(residual(xn, s)),
            float(residual(xh, s)), float(residual(xref, s))))

    plot_branches(p_mp, P_mp, Q_mp, M)
    print("\n  Saved plot -> branches.png")


def f_np(x):
    return x / np.tan(np.pi / x)


def plot_branches(p_mp, P_mp, Q_mp, M):
    fig, ax = plt.subplots(figsize=(9, 6))
    colors = plt.cm.viridis(np.linspace(0.0, 0.85, 4))

    pos = [(2.0, 8.0), (2 / 3, 1.0), (2 / 5, 0.5), (2 / 7, 1 / 3)]
    labels = ['main x>2', 'x in (2/3,1)', 'x in (2/5,1/2)', 'x in (2/7,1/3)']
    for (a, b), lab, col in zip(pos, labels, colors):
        xs = np.linspace(a + 1e-3, b - 1e-3, 1500)
        ax.plot(f_np(xs), xs, lw=1.3, color=col, label=lab)

    neg = [(1.0, 2.0), (0.5, 2 / 3), (1 / 3, 0.4)]
    for (a, b) in neg:
        xs = np.linspace(a + 1e-3, b - 1e-3, 1500)
        ax.plot(f_np(xs), xs, lw=1.0, color='0.6', alpha=0.6)

    sgrid = np.linspace(2.5, 15.0, 200)
    xlag = [float(lagrange_val(mp.mpf(sv), p_mp, len(p_mp))) for sv in sgrid]
    xpad = [float(pade_val(mp.mpf(sv), P_mp, Q_mp, M)) for sv in sgrid]
    ax.plot(sgrid, xlag, '--', lw=1.5, color='red', label='Lagrange N=10')
    ax.plot(sgrid, xpad, ':', lw=1.5, color='black', label='Pade [5/5]')

    ax.set_xlim(-8, 15)
    ax.set_ylim(0, 5)
    ax.set_xlabel('s')
    ax.set_ylabel('x(s)')
    ax.set_title('Branches of the inverse of  s = x cot(pi/x)')
    ax.grid(alpha=0.3)
    ax.legend(loc='upper left', fontsize=8)
    fig.tight_layout()
    fig.savefig('branches.png', dpi=150)


if __name__ == "__main__":
    main()
