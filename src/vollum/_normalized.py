r"""The normalized Black function and its vega, accurate to machine precision.

Everything in Vollum that prices or inverts a European option goes through the
*normalized* Black function of Jäckel (2015),

.. math::

    b(x, s) = \Phi\!\left(\frac{x}{s} + \frac{s}{2}\right) e^{x/2}
            - \Phi\!\left(\frac{x}{s} - \frac{s}{2}\right) e^{-x/2},

where :math:`x = \ln(F/K)` is log-moneyness and :math:`s = \sigma\sqrt{T}` is total
volatility. The undiscounted Black call is :math:`\sqrt{FK}\, b(x, s)` and the put is
:math:`\sqrt{FK}\, b(-x, s)`.

Written naively, :math:`b` loses every significant digit for deep out-of-the-money
options and for small :math:`s`, because it is the difference of two nearly equal
numbers. Following Jäckel (2015, section 3), out-of-the-money values are computed in
one of four regions, each with a formula that has no catastrophic cancellation:

* an asymptotic expansion when :math:`x/s + s/2 < -10`,
* a Taylor expansion in :math:`s/2` when :math:`s/2 < 2\varepsilon^{1/16}`,
* direct cumulative normals when :math:`x/s + s/2 > 0.85`,
* scaled complementary error functions otherwise.

The asymptotic and Taylor coefficients are derived here from the identity
:math:`Y'(z) = 1 + zY(z)` for :math:`Y = \Phi/\varphi`, instead of being typed in, so
that the derivation can be read and tested.

References:
    Jäckel, P. (2015). Let's be rational. *Wilmott*, 2015(75), 40–53.
    https://doi.org/10.1002/wilm.10395
"""

from __future__ import annotations

import math
from functools import cache

import numpy as np
from numpy.polynomial import polynomial as poly
from scipy.special import erfcx, log_ndtr, ndtr

from vollum._typing import ArrayLike, FloatArray, as_float_array

DBL_EPSILON = float(np.finfo(np.float64).eps)
DBL_MIN = float(np.finfo(np.float64).tiny)
DBL_MAX = float(np.finfo(np.float64).max)
SQRT_DBL_MIN = math.sqrt(DBL_MIN)
ONE_OVER_SQRT_TWO = 1.0 / math.sqrt(2.0)
ONE_OVER_SQRT_TWO_PI = 1.0 / math.sqrt(2.0 * math.pi)
SQRT_PI_OVER_TWO = math.sqrt(math.pi / 2.0)

ASYMPTOTIC_EXPANSION_THRESHOLD = -10.0
"""Use the asymptotic expansion when ``x/s + s/2`` is below this."""

SMALL_T_EXPANSION_THRESHOLD = 2.0 * DBL_EPSILON ** (1.0 / 16.0)
"""Use the small-``t`` Taylor expansion when ``t = s/2`` is below this (about 0.21)."""

NORM_CDF_THRESHOLD = 0.85
"""Use plain cumulative normals when ``x/s + s/2`` is above this."""

_UNDERFLOW_H = -40.0
_ASYMPTOTIC_TERMS = 30
_SMALL_T_TERMS = 7


def normalized_intrinsic(x: ArrayLike, theta: ArrayLike = 1.0) -> FloatArray:
    r"""Normalized intrinsic value :math:`\max(\theta(e^{x/2} - e^{-x/2}), 0)`.

    Args:
        x: Log-moneyness :math:`\ln(F/K)`.
        theta: ``+1`` for calls, ``-1`` for puts.

    Returns:
        The intrinsic value divided by :math:`\sqrt{FK}`. Computed as
        :math:`2\sinh(|x|/2)`, which keeps full relative accuracy near the money.
    """
    x_arr = as_float_array(x)
    th = as_float_array(theta)
    return np.where(th * x_arr > 0.0, 2.0 * np.sinh(0.5 * np.abs(x_arr)), 0.0)


def normalized_black(x: ArrayLike, s: ArrayLike) -> FloatArray:
    r"""Normalized Black call price :math:`b(x, s)`, accurate to machine precision.

    Pass ``-x`` to get the normalized put. Broadcasts over its arguments.

    Args:
        x: Log-moneyness :math:`\ln(F/K)`. Any real value.
        s: Total volatility :math:`\sigma\sqrt{T}`. Must be non-negative; negative or
            NaN values give NaN.

    Returns:
        :math:`b(x, s)`, the undiscounted Black call price divided by
        :math:`\sqrt{FK}`.
    """
    x_arr, s_arr = np.broadcast_arrays(as_float_array(x), as_float_array(s))
    out = np.full(x_arr.shape, np.nan)
    valid = (s_arr >= 0.0) & ~np.isnan(x_arr)
    xv = x_arr[valid]
    sv = s_arr[valid]
    # b(x, s) = intrinsic(x) + b(-|x|, s): reduce to out of the money.
    out[valid] = normalized_intrinsic(xv) + _normalized_black_otm(-np.abs(xv), sv)
    return out


def _normalized_black_otm(x: FloatArray, s: FloatArray) -> FloatArray:
    """``b(x, s)`` for ``x <= 0`` and ``s >= 0``, without the intrinsic value."""
    out = np.zeros(x.shape)
    live = (s > 0.0) & np.isfinite(x)
    # Infinite total volatility: the option is worth its maximum, exp(x/2).
    inf_s = np.isposinf(s) & np.isfinite(x)
    out[inf_s] = np.exp(0.5 * x[inf_s])
    live &= ~inf_s
    if not np.any(live):
        return out

    xl = x[live]
    sl = s[live]
    with np.errstate(over="ignore"):
        h = xl / sl
    t = 0.5 * sl
    res = np.zeros(xl.shape)

    # Beyond h = -40 the factor exp(-h^2/2) is below the smallest double, so b is 0.
    negligible = h < _UNDERFLOW_H
    asym = ~negligible & (h + t < ASYMPTOTIC_EXPANSION_THRESHOLD)
    small = ~negligible & ~asym & (t < SMALL_T_EXPANSION_THRESHOLD)
    cdf = ~negligible & ~asym & ~small & (h + t > NORM_CDF_THRESHOLD)
    rest = ~(negligible | asym | small | cdf)

    if np.any(asym):
        res[asym] = _asymptotic_expansion(h[asym], t[asym])
    if np.any(small):
        res[small] = _small_t_expansion(h[small], t[small])
    if np.any(cdf):
        res[cdf] = _using_norm_cdf(xl[cdf], h[cdf], t[cdf])
    if np.any(rest):
        res[rest] = _using_erfcx(h[rest], t[rest])

    out[live] = np.maximum(res, 0.0)
    return out


def _using_norm_cdf(x: FloatArray, h: FloatArray, t: FloatArray) -> FloatArray:
    # Phi(h+t) e^{x/2} - Phi(h-t) e^{-x/2}; the second term in log space so that a
    # huge e^{-x/2} cannot overflow before it meets a tiny Phi(h-t).
    first = ndtr(h + t) * np.exp(0.5 * x)
    second = np.exp(log_ndtr(h - t) - 0.5 * x)
    return np.asarray(first - second, dtype=np.float64)


def _using_erfcx(h: FloatArray, t: FloatArray) -> FloatArray:
    # b = 1/2 exp(-(h^2+t^2)/2) [erfcx(-(h+t)/sqrt2) - erfcx(-(h-t)/sqrt2)]
    diff = erfcx(-ONE_OVER_SQRT_TWO * (h + t)) - erfcx(-ONE_OVER_SQRT_TWO * (h - t))
    return np.asarray(0.5 * np.exp(-0.5 * (h * h + t * t)) * diff, dtype=np.float64)


def _asymptotic_expansion(h: FloatArray, t: FloatArray) -> FloatArray:
    r"""``b`` for ``h + t < -10`` from the asymptotic series of the Mills ratio.

    With :math:`Y(z) = \Phi(z)/\varphi(z)`,
    :math:`b = \varphi(0)\, e^{-(h^2+t^2)/2}\,[Y(h+t) - Y(h-t)]` and, for
    :math:`z \to -\infty`, :math:`Y(z) \sim \sum_k (-1)^{k+1} (2k-1)!!\, z^{-(2k+1)}`.
    Each difference :math:`(h+t)^{-n} - (h-t)^{-n}` is written as
    :math:`q^n [(1-u)^n - (1+u)^n]` with :math:`q = h/((h+t)(h-t))` and
    :math:`u = t/h`, and the bracket as an odd binomial sum whose terms all share one
    sign, so nothing cancels. With :math:`|h + t| \ge 10`, thirty terms take the
    truncation error below :math:`10^{-19}` relative.
    """
    r = (h + t) * (h - t)
    q = h / r
    u = t / h
    u2 = u * u
    q2 = q * q
    total = np.zeros(h.shape)
    q_pow = q.copy()  # q^(2k+1)
    double_factorial = 1.0  # (2k-1)!!, with (-1)!! = 1
    for k in range(_ASYMPTOTIC_TERMS):
        n = 2 * k + 1
        # (1-u)^n - (1+u)^n = -2 u * sum_m C(n, 2m+1) u^(2m)
        odd_sum = poly.polyval(u2, _odd_binomials(n))
        bracket = -2.0 * u * odd_sum
        sign = -1.0 if k % 2 == 0 else 1.0
        total += sign * double_factorial * q_pow * bracket
        q_pow = q_pow * q2
        double_factorial *= n
    return np.asarray(ONE_OVER_SQRT_TWO_PI * np.exp(-0.5 * (h * h + t * t)) * total)


@cache
def _odd_binomials(n: int) -> tuple[float, ...]:
    """Coefficients ``C(n, 1), C(n, 3), ...`` as a polynomial in ``u**2``."""
    return tuple(float(math.comb(n, 2 * m + 1)) for m in range((n + 1) // 2))


def _small_t_expansion(h: FloatArray, t: FloatArray) -> FloatArray:
    r"""``b`` for small ``t`` from the Taylor series of ``Y(h+t) - Y(h-t)`` in ``t``.

    :math:`Y(h+t) - Y(h-t) = 2\sum_k Y^{(2k+1)}(h)\, t^{2k+1}/(2k+1)!`, and every odd
    derivative is a polynomial in :math:`h` and :math:`a = 1 + hY(h) = Y'(h)`
    (see :func:`small_t_coefficients`). This matches Jäckel's (2015) expansion term
    for term.
    """
    y = SQRT_PI_OVER_TWO * erfcx(-ONE_OVER_SQRT_TWO * h)
    a = 1.0 + h * y
    w = t * t
    total = np.zeros(h.shape)
    t_pow = t.copy()
    for k, (const, slope) in enumerate(small_t_coefficients()):
        term = poly.polyval(h, const) + a * poly.polyval(h, slope)
        total += 2.0 * term * t_pow / math.factorial(2 * k + 1)
        t_pow = t_pow * w
    return np.asarray(ONE_OVER_SQRT_TWO_PI * np.exp(-0.5 * (h * h + t * t)) * total)


@cache
def small_t_coefficients(
    terms: int = _SMALL_T_TERMS,
) -> tuple[tuple[tuple[float, ...], tuple[float, ...]], ...]:
    r"""Polynomials :math:`A_k, B_k` with :math:`Y^{(2k+1)}(h) = A_k(h) + B_k(h)\,a`.

    Derived from :math:`Y' = 1 + hY`: writing :math:`Y^{(n)} = P_n + Q_n Y` gives
    :math:`P_{n+1} = P_n' + Q_n` and :math:`Q_{n+1} = Q_n' + hQ_n`, starting from
    :math:`P_0 = 0, Q_0 = 1`. For odd :math:`n`, :math:`Q_n` is divisible by :math:`h`,
    so substituting :math:`Y = (a - 1)/h` leaves polynomials. For example
    :math:`Y''' = -1 + (3 + h^2)\,a`.

    Returns:
        ``terms`` pairs of coefficient tuples, lowest power first.
    """
    p: FloatArray = np.zeros(1)
    q: FloatArray = np.ones(1)
    pairs: list[tuple[tuple[float, ...], tuple[float, ...]]] = []
    for n in range(2 * terms):
        p, q = (
            np.asarray(poly.polyadd(poly.polyder(p), q), dtype=np.float64),
            np.asarray(poly.polyadd(poly.polyder(q), poly.polymulx(q)), dtype=np.float64),
        )
        if n % 2 == 0:  # just produced the odd derivative n + 1
            if q[0] != 0.0:
                raise ArithmeticError("Q_n should be divisible by h for odd n.")
            q_over_h = q[1:]
            const = poly.polysub(p, q_over_h)
            pairs.append((tuple(map(float, const)), tuple(map(float, q_over_h))))
    return tuple(pairs)


def normalized_vega(x: ArrayLike, s: ArrayLike) -> FloatArray:
    r"""Normalized vega :math:`\partial b/\partial s = \varphi(x/s)\,e^{-s^2/8}`.

    Equal to :math:`\exp(-\tfrac12 (x/s)^2 - \tfrac18 s^2)/\sqrt{2\pi}`. It is the
    same for calls and puts.
    """
    x_arr, s_arr = np.broadcast_arrays(as_float_array(x), as_float_array(s))
    with np.errstate(divide="ignore", invalid="ignore"):
        h = np.where(x_arr == 0.0, 0.0, x_arr / s_arr)
        out = ONE_OVER_SQRT_TWO_PI * np.exp(-0.5 * h * h - 0.125 * s_arr * s_arr)
    out = np.where((s_arr <= 0.0) & (x_arr != 0.0), 0.0, out)
    out = np.where((s_arr == 0.0) & (x_arr == 0.0), ONE_OVER_SQRT_TWO_PI, out)
    return np.where((s_arr < 0.0) | np.isnan(s_arr) | np.isnan(x_arr), np.nan, out)
