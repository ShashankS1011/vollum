"""Implied volatility: accuracy, round trips, failures and the bracketed fallback."""

from __future__ import annotations

import math
import time

import mpmath as mp
import numpy as np
import pytest
from hypothesis import assume, given
from hypothesis import strategies as st

import vollum as vl
from vollum import ImpliedVolError
from vollum.iv import _certified, _householder, _rational_guess

from .conftest import EPS, mp_black76


def _vol_tolerance(f: float, k: float, t: float, vol: float, price_undiscounted: float) -> float:
    """What an answer may be off by: 1e-12 relative, plus the effect of rounding the price.

    A price known to within a few units of rounding pins the volatility down to within
    that error divided by vega.
    """
    s = vol * math.sqrt(t)
    x = math.log(f / k)
    vega = math.sqrt(f * k) * float(vl.normalized_vega(x, s)) * math.sqrt(t)
    return 1e-12 * vol + 64.0 * EPS * price_undiscounted / vega


# --- Accuracy --------------------------------------------------------------------------


@given(
    f=st.floats(1.0, 1e5),
    log_k=st.floats(-4.0, 4.0),
    t=st.floats(1e-4, 30.0),
    vol=st.floats(1e-3, 4.0),
    r=st.floats(-0.05, 0.2),
    call=st.booleans(),
)
def test_recovers_the_volatility(
    f: float, log_k: float, t: float, vol: float, r: float, call: bool
) -> None:
    k = f * math.exp(log_k)
    d = math.exp(-r * t)
    kind = "call" if call else "put"
    price = float(vl.black76_price(f, k, t, vol, discount=d, kind=kind))
    intrinsic = max((1 if call else -1) * (f - k), 0.0)
    # Skip prices whose time value is lost in rounding or underflows: they hold no
    # information about volatility (and give zero, which the round-trip test covers).
    assume(price / d - intrinsic > 1e-9 * price / d)
    assume(price > 1e-250)
    # A price that rounds to its maximum (the discounted forward or strike) holds no
    # information about volatility either.
    assume(price < (f if call else k) * d)
    got = float(vl.implied_vol_black76(price, f, k, t, discount=d, kind=kind))
    assert abs(got - vol) <= _vol_tolerance(f, k, t, vol, price / d)


@given(
    f=st.floats(1.0, 1e5),
    log_k=st.floats(-6.0, 6.0),
    t=st.floats(1e-5, 30.0),
    vol=st.floats(1e-4, 6.0),
    call=st.booleans(),
)
def test_price_to_vol_to_price_round_trips_to_1e_12(
    f: float, log_k: float, t: float, vol: float, call: bool
) -> None:
    k = f * math.exp(log_k)
    kind = "call" if call else "put"
    price = float(vl.black76_price(f, k, t, vol, kind=kind))
    assume(price > 1e-250)
    assume(price < (f if call else k))
    iv = vl.implied_vol_black76(price, f, k, t, kind=kind)
    again = float(vl.black76_price(f, k, t, iv, kind=kind))
    assert abs(again - price) <= 1e-12 * price


# Prices computed in 60-digit arithmetic, rounded once to float64.
GOLDEN = [
    # forward, strike, expiry, vol, discount, call
    (100.0, 100.0, 1.0, 0.2, 1.0, True),
    (4812.5, 5000.0, 0.25, 0.18, 0.99, True),
    (4812.5, 4000.0, 0.25, 0.32, 0.99, False),
    (65_000.0, 120_000.0, 0.08, 0.95, 1.0, True),
    (1.0850, 1.1500, 2.0, 0.075, 0.93, True),
    (0.0425, 0.03, 5.0, 0.35, 0.8, False),
    (100.0, 10.0, 0.5, 2.5, 1.0, True),
    (100.0, 100.0, 1e-4, 0.01, 1.0, True),
    (100.0, 180.0, 0.02, 0.6, 1.0, True),
]


@pytest.mark.parametrize(("f", "k", "t", "vol", "d", "call"), GOLDEN)
def test_golden_prices_from_60_digit_arithmetic(
    f: float, k: float, t: float, vol: float, d: float, call: bool
) -> None:
    price = float(mp_black76(f, k, t, vol, d, call))
    got = float(vl.implied_vol_black76(price, f, k, t, discount=d, kind="call" if call else "put"))
    assert abs(got - vol) <= _vol_tolerance(f, k, t, vol, price / d)


def test_scipy_root_finder_agrees_on_a_smile() -> None:
    # An independent check against a generic root finder in 60-digit arithmetic.
    f, t = 4812.5, 0.5
    strikes = np.array([3500.0, 4200.0, 4812.5, 5300.0, 6000.0])
    vols = np.array([0.31, 0.24, 0.19, 0.165, 0.17])
    prices = vl.black76_price(f, strikes, t, vols, kind=np.where(strikes < f, -1, 1))
    got = vl.implied_vol_black76(prices, f, strikes, t, kind=np.where(strikes < f, -1, 1))
    for k, p, g in zip(strikes, prices, got, strict=True):
        call = k >= f
        root = mp.findroot(
            lambda v, k=k, p=p, call=call: mp_black76(f, k, t, v, 1.0, call) - p, 0.2
        )
        assert float(g) == pytest.approx(float(root), rel=1e-13)


# --- Extremes ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("x", "s"),
    [
        (-500.0, 30.0),
        (-200.0, 1.0),
        (-50.0, 2.0),
        (-1e-14, 1e-9),
        (0.0, 1e-12),
        (0.0, 16.0),
        (-3.0, 1e-3),
        (-0.5, 12.0),
    ],
)
def test_normalized_inversion_at_extremes(x: float, s: float) -> None:
    for xv in (x, -x):
        beta = float(vl.normalized_black(xv, s))
        if beta <= 0.0:
            continue
        got = float(vl.normalized_implied_vol(beta, xv))
        b_again = float(vl.normalized_black(xv, got))
        assert b_again == pytest.approx(beta, rel=1e-12)


def test_bisection_fallback_alone_is_accurate() -> None:
    # With no Householder steps the rational guess is never certified, so every entry
    # is solved by bisection. It must agree with the full method.
    rng = np.random.default_rng(7)
    x = -(10 ** rng.uniform(-6, 1.5, 2_000))
    s = 10 ** rng.uniform(-2.5, 0.7, 2_000)
    beta = vl.normalized_black(x, s)
    fast = vl.normalized_implied_vol(beta, x)
    slow = vl.normalized_implied_vol(beta, x, max_iterations=0)
    np.testing.assert_allclose(slow, fast, rtol=1e-12)


def test_two_householder_iterations_are_enough() -> None:
    # Jäckel's claim, checked on 200,000 random out-of-the-money points: after two
    # iterations no entry needs the bisection fallback.
    rng = np.random.default_rng(11)
    x = -(10 ** rng.uniform(-6, 1.5, 200_000))
    x[:2_000] = 0.0
    s = 10 ** rng.uniform(-3, 0.8, 200_000)
    beta = vl.normalized_black(x, s)
    keep = beta > 1e-300
    beta, x = beta[keep], x[keep]
    guess, left, right, mode = _rational_guess(beta, x)
    solved = _householder(beta, x, guess, left, right, mode, 2)
    assert np.all(_certified(beta, x, solved))


# --- Edges and failures -----------------------------------------------------------------


def test_intrinsic_value_gives_zero_volatility() -> None:
    assert float(vl.implied_vol_black76(10.0, 110.0, 100.0, 1.0)) == 0.0
    assert float(vl.implied_vol_black76(0.0, 90.0, 100.0, 1.0)) == 0.0


def test_impossible_prices_give_nan() -> None:
    out = vl.implied_vol_black76(
        [9.0, 110.0, 120.0, 5.0, -1.0, 5.0],
        [110.0, 110.0, 110.0, 110.0, 110.0, 110.0],
        [100.0, 100.0, 100.0, 100.0, 100.0, 100.0],
        [1.0, 1.0, 1.0, 0.0, 1.0, 1.0],
        kind=["call", "call", "call", "put", "call", "put"],
    )
    # below intrinsic, at the forward, above the forward, zero expiry, negative price,
    # and a valid put.
    assert np.isnan(out[:5]).all()
    assert np.isfinite(out[5])


def test_on_error_raise_says_what_failed() -> None:
    with pytest.raises(ImpliedVolError) as err:
        vl.implied_vol_black76([9.0, 12.0, 200.0], 110.0, 100.0, 1.0, on_error="raise")
    message = str(err.value)
    assert "2 of 3 prices have no implied volatility" in message
    assert "1 below intrinsic value (first at index 0" in message
    assert "1 at or above the maximum price" in message


def test_on_error_must_be_known() -> None:
    with pytest.raises(ValueError, match="on_error"):
        vl.implied_vol_black76(12.0, 110.0, 100.0, 1.0, on_error="ignore")  # type: ignore[arg-type]


def test_black_scholes_wrapper() -> None:
    price = vl.black_scholes_price(42.0, 40.0, 0.5, 0.2, rate=0.1, dividend_yield=0.03, kind="put")
    iv = vl.implied_vol_black_scholes(
        price, 42.0, 40.0, 0.5, rate=0.1, dividend_yield=0.03, kind="put"
    )
    assert float(iv) == pytest.approx(0.2, rel=1e-13)


def test_shape_and_dtype_follow_broadcasting() -> None:
    k = np.linspace(80.0, 120.0, 5)
    t = np.array([[0.25], [1.0]])
    prices = vl.black76_price(100.0, k, t, 0.2)
    iv = vl.implied_vol_black76(prices, 100.0, k, t)
    assert iv.shape == (2, 5)
    assert iv.dtype == np.float64
    np.testing.assert_allclose(iv, 0.2, rtol=1e-13)


def test_a_ten_thousand_option_chain_in_one_call() -> None:
    # Week 1's done-when: vols for a 10,000-option chain in one call.
    rng = np.random.default_rng(2026)
    n = 10_000
    f = 4812.5
    k = f * np.exp(rng.uniform(-0.6, 0.4, n))
    t = rng.choice([7, 14, 30, 60, 91, 182, 365, 730], n) / 365.0
    vol = 0.17 + 0.25 * np.maximum(np.log(f / k), 0.0) + rng.uniform(-0.02, 0.02, n)
    kind = np.where(k < f, -1, 1)
    d = np.exp(-0.043 * t)
    prices = vl.black76_price(f, k, t, vol, discount=d, kind=kind)

    start = time.perf_counter()
    iv = vl.implied_vol_black76(prices, f, k, t, discount=d, kind=kind)
    elapsed = time.perf_counter() - start

    assert iv.shape == (n,)
    np.testing.assert_allclose(iv, vol, rtol=1e-12)
    assert elapsed < 5.0  # generous for slow CI machines; timings live in the benchmarks
