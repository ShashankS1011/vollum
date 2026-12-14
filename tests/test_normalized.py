"""The normalized Black function against 60-digit arithmetic, region by region."""

from __future__ import annotations

import math

import mpmath as mp
import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from vollum import normalized_black, normalized_vega
from vollum._normalized import (
    ASYMPTOTIC_EXPANSION_THRESHOLD,
    NORM_CDF_THRESHOLD,
    SMALL_T_EXPANSION_THRESHOLD,
    normalized_intrinsic,
    small_t_coefficients,
)

from .conftest import EPS, mp_normalized_black


def _region(x: float, s: float) -> str:
    h, t = -abs(x) / s, s / 2
    if h + t < ASYMPTOTIC_EXPANSION_THRESHOLD:
        return "asymptotic"
    if t < SMALL_T_EXPANSION_THRESHOLD:
        return "small t"
    if h + t > NORM_CDF_THRESHOLD:
        return "norm cdf"
    return "erfcx"


def _relative_error_bound(x: float, s: float) -> float:
    """Rounding x/s costs about (h^2 + t^2) eps through the Gaussian; allow 16 times that."""
    h, t = x / s, s / 2
    return 16.0 * (1.0 + h * h + t * t) * EPS


# Points chosen so that every region, and both sides of every threshold, is covered.
GRID = [
    (x, s)
    for x in (0.0, -1e-12, -1e-6, -0.01, -0.3, -1.0, -2.5, -7.0, -25.0, -120.0)
    for s in (1e-10, 1e-6, 1e-3, 0.05, 0.4, 0.42, 1.0, 2.0, 5.0, 11.0)
]


@pytest.mark.parametrize(("x", "s"), GRID)
def test_matches_60_digit_reference(x: float, s: float) -> None:
    for sign in (1.0, -1.0):
        xv = sign * x
        ref = mp_normalized_black(xv, s)
        if ref < mp.mpf("1e-290"):
            continue
        got = float(normalized_black(xv, s))
        rel = float(abs((mp.mpf(got) - ref) / ref))
        assert rel <= _relative_error_bound(xv, s), (_region(xv, s), xv, s, rel)


def test_grid_reaches_every_region() -> None:
    regions = {_region(x, s) for x, s in GRID if s > 0}
    assert regions == {"asymptotic", "small t", "norm cdf", "erfcx"}


@given(
    x=st.floats(-60.0, 60.0, allow_nan=False),
    s=st.floats(1e-9, 12.0, allow_nan=False),
)
def test_random_points_match_reference(x: float, s: float) -> None:
    ref = mp_normalized_black(x, s)
    if ref < mp.mpf("1e-290"):
        return
    got = float(normalized_black(x, s))
    assert float(abs((mp.mpf(got) - ref) / ref)) <= _relative_error_bound(x, s)


def test_small_t_coefficients_match_jaeckel() -> None:
    # Jäckel (2015) prints the expansion with a = 1 + h Y(h); the first odd derivatives
    # of Y are a, -1 + (3 + h^2) a and -7 - h^2 + (15 + 10 h^2 + h^4) a.
    coeffs = small_t_coefficients()
    assert coeffs[0] == ((0.0,), (1.0,))
    assert coeffs[1] == ((-1.0,), (3.0, 0.0, 1.0))
    assert coeffs[2] == ((-7.0, 0.0, -1.0), (15.0, 0.0, 10.0, 0.0, 1.0))
    # Fourth term: (-57 + 105a + h^2(-18 + 105a + h^2(-1 + 21a + a h^2))).
    assert coeffs[3] == ((-57.0, 0.0, -18.0, 0.0, -1.0), (105.0, 0.0, 105.0, 0.0, 21.0, 0.0, 1.0))


@given(x=st.floats(-30.0, 30.0), s=st.floats(0.0, 10.0))
def test_put_call_parity(x: float, s: float) -> None:
    # b(x, s) - b(-x, s) = e^{x/2} - e^{-x/2}
    lhs = float(normalized_black(x, s) - normalized_black(-x, s))
    rhs = 2.0 * math.sinh(0.5 * x)
    assert lhs == pytest.approx(rhs, rel=1e-13, abs=1e-15 * math.exp(0.5 * abs(x)))


@given(x=st.floats(-50.0, 50.0), s=st.floats(0.0, 30.0))
def test_bounds(x: float, s: float) -> None:
    b = float(normalized_black(x, s))
    assert float(normalized_intrinsic(x)) <= b * (1.0 + 4 * EPS)
    assert b <= math.exp(0.5 * x) * (1.0 + 4 * EPS)


def test_increasing_in_total_volatility() -> None:
    s = np.geomspace(1e-6, 30.0, 2_000)
    for x in (-40.0, -3.0, -0.2, 0.0, 0.2, 3.0):
        b = normalized_black(x, s)
        assert np.all(np.diff(b) >= 0.0)


def test_limits() -> None:
    assert float(normalized_black(1.5, 0.0)) == pytest.approx(2.0 * math.sinh(0.75), rel=1e-15)
    assert float(normalized_black(-1.5, 0.0)) == 0.0
    assert float(normalized_black(-1.5, np.inf)) == pytest.approx(math.exp(-0.75), rel=1e-15)
    assert float(normalized_black(0.0, 0.0)) == 0.0


def test_invalid_inputs_give_nan() -> None:
    out = normalized_black([0.1, np.nan, 0.1], [-0.1, 0.2, np.nan])
    assert np.all(np.isnan(out))


def test_broadcasts() -> None:
    out = normalized_black(np.linspace(-1, 1, 5)[:, None], np.array([0.1, 0.2, 0.3]))
    assert out.shape == (5, 3)
    assert out.dtype == np.float64


@given(x=st.floats(-8.0, 8.0), s=st.floats(0.01, 6.0))
def test_vega_is_the_derivative(x: float, s: float) -> None:
    ds = 1e-5 * s / (1.0 + (x / s) ** 2)  # b changes on a scale of s/h^2 out of the money
    fd = (normalized_black(x, s + ds) - normalized_black(x, s - ds)) / (2.0 * ds)
    # In the money, b carries the intrinsic value, so the difference loses digits.
    # Far out of the money b is subnormal, so the difference is noise near zero.
    rounding = 4.0 * EPS * float(normalized_black(x, s)) / ds + 1e-290
    assert float(normalized_vega(x, s)) == pytest.approx(float(fd), rel=1e-6, abs=rounding)


def test_vega_edge_cases() -> None:
    assert float(normalized_vega(0.0, 0.0)) == pytest.approx(1.0 / math.sqrt(2.0 * math.pi))
    assert float(normalized_vega(-1.0, 0.0)) == 0.0
    assert np.isnan(normalized_vega(-1.0, -0.5))
