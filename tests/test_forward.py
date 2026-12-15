"""Forwards and discount factors from put–call parity."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import vollum as vl

from .conftest import synthetic_chain

SMILE = vl.RawSVI(a=0.02, b=0.15, rho=-0.6, m=0.03, sigma=0.12)
STRIKES = np.linspace(0.7, 1.3, 25)


def _three_expiries() -> tuple[vl.OptionChain, dict[str, tuple[float, float, vl.RawSVI]]]:
    truth = {
        "2027-02-19": (4851.25, 0.99641, SMILE),
        "2027-06-18": (4893.50, 0.98402, SMILE),
        "2028-01-21": (4960.75, 0.96077, SMILE),
    }
    return synthetic_chain(truth, STRIKES).clean(), truth


def test_recovers_forwards_and_discounts_exactly() -> None:
    chain, truth = _three_expiries()
    curve = vl.forwards(chain)
    want_f = [f for f, _, _ in truth.values()]
    want_d = [d for _, d, _ in truth.values()]
    np.testing.assert_allclose(curve.forward, want_f, rtol=1e-13)
    np.testing.assert_allclose(curve.discount, want_d, rtol=1e-13)
    assert curve.pairs.tolist() == [25, 25, 25]


@settings(max_examples=100)
@given(
    forward=st.floats(1.0, 1e5),
    rate=st.floats(-0.02, 0.15),
    days=st.integers(1, 3 * 365),
    spread=st.floats(1e-4, 0.05),
)
def test_recovery_holds_across_markets(
    forward: float, rate: float, days: int, spread: float
) -> None:
    t = days / 365.0
    disc = math.exp(-rate * t)
    expiry = str(np.datetime64("2027-01-15") + np.timedelta64(days, "D"))
    chain = synthetic_chain(
        {expiry: (forward, disc, SMILE)},
        STRIKES,
        half_spread=spread,
        min_half_spread=1e-6 * forward,
    )
    curve = vl.forwards(chain)
    # The mids satisfy parity exactly up to rounding in the prices.
    assert curve.forward[0] == pytest.approx(forward, rel=1e-10)
    assert curve.discount[0] == pytest.approx(disc, rel=1e-10)


def test_a_bad_quote_moves_the_forward_by_less_than_its_band() -> None:
    chain, truth = _three_expiries()
    bid, ask = chain.bid.copy(), chain.ask.copy()
    first = int(np.flatnonzero((chain.kind > 0) & (chain.expiry == chain.expiries[1]))[12])
    bid[first] += 50.0
    ask[first] += 50.0
    bad = vl.OptionChain(chain.valuation, chain.expiry, chain.strike, chain.kind, bid, ask)
    curve = vl.forwards(bad)
    band = 0.5 * float(chain.spread[first])
    f_true, d_true, _ = truth["2027-06-18"]
    assert abs(curve.forward[1] - f_true) < band / d_true
    # The other expiries are untouched.
    np.testing.assert_allclose(curve.forward[[0, 2]], vl.forwards(chain).forward[[0, 2]])


def test_a_known_rate_fixes_the_discount_factor() -> None:
    chain, truth = _three_expiries()
    t = chain.select("2027-06-18").time[0]
    rate = -math.log(truth["2027-06-18"][1]) / t
    curve = vl.forwards(chain.select("2027-06-18"), rate=rate)
    assert curve.discount[0] == pytest.approx(truth["2027-06-18"][1], rel=1e-14)
    assert curve.forward[0] == pytest.approx(truth["2027-06-18"][0], rel=1e-12)
    np.testing.assert_allclose(curve.rate, rate, rtol=1e-12)


def test_one_pair_needs_a_rate() -> None:
    chain = synthetic_chain({"2027-06-18": (100.0, 0.98, SMILE)}, np.array([1.0]))
    assert np.isnan(vl.forwards(chain).forward[0])
    assert vl.forwards(chain).pairs.tolist() == [1]
    fixed = vl.forwards(chain, rate=-math.log(0.98) / chain.time[0])
    assert fixed.forward[0] == pytest.approx(100.0, rel=1e-12)


def test_unpaired_and_unusable_quotes_are_ignored() -> None:
    chain, truth = _three_expiries()
    keep = ~((chain.kind < 0) & (chain.expiry == chain.expiries[2]))  # no puts in 2028
    calls_only = vl.OptionChain(
        chain.valuation,
        chain.expiry[keep],
        chain.strike[keep],
        chain.kind[keep],
        np.where(np.arange(keep.sum()) == 0, np.nan, chain.bid[keep]),
        chain.ask[keep],
    )
    curve = vl.forwards(calls_only)
    assert curve.pairs.tolist() == [24, 25, 0]
    assert np.isnan(curve.forward[2])
    assert np.isnan(curve.discount[2])
    assert curve.forward[0] == pytest.approx(truth["2027-02-19"][0], rel=1e-12)


def test_duplicates_must_be_cleaned_first() -> None:
    chain = synthetic_chain({"2027-06-18": (100.0, 0.98, SMILE)}, np.array([1.0, 1.0]))
    with pytest.raises(ValueError, match=r"chain\.clean\(\)"):
        vl.forwards(chain)


def test_curve_lookup_and_formatting() -> None:
    chain, truth = _three_expiries()
    curve = vl.forwards(chain)
    f, _ = curve.at(chain.expiry)
    assert f.shape == chain.expiry.shape
    np.testing.assert_array_equal(f[chain.expiry == chain.expiries[0]], curve.forward[0])
    f1, d1 = curve.at("2027-06-18")
    assert f1.shape == ()
    assert float(f1) == curve.forward[1]
    assert float(d1) == curve.discount[1]
    missing, _ = curve.at(["2027-03-19", "2029-01-19"])
    assert np.isnan(missing).all()
    assert len(curve) == 3
    assert repr(curve) == "ForwardCurve(3 expiries, valuation 2027-01-15)"
    text = str(curve).splitlines()
    assert text[0].split() == ["expiry", "years", "forward", "discount", "pairs"]
    assert text[2].split()[0] == "2027-06-18"
    assert curve.to_dict()["expiry"] == list(truth)
    with pytest.raises(ValueError, match="read-only"):
        curve.forward[0] = 1.0


def test_empty_curve_lookup() -> None:
    empty = vl.ForwardCurve(
        np.datetime64("2027-01-15"),
        np.array([], dtype="datetime64[s]"),
        np.array([]),
        np.array([]),
        np.array([], dtype=np.int64),
    )
    f, d = empty.at(["2027-06-18"])
    assert np.isnan(f).all()
    assert np.isnan(d).all()


def test_curve_checks_its_columns() -> None:
    day = np.array(["2027-02-19", "2027-06-18"], dtype="datetime64[s]")
    with pytest.raises(ValueError, match="one entry per expiry"):
        vl.ForwardCurve(day[0], day, np.ones(2), np.ones(3), np.ones(2, dtype=int))
    with pytest.raises(ValueError, match="strictly increasing"):
        vl.ForwardCurve(day[0], day[::-1], np.ones(2), np.ones(2), np.ones(2, dtype=int))


def test_check_parity_passes_on_clean_synthetic_chain() -> None:
    chain, truth = _three_expiries()
    expiries = np.array(list(truth), dtype="datetime64[s]")
    curve = vl.ForwardCurve(
        valuation=chain.valuation,
        expiry=expiries,
        forward=[f for f, _, _ in truth.values()],
        discount=[d for _, d, _ in truth.values()],
        pairs=[STRIKES.size] * len(truth),
    )
    report = vl.check_parity(chain, curve)
    assert report.ok
    assert report.n_pairs == 3 * STRIKES.size
    assert report.gap.size == 0
    assert repr(report) == f"ParityReport(n_pairs={3 * STRIKES.size}, n_failed=0)"
    assert str(report) == f"Checked {3 * STRIKES.size} pairs. None lie outside their parity band."
    parsed = json.loads(json.dumps(report.to_dict()))
    assert parsed["ok"] is True
    assert parsed["n_pairs"] == 3 * STRIKES.size


def test_check_parity_flags_shifted_call_with_exact_gap() -> None:
    truth = {"2027-06-18": (4893.50, 0.98402, SMILE)}
    chain = synthetic_chain(truth, STRIKES)
    expiries = np.array(["2027-06-18"], dtype="datetime64[s]")
    f0, d0, _ = truth["2027-06-18"]
    curve = vl.ForwardCurve(
        valuation=chain.valuation,
        expiry=expiries,
        forward=[f0],
        discount=[d0],
        pairs=[STRIKES.size],
    )

    bad_call_idx = 10
    bad_put_idx = STRIKES.size + bad_call_idx
    shift = 12.0
    bid = chain.bid.copy()
    ask = chain.ask.copy()
    bid[bad_call_idx] += shift
    ask[bad_call_idx] += shift
    moved = vl.OptionChain.from_arrays(
        valuation=chain.valuation,
        expiry=chain.expiry,
        strike=chain.strike,
        kind=chain.kind,
        bid=bid,
        ask=ask,
    )

    target = d0 * (f0 - float(chain.strike[bad_call_idx]))
    initial_low = float(chain.bid[bad_call_idx] - chain.ask[bad_put_idx])
    dist_to_low_edge = target - initial_low
    expected_gap = shift - dist_to_low_edge

    report = vl.check_parity(moved, curve)
    assert not report.ok
    assert report.n_pairs == STRIKES.size
    assert report.expiry.tolist() == [np.datetime64("2027-06-18", "s")]
    assert report.call_row.tolist() == [bad_call_idx]
    assert report.put_row.tolist() == [bad_put_idx]
    assert float(report.strike[0]) == float(chain.strike[bad_call_idx])
    assert float(report.gap[0]) == pytest.approx(expected_gap, rel=1e-12)

    assert vl.check_parity(moved, curve, tolerance=expected_gap + 1e-6).ok
    assert not vl.check_parity(moved, curve, tolerance=expected_gap - 1e-6).ok

    text = str(report)
    assert f"Checked {STRIKES.size} pairs. 1 lies outside their parity band:" in text
    assert f"call row {bad_call_idx}, put row {bad_put_idx}" in text
    parsed = json.loads(json.dumps(report.to_dict()))
    assert parsed["ok"] is False
    assert parsed["call_row"] == [bad_call_idx]
    assert parsed["put_row"] == [bad_put_idx]
    assert parsed["gap"][0] == pytest.approx(expected_gap, rel=1e-12)


def test_check_parity_skips_unpaired_and_rejects_duplicates_and_bad_tolerance() -> None:
    chain, _ = _three_expiries()
    curve = vl.forwards(chain)

    keep = np.ones(chain.expiry.size, dtype=bool)
    keep[0] = False  # leave the first put unpaired; row mapping stays intact after clean/subset
    unpaired = vl.OptionChain.from_arrays(
        valuation=chain.valuation,
        expiry=chain.expiry[keep],
        strike=chain.strike[keep],
        kind=chain.kind[keep],
        bid=chain.bid[keep],
        ask=chain.ask[keep],
    )
    report = vl.check_parity(unpaired, curve)
    assert report.ok
    assert report.n_pairs == 3 * STRIKES.size - 1

    with pytest.raises(ValueError, match="tolerance must be finite and non-negative"):
        vl.check_parity(chain, curve, tolerance=-0.01)

    dup = vl.OptionChain.from_arrays(
        valuation="2027-01-15",
        expiry=["2027-02-19", "2027-02-19", "2027-02-19"],
        strike=[4800.0, 4800.0, 4800.0],
        kind=["call", "call", "put"],
        bid=[100.0, 101.0, 50.0],
        ask=[102.0, 103.0, 52.0],
    )
    with pytest.raises(ValueError, match="same expiry, strike and kind"):
        vl.check_parity(dup, curve)
