r"""Forwards and discount factors implied by put–call parity.

For European options with the same expiry and strike, put–call parity says

.. math::

    C - P = D\,(F - K),

where :math:`F` is the forward to that expiry and :math:`D` its discount factor. Across
the strikes of one expiry, call-minus-put mids are a straight line in the strike with
slope :math:`-D` and intercept :math:`DF`, so both can be read off the chain itself,
with no rate curve and no dividend forecast. The Cboe's VIX method reads its forward
from parity too, at a single strike and with a rate it supplies; a line through every
pair needs neither. It is the right forward for implied volatility, because it is the
one the option prices already agree on.

Quotes are not exact. A pair's mids can sit anywhere inside the parity band

.. math::

    C^{\text{bid}} - P^{\text{ask}} \;\le\; D\,(F - K) \;\le\; C^{\text{ask}} - P^{\text{bid}},

so each pair's residual is measured in units of half that band's width. :func:`forwards`
then fits the line by Huber regression (Huber, 1964), solved by iteratively reweighted
least squares: a pair whose residual fits inside its band counts in full, and a pair
far outside it, a stale or mistyped quote, has a bounded influence on the answer. All
expiries are solved together, in a single set of vectorized sums.

References:
    Huber, P. J. (1964). Robust estimation of a location parameter. *Annals of
    Mathematical Statistics*, 35(1), 73–101. https://doi.org/10.1214/aoms/1177703732

    Stoll, H. R. (1969). The relationship between put and call option prices. *Journal
    of Finance*, 24(5), 801–824. https://doi.org/10.1111/j.1540-6261.1969.tb01694.x
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from vollum._dates import (
    DateLike,
    DatetimeArray,
    as_datetime,
    as_datetime_array,
    iso,
    year_fraction,
)
from vollum._typing import ArrayLike, BoolArray, FloatArray, IntArray, read_only

if TYPE_CHECKING:
    from vollum.chain import OptionChain

__all__ = ["ForwardCurve", "ParityReport", "check_parity", "forwards"]

_BAND_FLOOR = 1e-8
"""Smallest half band, relative to the strike, so a locked pair cannot dominate."""

_MAX_ITERATIONS = 200
_TOLERANCE = 1e-15


@dataclass(frozen=True, slots=True, repr=False)
class ForwardCurve:
    """Forward and discount factor for each expiry of a chain.

    Attributes:
        valuation: When the quotes were taken.
        expiry: The expiries, earliest first.
        forward: Forward price to each expiry. NaN where the chain does not pin it down.
        discount: Discount factor to each expiry. NaN where ``forward`` is.
        pairs: Strikes at each expiry with both a call and a put quote, which is how
            many points the parity line was fitted to.
    """

    valuation: np.datetime64
    expiry: DatetimeArray
    forward: FloatArray
    discount: FloatArray
    pairs: IntArray

    def __post_init__(self) -> None:
        object.__setattr__(self, "valuation", as_datetime(self.valuation))
        object.__setattr__(self, "expiry", read_only(as_datetime_array(self.expiry)))
        for name in ("forward", "discount"):
            value = np.asarray(getattr(self, name), dtype=np.float64)
            object.__setattr__(self, name, read_only(value))
        object.__setattr__(self, "pairs", read_only(np.asarray(self.pairs, dtype=np.int64)))
        sizes = {self.expiry.size, self.forward.size, self.discount.size, self.pairs.size}
        if len(sizes) != 1 or self.forward.ndim != 1:
            raise ValueError("expiry, forward, discount and pairs need one entry per expiry.")
        if np.any(np.diff(self.expiry.astype(np.int64)) <= 0):
            raise ValueError("expiry must be strictly increasing.")

    @property
    def time(self) -> FloatArray:
        """Year fraction to each expiry, ACT/365 Fixed."""
        return year_fraction(self.valuation, self.expiry)

    @property
    def rate(self) -> FloatArray:
        r"""Continuously compounded zero rate to each expiry, :math:`-\ln D / T`."""
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.asarray(-np.log(self.discount) / self.time, dtype=np.float64)

    def at(self, expiry: ArrayLike | DateLike) -> tuple[FloatArray, FloatArray]:
        """Forward and discount factor for each of the given expiries.

        Args:
            expiry: One expiry or an array of them, such as a chain's ``expiry``.

        Returns:
            ``(forward, discount)``, arrays of the shape of ``expiry``, NaN for an
            expiry the curve does not have.
        """
        when = as_datetime_array(expiry)
        shape = np.asarray(expiry, dtype=object).shape
        pos = np.clip(np.searchsorted(self.expiry, when), 0, max(self.expiry.size - 1, 0))
        if self.expiry.size == 0:
            nan = np.full(when.shape, np.nan)
            return nan.reshape(shape), nan.reshape(shape)
        found = self.expiry[pos] == when
        fwd = np.where(found, self.forward[pos], np.nan)
        disc = np.where(found, self.discount[pos], np.nan)
        return fwd.reshape(shape), disc.reshape(shape)

    def to_dict(self) -> dict[str, Any]:
        """The curve as plain Python types, ready for JSON. Dates are ISO 8601 strings."""
        return {
            "valuation": iso(self.valuation),
            "expiry": [iso(e) for e in self.expiry],
            "forward": self.forward.tolist(),
            "discount": self.discount.tolist(),
            "pairs": self.pairs.tolist(),
        }

    def __len__(self) -> int:
        return int(self.expiry.size)

    def __repr__(self) -> str:
        return f"ForwardCurve({len(self)} expiries, valuation {iso(self.valuation)})"

    def __str__(self) -> str:
        head = f"{'expiry':<10}  {'years':>7}  {'forward':>12}  {'discount':>10}  {'pairs':>5}"
        rows = [
            f"{iso(e):<10}  {t:>7.4f}  {f:>12.4f}  {d:>10.6f}  {n:>5d}"
            for e, t, f, d, n in zip(
                self.expiry, self.time, self.forward, self.discount, self.pairs, strict=True
            )
        ]
        return "\n".join([head, *rows])


@dataclass(frozen=True, slots=True, repr=False)
class ParityReport:
    r"""Call–put pairs whose bid–ask parity band excludes :math:`D(F - K)`.

    For European options at the same expiry and strike, Stoll (1969) put–call parity
    requires

    .. math::

        C^{\text{bid}} - P^{\text{ask}} \;\le\; D\,(F - K) \;\le\; C^{\text{ask}} - P^{\text{bid}}.

    Attributes:
        n_pairs: Total call–put pairs checked (strikes with both a call and a put quote).
        expiry: Expiry of each failing pair, in chronological then strike order.
        strike: Strike of each failing pair.
        call_row: Row of each failing call quote in the data the chain was built from.
        put_row: Row of each failing put quote in the data the chain was built from.
        gap: Signed distance from :math:`D(F - K)` to the nearer edge of the parity band
            in price units: positive when :math:`C^{\text{bid}} - P^{\text{ask}} > D(F - K)`,
            negative when :math:`C^{\text{ask}} - P^{\text{bid}} < D(F - K)`.
        tolerance: Allowed excursion outside the parity band, in price units.

    References:
        Stoll, H. R. (1969). The relationship between put and call option prices.
        *Journal of Finance*, 24(5), 801–824.
        https://doi.org/10.1111/j.1540-6261.1969.tb01694.x
    """

    n_pairs: int
    expiry: DatetimeArray
    strike: FloatArray
    call_row: IntArray
    put_row: IntArray
    gap: FloatArray
    tolerance: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "n_pairs", int(self.n_pairs))
        object.__setattr__(self, "expiry", read_only(as_datetime_array(self.expiry)))
        for name in ("strike", "gap"):
            object.__setattr__(
                self, name, read_only(np.asarray(getattr(self, name), dtype=np.float64))
            )
        for name in ("call_row", "put_row"):
            object.__setattr__(
                self, name, read_only(np.asarray(getattr(self, name), dtype=np.int64))
            )
        tol = float(self.tolerance)
        if not math.isfinite(tol) or tol < 0.0:
            raise ValueError(f"tolerance must be finite and non-negative; got {tol}.")
        object.__setattr__(self, "tolerance", tol)
        shapes = {
            self.expiry.shape,
            self.strike.shape,
            self.call_row.shape,
            self.put_row.shape,
            self.gap.shape,
        }
        if len(shapes) != 1 or self.gap.ndim != 1:
            raise ValueError("expiry, strike, call_row, put_row and gap must have one entry each.")

    @property
    def ok(self) -> bool:
        """``True`` when no pair lies outside its parity band beyond ``tolerance``."""
        return int(self.gap.size) == 0

    def to_dict(self) -> dict[str, Any]:
        """The report as plain Python types, ready for JSON. Dates are ISO 8601 strings."""
        return {
            "n_pairs": self.n_pairs,
            "ok": self.ok,
            "tolerance": self.tolerance,
            "expiry": [iso(e) for e in self.expiry],
            "strike": self.strike.tolist(),
            "call_row": self.call_row.tolist(),
            "put_row": self.put_row.tolist(),
            "gap": self.gap.tolist(),
        }

    def __repr__(self) -> str:
        return f"ParityReport(n_pairs={self.n_pairs}, n_failed={self.gap.size})"

    def __str__(self) -> str:
        n_bad = int(self.gap.size)
        head = f"Checked {self.n_pairs:,} pairs."
        if n_bad == 0:
            return head + " None lie outside their parity band."
        verb = "lies" if n_bad == 1 else "lie"
        lines = [
            f"  {iso(e)}  K={k:.6g}  call row {cr}, put row {pr}  gap={g:+.6g}"
            for e, k, cr, pr, g in zip(
                self.expiry, self.strike, self.call_row, self.put_row, self.gap, strict=True
            )
        ]
        return "\n".join([f"{head} {n_bad:,} {verb} outside their parity band:", *lines])


def forwards(chain: OptionChain, *, rate: float | None = None) -> ForwardCurve:
    r"""Forward and discount factor per expiry, from put–call parity.

    For each expiry, the call and put quoted at the same strikes are paired, and
    :math:`C - P = DF - DK` is fitted to their mids by Huber regression, with each
    pair's residual scaled by half the width of its parity band (see the module
    notes). Pairs that sit inside their band all count fully; a pair far outside it
    cannot drag the line away.

    Args:
        chain: The quotes, preferably cleaned first with :meth:`OptionChain.clean`.
            Quotes without a finite bid and ask are left out.
        rate: A continuously compounded rate to fix the discount factor at
            :math:`e^{-rT}`, if you know it. Then only the forward is fitted, and one
            pair per expiry is enough. ``None`` (the default) fits both, which needs
            two strikes per expiry.

    Returns:
        A :class:`ForwardCurve` with one entry for every expiry in the chain.

    Raises:
        ValueError: if the chain quotes the same expiry, strike and kind twice. Clean
            it first.

    Examples:
        Prices from a forward of 4,850 and a discount factor of 0.99 give both back:

        >>> import numpy as np
        >>> import vollum as vl
        >>> strikes = np.array([4700.0, 4800.0, 4900.0, 5000.0])
        >>> call = vl.black76_price(4850.0, strikes, 0.25, 0.18, discount=0.99)
        >>> put = vl.black76_price(4850.0, strikes, 0.25, 0.18, discount=0.99, kind="put")
        >>> chain = vl.OptionChain.from_arrays(
        ...     valuation="2027-01-15",
        ...     expiry="2027-04-16",
        ...     strike=np.repeat(strikes, 2),
        ...     kind=["call", "put"] * 4,
        ...     bid=np.column_stack([call, put]).ravel() - 0.5,
        ...     ask=np.column_stack([call, put]).ravel() + 0.5,
        ... )
        >>> curve = vl.forwards(chain)
        >>> round(float(curve.forward[0]), 9), round(float(curve.discount[0]), 12)
        (4850.0, 0.99)
    """
    expiries = chain.expiries
    n_groups = expiries.size
    time = year_fraction(chain.valuation, expiries)
    group, strike, diff, band = _pairs(chain, expiries)
    pairs = np.bincount(group, minlength=n_groups).astype(np.int64)

    if rate is None:
        intercept, discount = _huber_line(group, strike, diff, band, n_groups)
        enough = pairs >= 2
    else:
        discount = np.exp(-float(rate) * time)
        intercept = _huber_location(group, diff + discount[group] * strike, band, n_groups)
        enough = pairs >= 1
    with np.errstate(divide="ignore", invalid="ignore"):
        forward = intercept / discount
    good = enough & np.isfinite(forward) & (forward > 0.0) & np.isfinite(discount)
    good &= discount > 0.0
    return ForwardCurve(
        valuation=chain.valuation,
        expiry=expiries,
        forward=np.where(good, forward, np.nan),
        discount=np.where(good, discount, np.nan),
        pairs=pairs,
    )


def check_parity(
    chain: OptionChain,
    curve: ForwardCurve,
    *,
    tolerance: float = 0.0,
) -> ParityReport:
    r"""Pairs whose parity band does not contain :math:`D(F - K)` at their expiry.

    For European options only, put–call parity (Stoll, 1969) implies that every strike
    quoted with both a call and a put satisfies

    .. math::

        C^{\text{bid}} - P^{\text{ask}} \;\le\; D\,(F - K) \;\le\; C^{\text{ask}} - P^{\text{bid}},

    with :math:`F` and :math:`D` from ``curve.at(expiry)``. Unpaired quotes and quotes
    missing a finite bid or ask are skipped. A pair fails when :math:`D(F - K)` lies
    outside the band by more than ``tolerance`` (in price units); ``gap`` is the signed
    distance in price units from :math:`D(F - K)` to the nearer edge of the band.

    Args:
        chain: The quotes, preferably cleaned first with :meth:`OptionChain.clean`.
        curve: A forward curve giving ``F`` and ``D`` per expiry.
        tolerance: Allowed excursion outside the parity band, in price units.

    Returns:
        A :class:`ParityReport` listing any failing pairs and their signed gaps.

    Raises:
        ValueError: if ``tolerance`` is negative or non-finite, or if the chain quotes
            the same expiry, strike and kind more than once. Clean it first.

    References:
        Stoll, H. R. (1969). The relationship between put and call option prices.
        *Journal of Finance*, 24(5), 801–824.
        https://doi.org/10.1111/j.1540-6261.1969.tb01694.x
    """
    tol = float(tolerance)
    if not math.isfinite(tol) or tol < 0.0:
        raise ValueError(f"tolerance must be finite and non-negative; got {tol}.")
    exp_s, strike, put_bid, put_ask, call_bid, call_ask, put_row, call_row, _, _, _, _ = (
        _match_pairs(chain)
    )
    expiry = exp_s.astype("datetime64[s]")
    forward, discount = curve.at(expiry)
    target = discount * (forward - strike)
    low = call_bid - put_ask
    high = call_ask - put_bid
    gap = np.where(target < low, low - target, np.where(target > high, high - target, 0.0))
    finite = np.isfinite(target)
    bad = finite & (np.abs(gap) > tol)
    return ParityReport(
        n_pairs=int(np.count_nonzero(finite)),
        expiry=expiry[bad],
        strike=strike[bad],
        call_row=call_row[bad],
        put_row=put_row[bad],
        gap=gap[bad],
        tolerance=tol,
    )


def _match_pairs(
    chain: OptionChain,
) -> tuple[
    IntArray,
    FloatArray,
    FloatArray,
    FloatArray,
    FloatArray,
    FloatArray,
    IntArray,
    IntArray,
    FloatArray,
    FloatArray,
    FloatArray,
    FloatArray,
]:
    """Matched put–call pairs sorted by (expiry, strike), checking for duplicates."""
    usable = np.isfinite(chain.bid) & np.isfinite(chain.ask) & ~np.isnat(chain.expiry)
    exp = chain.expiry[usable].astype(np.int64)
    k, kind = chain.strike[usable], chain.kind[usable]
    bid, ask = chain.bid[usable], chain.ask[usable]
    mid, spread = chain.mid[usable], chain.spread[usable]
    row = chain.row[usable]

    order = np.lexsort((kind, k, exp))  # puts (-1) sort before calls (+1)
    exp = exp[order]
    k, kind = k[order], kind[order]
    bid, ask = bid[order], ask[order]
    mid, spread = mid[order], spread[order]
    row = row[order]

    same_key = (exp[1:] == exp[:-1]) & (k[1:] == k[:-1])
    if np.any(same_key & (kind[1:] == kind[:-1])):
        raise ValueError(
            "The chain quotes the same expiry, strike and kind more than once. "
            "Call chain.clean() first, which keeps the first of each."
        )
    put_then_call = np.flatnonzero(same_key & (kind[:-1] < 0.0) & (kind[1:] > 0.0))
    put, call = put_then_call, put_then_call + 1
    return (
        exp[call],
        k[call],
        bid[put],
        ask[put],
        bid[call],
        ask[call],
        row[put],
        row[call],
        mid[put],
        mid[call],
        spread[put],
        spread[call],
    )


def _pairs(
    chain: OptionChain, expiries: DatetimeArray
) -> tuple[IntArray, FloatArray, FloatArray, FloatArray]:
    """Group index, strike, call-minus-put mid and half parity band for each pair."""
    exp_s, strike, _, _, _, _, _, _, put_mid, call_mid, put_spread, call_spread = _match_pairs(
        chain
    )
    group = np.searchsorted(expiries.astype(np.int64), exp_s).astype(np.int64)
    diff = call_mid - put_mid
    band = 0.5 * (np.abs(call_spread) + np.abs(put_spread))
    band = np.maximum(band, _BAND_FLOOR * strike)
    return group, strike, diff, band


def _huber_weights(residual: FloatArray, band: FloatArray) -> FloatArray:
    """IRLS weights for Huber's loss with its corner at one band width."""
    scaled = np.abs(residual) / band
    return np.minimum(1.0, 1.0 / np.maximum(scaled, 1e-300)) / (band * band)


def _huber_line(
    group: IntArray, x: FloatArray, y: FloatArray, band: FloatArray, n: int
) -> tuple[FloatArray, FloatArray]:
    """Fit ``y = A - D x`` per group; return ``(A, D)``. NaN for groups with < 2 points."""
    weight = 1.0 / (band * band)
    intercept = np.full(n, np.nan)
    slope = np.full(n, np.nan)
    for _ in range(_MAX_ITERATIONS):
        sw = np.bincount(group, weight, minlength=n)
        with np.errstate(divide="ignore", invalid="ignore"):
            x_bar = np.bincount(group, weight * x, minlength=n) / sw
            y_bar = np.bincount(group, weight * y, minlength=n) / sw
            dx, dy = x - x_bar[group], y - y_bar[group]
            sxx = np.bincount(group, weight * dx * dx, minlength=n)
            sxy = np.bincount(group, weight * dx * dy, minlength=n)
            new_slope = np.where(sxx > 0.0, -sxy / sxx, np.nan)
            new_intercept = y_bar + new_slope * x_bar
        settled = _settled(new_intercept, intercept) & _settled(new_slope, slope)
        intercept, slope = new_intercept, new_slope
        if np.all(settled):
            break
        weight = _huber_weights(y - intercept[group] + slope[group] * x, band)
    return intercept, slope


def _huber_location(group: IntArray, y: FloatArray, band: FloatArray, n: int) -> FloatArray:
    """Huber M-estimate of the centre of ``y`` per group. NaN for empty groups."""
    weight = 1.0 / (band * band)
    centre = np.full(n, np.nan)
    for _ in range(_MAX_ITERATIONS):
        with np.errstate(divide="ignore", invalid="ignore"):
            new_centre = np.bincount(group, weight * y, minlength=n) / np.bincount(
                group, weight, minlength=n
            )
        settled = _settled(new_centre, centre)
        centre = new_centre
        if np.all(settled):
            break
        weight = _huber_weights(y - centre[group], band)
    return centre


def _settled(new: FloatArray, old: FloatArray) -> BoolArray:
    both_nan = np.isnan(new) & np.isnan(old)
    with np.errstate(invalid="ignore"):
        return both_nan | (np.abs(new - old) <= _TOLERANCE * np.abs(new))
