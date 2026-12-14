"""Shared fixtures: high-precision references and Hypothesis profiles."""

from __future__ import annotations

import os

import mpmath as mp
from hypothesis import HealthCheck, settings

settings.register_profile("default", max_examples=200, deadline=None)
settings.register_profile(
    "ci", max_examples=1_000, deadline=None, suppress_health_check=[HealthCheck.too_slow]
)
settings.register_profile("dev", max_examples=50, deadline=None)
settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "default"))

mp.mp.dps = 60
EPS = 2.0**-52


def mp_normalized_black(x: float, s: float) -> mp.mpf:
    """b(x, s) in 60-digit arithmetic, straight from the definition."""
    xm, sm = mp.mpf(x), mp.mpf(s)
    if sm == 0:
        return max(mp.e ** (xm / 2) - mp.e ** (-xm / 2), mp.mpf(0))
    return mp.ncdf(xm / sm + sm / 2) * mp.e ** (xm / 2) - mp.ncdf(xm / sm - sm / 2) * mp.e ** (
        -xm / 2
    )


def mp_black76(f: float, k: float, t: float, vol: float, d: float, call: bool) -> mp.mpf:
    """Discounted Black-76 price in 60-digit arithmetic."""
    fm, km, tm, vm, dm = map(mp.mpf, (f, k, t, vol, d))
    s = vm * mp.sqrt(tm)
    d1 = mp.log(fm / km) / s + s / 2
    d2 = d1 - s
    if call:
        return dm * (fm * mp.ncdf(d1) - km * mp.ncdf(d2))
    return dm * (km * mp.ncdf(-d2) - fm * mp.ncdf(-d1))
