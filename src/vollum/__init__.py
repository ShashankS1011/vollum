"""Vollum: arbitrage-free implied volatility surfaces for Python.

Version 0.1 is being built in the open. This release contains the pricing core:
Black-76 and Black–Scholes prices and Greeks, and vectorized implied volatility by
Jäckel's "Let's Be Rational" with a bracketed fallback.

Examples:
    >>> import vollum as vl
    >>> price = vl.black76_price(4812.5, 5000.0, 0.25, 0.18, discount=0.99)
    >>> round(float(vl.implied_vol_black76(price, 4812.5, 5000.0, 0.25, discount=0.99)), 12)
    0.18
"""

from vollum._normalized import normalized_black, normalized_vega
from vollum.black import (
    Greeks,
    black76_greeks,
    black76_price,
    black_scholes_greeks,
    black_scholes_price,
)
from vollum.iv import (
    ImpliedVolError,
    implied_vol_black76,
    implied_vol_black_scholes,
    normalized_implied_vol,
)

__version__ = "0.1.0.dev0"

__all__ = [
    "Greeks",
    "ImpliedVolError",
    "__version__",
    "black76_greeks",
    "black76_price",
    "black_scholes_greeks",
    "black_scholes_price",
    "implied_vol_black76",
    "implied_vol_black_scholes",
    "normalized_black",
    "normalized_implied_vol",
    "normalized_vega",
]
