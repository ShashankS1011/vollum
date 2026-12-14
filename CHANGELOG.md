# Changelog

Every change a user could notice is listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and Vollum uses
[semantic versioning](https://semver.org/spec/v2.0.0.html) from 1.0 onward.

## Unreleased

### Added

- Black–Scholes–Merton and Black-76 prices for calls and puts, vectorized over
  any broadcastable inputs.
- First- and second-order Greeks for both models: delta, gamma, vega, theta,
  rho, vanna and volga, returned together as a `Greeks` record.
- Implied volatility for both models with Jäckel's "Let's Be Rational": two
  Householder steps from a rational initial guess, then a residual check, with
  bisection for any point the check does not certify.
- `on_error="raise"` on the implied-vol functions, which names how many prices
  have no volatility and why.
- The Vollum chart style for Matplotlib, `vollum.plot.style()`, in light and
  night editions, with the `vollum_surface` and `vollum_violation` color ramps.
