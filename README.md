<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/readme/hero-dark.svg">
  <img alt="Vollum: arbitrage-free volatility surfaces, in a few lines of Python" src="assets/readme/hero-light.svg" width="100%">
</picture>

[![Tests](https://img.shields.io/github/actions/workflow/status/SrikarNarra16/vollum/ci.yml?branch=main&style=flat-square&label=tests&labelColor=16131A&color=4A0F1D)](https://github.com/SrikarNarra16/vollum/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.12%20%7C%203.13%20%7C%203.14-4A0F1D?style=flat-square&labelColor=16131A)](pyproject.toml)
[![License](https://img.shields.io/badge/license-BSD--3--Clause-4A0F1D?style=flat-square&labelColor=16131A)](LICENSE)
[![Types](https://img.shields.io/badge/types-mypy%20strict-4A0F1D?style=flat-square&labelColor=16131A)](pyproject.toml)
[![Lint](https://img.shields.io/badge/lint-ruff-4A0F1D?style=flat-square&labelColor=16131A)](pyproject.toml)
[![Status](https://img.shields.io/badge/status-pre--release-B89155?style=flat-square&labelColor=16131A)](CHANGELOG.md)

Vollum turns a raw option chain into an implied-volatility surface that is free
of static arbitrage, checks any surface you give it, and draws the result in a
style fit for a research note. It is written in NumPy and SciPy, typed
throughout, and tested against published values and arbitrary-precision
references.

**Status.** Vollum is in its first weeks and not yet on PyPI. The pricing,
Greeks and implied-volatility layer is done and tested; surface fitting and
arbitrage checks come next. See the [roadmap](#roadmap).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/readme/divider-dark.svg">
  <img alt="" src="assets/readme/divider-light.svg" width="100%">
</picture>

## What works today

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/readme/pipeline-dark.svg">
  <img alt="Seven steps from quotes to a surface. Step four, implied volatility, is built and tested; the rest ships with version 0.1." src="assets/readme/pipeline-light.svg" width="100%">
</picture>

- **Prices** for European calls and puts under Black–Scholes–Merton (spot, rate,
  dividend yield) and Black-76 (forward, discount factor), for any broadcastable
  array of inputs.
- **Greeks** for both models: delta, gamma, vega, theta, rho, vanna and volga.
- **Implied volatility** with Peter Jäckel's "Let's Be Rational": two
  Householder steps from a rational first guess. Every answer is then checked
  against its own price, and any point the check cannot certify is solved
  again by bisection, so a bad input never returns a plausible-looking wrong
  number.
- **Clear failures.** A price below intrinsic value or above the no-arbitrage
  maximum has no implied volatility. Vollum returns `nan` for it, or, with
  `on_error="raise"`, tells you how many prices failed, why, and where the first
  one is.
- **A chart style** for Matplotlib that follows the Vollum design language.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/readme/divider-dark.svg">
  <img alt="" src="assets/readme/divider-light.svg" width="100%">
</picture>

## Accuracy

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/readme/accuracy-dark.svg">
  <img alt="Scatter of 1,200 round-trip implied volatility errors, all far below the 1e-12 test tolerance" src="assets/readme/accuracy-light.svg" width="100%">
</picture>

These claims are what the test suite checks on every commit, on Linux, macOS
and Windows.

| What is checked | Against | Tolerance |
| --- | --- | --- |
| Normalized Black price | `mpmath` at 60 digits, all four regions of the method | 16 (1 + h² + t²) ε |
| Textbook prices and Greeks | Hull, Haug | 4 decimal places, as printed |
| Price → vol → price | the original price | relative 1e-12 |
| Vol from a 60-digit reference price | `mpmath` root finding | relative 1e-13 |
| Greeks | Richardson finite differences | relative 1e-7 (first order), 1e-5 (second) |
| Implied vol of a 10,000-option chain | the vols it was priced from | relative 1e-12, in one call |

Here ε is machine epsilon, and h and t are the scaled moneyness and volatility
of Jäckel's paper. Property tests draw thousands of random inputs per run
across strikes, maturities and volatilities that span many orders of magnitude.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/readme/divider-dark.svg">
  <img alt="" src="assets/readme/divider-light.svg" width="100%">
</picture>

## Install

Vollum needs Python 3.12 or later. Until the first release, install it from a
clone:

```sh
git clone https://github.com/SrikarNarra16/vollum.git
cd vollum
uv sync                      # or: pip install -e ".[plot]"
```

## Quickstart

```python
import numpy as np
import vollum

# Hull, Options, Futures and Other Derivatives, example 15.6
vollum.black_scholes_price(42.0, 40.0, 0.5, 0.2, rate=0.1, kind="call")
# 4.7594

greeks = vollum.black_scholes_greeks(42.0, 40.0, 0.5, 0.2, rate=0.1)
greeks.delta, greeks.gamma
# 0.7791, 0.0500

# A whole chain at once: strikes across, expiries down
strikes = np.linspace(80.0, 120.0, 9)
expiries = np.array([[0.25], [0.5], [1.0]])
vols = 0.2 + 0.1 * ((strikes - 100.0) / 100.0) ** 2
prices = vollum.black76_price(100.0, strikes, expiries, vols, discount=0.98, kind="put")

recovered = vollum.implied_vol_black76(prices, 100.0, strikes, expiries, discount=0.98, kind="put")
np.abs(recovered - vols).max()
# about 2e-16
```

Charts pick up the house style inside one `with` block:

```python
import matplotlib.pyplot as plt
import vollum.plot

with vollum.plot.style():  # or style(dark=True)
    fig, ax = plt.subplots()
    ax.plot(strikes, vols)
    ax.set_title("The smile is steepest at the shortest expiry")
```

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/readme/divider-dark.svg">
  <img alt="" src="assets/readme/divider-light.svg" width="100%">
</picture>

## Roadmap

| Version | What it adds |
| --- | --- |
| 0.1 Core | Prices, Greeks and implied vol (done); chain cleaning and forwards; SVI per expiry and SSVI across expiries; butterfly and calendar arbitrage checks; risk-neutral density; smile, heatmap and density charts; docs |
| 0.2 Models | SABR, extended SSVI, data loaders, Polars support |
| 0.3 Dynamics | Heston calibration, Dupire local volatility, an optional Numba backend, conda-forge |
| 0.4 Products | Variance swaps, a VIX-style index, sticky-strike and sticky-delta scenarios |
| 1.0 Stable | A frozen API, complete docs, a deprecation policy and a paper for the Journal of Open Source Software |

Out of scope: exotic pricing, market-data services, paid data and trading systems.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/readme/divider-dark.svg">
  <img alt="" src="assets/readme/divider-light.svg" width="100%">
</picture>

## Contributing

Vollum is built to be easy to contribute to. Setup is one command, every
`good first issue` names the files to touch and the test to write, and every
pull request gets a first review within 48 hours. Start with
[CONTRIBUTING.md](CONTRIBUTING.md).

## Citing Vollum

If Vollum helps your research, please cite it using
[CITATION.cff](CITATION.cff); GitHub's "Cite this repository" button formats it
for you. Please also cite the method you relied on:

- P. Jäckel, "Let's Be Rational", *Wilmott* 2015(75), 40–53, 2015.
  [doi:10.1002/wilm.10395](https://doi.org/10.1002/wilm.10395)
- J. Gatheral and A. Jacquier, "Arbitrage-free SVI volatility surfaces",
  *Quantitative Finance* 14(1), 59–71, 2014.
  [doi:10.1080/14697688.2013.819986](https://doi.org/10.1080/14697688.2013.819986)

## License

BSD 3-Clause. See [LICENSE](LICENSE).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/readme/divider-dark.svg">
  <img alt="" src="assets/readme/divider-light.svg" width="100%">
</picture>

<sub>Vollum is set in Source Serif 4 and IBM Plex. Its artwork is drawn by <code>scripts/render_readme_art.py</code>; the accuracy chart is recomputed by the library each time it runs.</sub>
