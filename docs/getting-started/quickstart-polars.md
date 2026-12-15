---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
---

# Quickstart with Polars

This short variant runs the same workflow as the [quickstart](quickstart.md) using only
Polars and NumPy, with no pandas dependency.

## Read and clean a chain

```{code-cell} ipython3
import datetime as dt
from importlib import resources

import polars as pl

import vollum as vl
from vollum.data import SAMPLE_VALUATION

path = resources.files("vollum.data") / "sample_chain.csv"
frame = pl.read_csv(path, try_parse_dates=True)
chain = vl.OptionChain.from_frame(frame, valuation=SAMPLE_VALUATION)
chain = chain.clean(max_age=dt.timedelta(minutes=15))
print(chain.report)
```

## Fit an SSVI surface

```{code-cell} ipython3
curve = vl.forwards(chain)
vols = vl.implied_vol(chain, curve)
surface = vl.fit_ssvi(vols)
print(surface)
for strike in (4600.0, 4800.0, 5000.0):
    print(f"K={strike:.0f}: {surface.vol(strike, '2027-05-21'):.4f}")
```

## Return a Polars data frame

`OptionChain.to_frame()` defaults to `"pandas"` when called without arguments, because
pandas is the most common downstream choice. Pass `backend="polars"` whenever you want a
Polars `DataFrame` back so Vollum never imports pandas:

```{code-cell} ipython3
chain.to_frame(backend="polars")
```
