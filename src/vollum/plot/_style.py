"""The Matplotlib style sheet, the night palette and the color ramps."""

from __future__ import annotations

from contextlib import contextmanager
from importlib.resources import as_file, files
from typing import TYPE_CHECKING, Any

from vollum.plot._tokens import DARK, LIGHT, SURFACE_RAMP, VIOLATION_RAMP

if TYPE_CHECKING:
    from collections.abc import Iterator

try:
    import matplotlib as mpl
    import matplotlib.style as mplstyle
    from cycler import cycler
    from matplotlib.colors import LinearSegmentedColormap
except ImportError as exc:  # pragma: no cover - exercised only without the extra
    raise ImportError(
        'vollum.plot needs Matplotlib. Install it with: pip install "vollum[plot]"'
    ) from exc

STYLE_PATH = files("vollum.plot") / "vollum.mplstyle"
"""Location of the light style sheet inside the installed package."""

SURFACE_CMAP = "vollum_surface"
VIOLATION_CMAP = "vollum_violation"
_LEVELS = 511


def palette(*, dark: bool = False) -> dict[str, str]:
    """Return the house colors by role: ``oxblood`` for the model, ``ink`` for the market.

    Args:
        dark: Return the night palette.
    """
    return dict(DARK if dark else LIGHT)


def register_colormaps() -> None:
    """Register ``vollum_surface`` (sequential) and ``vollum_violation`` (diverging).

    Safe to call more than once.
    """
    for name, colors in ((SURFACE_CMAP, SURFACE_RAMP), (VIOLATION_CMAP, VIOLATION_RAMP)):
        if name not in mpl.colormaps:
            # An odd number of levels puts the diverging midpoint exactly on zero.
            cmap = LinearSegmentedColormap.from_list(name, list(colors), N=_LEVELS)
            mpl.colormaps.register(cmap)


@contextmanager
def style(*, dark: bool = False) -> Iterator[None]:
    """Apply the house style inside a ``with`` block.

    Args:
        dark: Use the night palette, for dark-mode docs and slides.

    Yields:
        Nothing; Matplotlib's settings are restored on exit.
    """
    register_colormaps()
    with as_file(STYLE_PATH) as path, mplstyle.context(str(path)):
        mpl.rcParams["image.cmap"] = SURFACE_CMAP
        if dark:
            _apply_night()
        yield


def _apply_night() -> None:
    c = DARK
    night: dict[str, Any] = {
        "figure.facecolor": c["paper"],
        "figure.edgecolor": c["paper"],
        "savefig.facecolor": c["paper"],
        "savefig.edgecolor": c["paper"],
        "axes.facecolor": c["paper"],
        "axes.edgecolor": c["ink"],
        "axes.titlecolor": c["ink"],
        "text.color": c["ink"],
        "axes.labelcolor": c["muted"],
        "xtick.color": c["muted"],
        "ytick.color": c["muted"],
        "xtick.labelcolor": c["muted"],
        "ytick.labelcolor": c["muted"],
        "legend.labelcolor": c["muted"],
        "grid.color": c["rule"],
        "patch.facecolor": c["brass"],
        "axes.prop_cycle": cycler(
            color=[c["oxblood"], c["ink"], c["prussian"], c["brass_deep"]],
            linestyle=["-", "--", ":", "-."],
        ),
    }
    for key, value in night.items():
        mpl.rcParams[key] = value  # type: ignore[index]  # stubs only take literal keys
