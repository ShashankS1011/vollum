"""Charts in the Vollum house style.

Needs Matplotlib, from the optional extra: ``pip install "vollum[plot]"``. Importing
this module is the only thing in Vollum that imports Matplotlib.

Version 0.1 will add ``smile``, ``heatmap`` and ``density`` here. For now it ships the
house style, so that any chart can follow the design language:

    >>> import matplotlib.pyplot as plt
    >>> import vollum.plot
    >>> with vollum.plot.style():
    ...     fig, ax = plt.subplots()
    ...     _ = ax.plot([0.1, 0.2], [0.21, 0.19], label="SSVI fit")
    >>> plt.close(fig)
"""

from vollum.plot._style import STYLE_PATH, palette, register_colormaps, style
from vollum.plot._tokens import DARK, LIGHT, SURFACE_RAMP, VIOLATION_RAMP

__all__ = [
    "DARK",
    "LIGHT",
    "STYLE_PATH",
    "SURFACE_RAMP",
    "VIOLATION_RAMP",
    "palette",
    "register_colormaps",
    "style",
]
