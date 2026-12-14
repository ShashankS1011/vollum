"""Render the social preview card that GitHub shows when the repository is shared.

The banner is an oxblood field with the Vollum wordmark and a ridgeline of
implied-volatility smiles drawn in gilt. The smiles come from an SSVI surface
(Gatheral and Jacquier, "Arbitrage-free SVI volatility surfaces", Quantitative
Finance 14(1), 2014, doi:10.1080/14697688.2013.819986) whose parameters meet
the paper's sufficient condition against butterfly arbitrage, eta * (1 + |rho|) <= 2,
so even the decoration is a surface Vollum would accept.

The text is drawn into the picture, so the README looks the same everywhere.
That needs the real typefaces: put these files in ``assets/fonts/`` first
(both families are free under the SIL Open Font License):

    SourceSerif4-Semibold.ttf   (Source Serif 4, from Adobe's GitHub releases)
    IBMPlexSans-Regular.ttf     (IBM Plex, from IBM's GitHub releases)

Then run:

    uv run python scripts/render_banner.py

It writes ``assets/social-preview.png`` at 1280 x 640 pixels, the size GitHub
asks for. Upload it under Settings, General, Social preview. (The animated
README artwork comes from ``scripts/render_readme_art.py``.)
``--preview`` renders with whatever serif and sans the machine has, into a
directory you choose, for checking the layout only; never commit a preview.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[1]
FONTS = ROOT / "assets" / "fonts"
SERIF_FILE = FONTS / "SourceSerif4-Semibold.ttf"
SANS_FILE = FONTS / "IBMPlexSans-Regular.ttf"

# Display size in CSS pixels; the PNG is rendered at twice this.
WIDTH, HEIGHT, SCALE = 1280, 640, 1

# From docs/design/tokens.css.
EDITIONS = {
    "social-preview": {
        "field": "#4A0F1D",
        "text": "#F7F5F1",
        "line": "#E2C48F",
        "quiet": "#B89155",
    },
}

# SSVI with a power-law phi. eta * (1 + |rho|) = 1.92 <= 2: no butterfly arbitrage.
RHO, ETA, GAMMA = -0.6, 1.2, 0.5
ATM_VOL = 0.2
EXPIRIES = np.array([0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0])
# Each smile is drawn at this fraction of its height so the ridges stay distinct.
AMPLITUDE = 0.55


def ssvi_total_variance(k: np.ndarray, theta: float) -> np.ndarray:
    """SSVI total implied variance w(k, theta), as defined by Gatheral and Jacquier (2014)."""
    phi = ETA * theta**-GAMMA * (1 + theta) ** (GAMMA - 1)
    return 0.5 * theta * (1 + RHO * phi * k + np.sqrt((phi * k + RHO) ** 2 + 1 - RHO**2))


def _font(path: Path, fallback: str, *, preview: bool) -> font_manager.FontProperties:
    if path.exists():
        return font_manager.FontProperties(fname=path)
    if preview:
        return font_manager.FontProperties(
            family=[fallback], weight="semibold" if fallback == "serif" else "normal"
        )
    sys.exit(f"Missing {path.relative_to(ROOT)}. See the instructions at the top of this script.")


def render(edition: str, out: Path, *, preview: bool) -> None:
    """Draw one edition of the banner to ``out``."""
    c = EDITIONS[edition]
    serif = _font(SERIF_FILE, "serif", preview=preview)
    sans = _font(SANS_FILE, "sans-serif", preview=preview)

    fig = plt.figure(figsize=(WIDTH / 100, HEIGHT / 100), dpi=100 * SCALE)
    fig.patch.set_facecolor(c["field"])

    # Ridgeline of smiles on the right, nearest expiry at the front (bottom).
    ax = fig.add_axes((0.5, 0.12, 0.46, 0.66))
    ax.set_facecolor(c["field"])
    ax.set_axis_off()
    k = np.linspace(-0.32, 0.3, 400)
    step = 0.026
    for i, t in enumerate(EXPIRIES):
        vol = np.sqrt(ssvi_total_variance(k, ATM_VOL**2 * t) / t)
        base = i * step
        y = AMPLITUDE * (vol - ATM_VOL) + base
        # Mask the ridges behind so each smile reads as a separate line.
        ax.fill_between(k, base - 0.2, y, color=c["field"], zorder=len(EXPIRIES) - i)
        front = i == 0
        ax.plot(
            k,
            y,
            color=c["line"] if front else c["quiet"],
            linewidth=1.6 if front else 0.9,
            alpha=1.0 if front else 0.55 + 0.04 * (len(EXPIRIES) - i),
            zorder=len(EXPIRIES) - i + 0.5,
            solid_capstyle="round",
        )
    ax.set_xlim(k[0], k[-1] + 0.05)
    ax.set_ylim(-0.06, len(EXPIRIES) * step + 0.07)

    # Wordmark and line on the left, on the 8px baseline grid.
    left = 64 / WIDTH
    fig.add_artist(plt.Line2D([left, 1 - left], [0.86, 0.86], color=c["quiet"], linewidth=1))
    fig.text(
        left,
        0.89,
        "Quantitative finance in Python",
        fontproperties=sans,
        fontsize=13,
        color=c["line"],
        va="baseline",
    )
    fig.text(
        left, 0.50, "Vollum", fontproperties=serif, fontsize=96, color=c["text"], va="baseline"
    )
    for i, line in enumerate(
        ("Arbitrage-free volatility", "surfaces, in a few lines", "of Python.")
    ):
        fig.text(
            left,
            0.38 - 0.07 * i,
            line,
            fontproperties=sans,
            fontsize=24,
            color=c["line"],
            va="baseline",
        )

    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor=c["field"], dpi=100 * SCALE)
    plt.close(fig)


def main() -> None:
    """Render both editions."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--preview",
        type=Path,
        metavar="DIR",
        help="render with fallback fonts into DIR, for checking the layout only",
    )
    args = parser.parse_args()
    target = args.preview or ROOT / "assets"
    for edition in EDITIONS:
        out = target / f"{edition}.png"
        render(edition, out, preview=args.preview is not None)
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
