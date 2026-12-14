"""The chart style follows the design tokens and renders a chart."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

mpl = pytest.importorskip("matplotlib")
mpl.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import to_hex  # noqa: E402

import vollum.plot  # noqa: E402
from vollum.plot import _tokens  # noqa: E402

TOKENS_CSS = Path(__file__).resolve().parents[1] / "docs" / "design" / "tokens.css"
NAMES = {
    "paper": "paper",
    "panel": "panel",
    "ink": "ink",
    "muted": "muted",
    "rule": "rule",
    "oxblood": "oxblood",
    "brass": "brass",
    "gilt": "gilt",
    "brass-deep": "brass_deep",
    "prussian": "prussian",
    "signal": "signal",
}
# Charts draw the model in the oxblood text tint on the night page, because the oxblood
# surface color has too little contrast against it to carry a line.
NIGHT_CHART_EXCEPTIONS = {"oxblood"}


def _css() -> str:
    if not TOKENS_CSS.exists():  # pragma: no cover - only in an sdist without docs
        pytest.skip("docs/design/tokens.css is not in this checkout")
    return TOKENS_CSS.read_text(encoding="utf-8")


def _light_and_night() -> dict[str, tuple[str, str | None]]:
    found: dict[str, tuple[str, str | None]] = {}
    pattern = re.compile(r"--vl-([a-z-]+):\s*(#[0-9A-Fa-f]{6});(?:\s*/\*[^*]*?(#[0-9A-Fa-f]{6}))?")
    for name, light, night in pattern.findall(_css()):
        found[name] = (light.upper(), night.upper() or None)
    return found


def _ramp(name: str) -> tuple[str, ...]:
    match = re.search(rf"--vl-{name}:\s*([^;]+);", _css())
    assert match is not None, f"--vl-{name} is missing from tokens.css"
    return tuple(c.strip().upper() for c in match.group(1).split(","))


def test_light_palette_matches_tokens() -> None:
    css = _light_and_night()
    for css_name, key in NAMES.items():
        assert _tokens.LIGHT[key] == css[css_name][0], css_name


def test_night_palette_matches_tokens() -> None:
    css = _light_and_night()
    for css_name, key in NAMES.items():
        if key in NIGHT_CHART_EXCEPTIONS:
            continue
        night = css[css_name][1] or css[css_name][0]
        assert _tokens.DARK[key] == night, css_name


def test_ramps_match_tokens() -> None:
    assert _ramp("ramp") == _tokens.SURFACE_RAMP
    assert _ramp("diverging") == _tokens.VIOLATION_RAMP


def test_style_sheet_matches_tokens() -> None:
    sheet = vollum.plot.STYLE_PATH.read_text(encoding="utf-8")
    for color in re.findall(r"\b([0-9A-F]{6})\b", sheet):
        assert f"#{color}" in _tokens.LIGHT.values(), f"#{color} is not a light token"


def test_style_applies_and_restores() -> None:
    before = dict(mpl.rcParams)
    with vollum.plot.style():
        assert to_hex(mpl.rcParams["axes.facecolor"]).upper() == _tokens.LIGHT["paper"]
        cycle = mpl.rcParams["axes.prop_cycle"].by_key()
        assert to_hex(cycle["color"][0]).upper() == _tokens.LIGHT["oxblood"]
        assert len(set(cycle["linestyle"])) == len(cycle["linestyle"])
        assert mpl.rcParams["axes.grid.axis"] == "y"
        assert not mpl.rcParams["legend.frameon"]
        assert mpl.rcParams["font.size"] >= 10.5
        assert mpl.rcParams["image.cmap"] == "vollum_surface"
    assert mpl.rcParams["axes.facecolor"] == before["axes.facecolor"]


def test_night_style() -> None:
    with vollum.plot.style(dark=True):
        assert to_hex(mpl.rcParams["figure.facecolor"]).upper() == _tokens.DARK["paper"]
        assert to_hex(mpl.rcParams["text.color"]).upper() == _tokens.DARK["ink"]
        cycle = mpl.rcParams["axes.prop_cycle"].by_key()
        assert to_hex(cycle["color"][0]).upper() == _tokens.DARK["oxblood"]


def test_colormaps_registered() -> None:
    vollum.plot.register_colormaps()
    vollum.plot.register_colormaps()  # second call is a no-op
    surface = mpl.colormaps["vollum_surface"]
    violation = mpl.colormaps["vollum_violation"]
    assert to_hex(surface(0.0)).upper() == _tokens.SURFACE_RAMP[0]
    assert to_hex(surface(1.0)).upper() == _tokens.SURFACE_RAMP[-1]
    assert to_hex(violation(0.5)).upper() == _tokens.VIOLATION_RAMP[3]


def test_palette_returns_copies() -> None:
    light = vollum.plot.palette()
    light["ink"] = "#000000"
    assert vollum.plot.palette()["ink"] == _tokens.LIGHT["ink"]
    assert vollum.plot.palette(dark=True)["paper"] == _tokens.DARK["paper"]


@pytest.mark.parametrize("dark", [False, True])
def test_renders_a_chart(tmp_path: Path, dark: bool) -> None:
    with vollum.plot.style(dark=dark):
        fig, ax = plt.subplots()
        ax.plot([0.8, 1.0, 1.2], [0.24, 0.2, 0.22], label="model")
        ax.plot([0.8, 1.0, 1.2], [0.25, 0.2, 0.21], label="market")
        ax.set_title("The smile is steeper on the put side")
        out = tmp_path / "chart.png"
        fig.savefig(out)
        plt.close(fig)
    assert out.stat().st_size > 1000
