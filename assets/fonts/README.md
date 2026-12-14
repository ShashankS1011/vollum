# Fonts for the artwork

The README artwork (`scripts/render_readme_art.py`) and the social preview
card (`scripts/render_banner.py`) are drawn with Vollum's own typefaces. The
fonts are not committed. Put these static files here before running either
script:

| File | Typeface | How to make it |
| --- | --- | --- |
| `SourceSerif4-Semibold.ttf` | Source Serif 4, weight 600, optical size 32 | instance of the variable font |
| `SourceSerif4-Regular.ttf` | Source Serif 4, weight 400, optical size 20 | instance of the variable font |
| `IBMPlexSans-Regular.ttf` | IBM Plex Sans 400 | static file from the release |
| `IBMPlexSans-Medium.ttf` | IBM Plex Sans 500 | static file from the release |
| `IBMPlexMono-Regular.ttf` | IBM Plex Mono 400 | static file from the release |

Source Serif 4 comes from Adobe's `adobe-fonts/source-serif` releases on
GitHub, and IBM Plex from IBM's `IBM/plex` releases. Make the two Source Serif
instances with fontTools, which `uv sync --group art` installs:

```sh
uv run --group art fonttools varLib.instancer SourceSerif4Variable-Roman.ttf wght=600 opsz=32 -o assets/fonts/SourceSerif4-Semibold.ttf
uv run --group art fonttools varLib.instancer SourceSerif4Variable-Roman.ttf wght=400 opsz=20 -o assets/fonts/SourceSerif4-Regular.ttf
```

All three families are free under the SIL Open Font License 1.1. The SVG
artwork holds only the outlines of the letters it shows, not the fonts.
