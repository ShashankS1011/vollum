# Design language

Vollum's docs, README, charts and social images share one look: set like the
financial press, printed like a private bank.

- **Color.** Porcelain pages (`#F7F5F1`), ink text (`#16131A`), one oxblood
  field per view (`#4A0F1D`) running edge to edge, and brass (`#B89155`) for
  the single thing that matters. Signal red (`#B8301A`) only ever means a
  failure, and always comes with a shape and a label as well.
- **Type.** Source Serif 4 for titles, prose and key figures; IBM Plex Sans for
  labels and data; IBM Plex Mono for code. Every number in tabular lining
  figures with a true minus sign.
- **Charts.** The title states the finding in a sentence. Lines are labelled
  where they end, with no legend box. The model is oxblood, the market is ink,
  brass marks one point. Hairline grid on y only. `vollum.plot.style()` sets
  all of this up.
- **Voice.** A desk note: plain, specific, no hype, no emoji, no all-caps.

`tokens.css` holds every value. The Matplotlib style and the banner script copy
from it, and `tests/test_plot_style.py` fails if they drift apart.
