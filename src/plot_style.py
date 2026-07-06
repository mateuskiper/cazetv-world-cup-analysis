"""Shared presentation layer for the pipeline figures (D37).

FiveThirtyEight-inspired, LinkedIn-ready styling used by ``report.py`` and
``temporal.py --plot``: 1.91:1 landscape canvas exported at 2400x1256 px, the classic
538 gray surface with hairline grid and no spines, a bold left-aligned title + plain-
language subtitle header, and a footer rule carrying the data source. Data colors are
NOT defined here — the validated RdBu/Okabe-Ito constants stay in the renderers; this
module only owns layout, typography, and the shared event-marker treatment.

Import pattern mirrors the rest of the repo: module top is dependency-free (constants +
pure helpers, unit-testable without matplotlib); every function that draws imports
matplotlib inside itself, and styling is applied per-figure via
``plt.rc_context(rc_params())`` so the global rcParams are never mutated.
"""

from __future__ import annotations

# LinkedIn native wide-image ratio (1.91:1): 12.0 x 6.28 in at savefig dpi 200 -> 2400x1256 px.
FIGSIZE = (12.0, 6.28)
DPI = 200

# 538 surface + ink tokens (layout only; series colors live with the renderers).
BG = "#F0F0F0"
GRID = "#CBCBCB"
INK = "#3C3C3C"
INK_MUTED = "#6E6E6E"
C_EVENT = "#D95F02"  # event marker accent (project standard)

SOURCE = "Dados: chat ao vivo da CazeTV (YouTube) · Sentimento: BERTimbau (pysentimiento)"

# Default figure margins: header band (title + subtitle) on top, footer band below.
# Left is sized for a rotated ylabel + thousands tick labels ("20.000") at 11 pt.
MARGINS = {"left": 0.08, "right": 0.97, "top": 0.84, "bottom": 0.17}

# Event types loud enough to deserve a text label on a timeline; the rest stay as
# unlabeled marker lines. Text labels are plain uppercase words — no emoji (the Agg
# backend has no color-emoji font on any platform; tofu boxes would defeat the point).
EVENT_LABELS = {
    "goal": "GOL",
    "own_goal": "GOL CONTRA",
    "penalty": "PÊNALTI",
    "red_card": "VERMELHO",
    "var": "VAR",
    "big_chance": "CHANCE",
}

_MINUTE_MS = 60_000


# --------------------------------------------------------------------------------------
# Pure helpers (no matplotlib)
# --------------------------------------------------------------------------------------
def rc_params() -> dict:
    """The 538-style rcParams dict, applied per-figure via ``plt.rc_context``."""
    return {
        "figure.figsize": FIGSIZE,
        "savefig.dpi": DPI,
        "figure.facecolor": BG,
        "axes.facecolor": BG,
        "savefig.facecolor": BG,
        "savefig.edgecolor": "none",
        "font.family": "sans-serif",
        # Segoe UI on Windows; DejaVu ships with matplotlib so other platforms still render.
        "font.sans-serif": ["Segoe UI", "DejaVu Sans"],
        "text.color": INK,
        "axes.labelcolor": INK_MUTED,
        "axes.labelsize": 11.5,
        "xtick.color": INK_MUTED,
        "ytick.color": INK_MUTED,
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "grid.linestyle": "-",
        "axes.axisbelow": True,
        "legend.frameon": False,
        "legend.fontsize": 11,
        "lines.linewidth": 2.0,
        "lines.solid_capstyle": "round",
    }


def humanize_match(match_cfg: dict) -> str:
    """Display title for a match: the registry ``title:`` key, else a cleaned match_id.

    Fallback: ``BRA_vs_SCO_2026`` -> ``BRA × SCO · 2026`` (``vs`` -> ``×``; a trailing
    4-digit year moves behind a ``·`` separator).
    """
    title = match_cfg.get("title")
    if title:
        return str(title)
    parts = [p for p in str(match_cfg.get("match_id", "")).split("_") if p]
    year = None
    if parts and len(parts[-1]) == 4 and parts[-1].isdigit():
        year = parts.pop()
    label = " ".join("×" if p.lower() == "vs" else p for p in parts)
    return f"{label} · {year}" if year else label


def event_label(event: dict) -> str | None:
    """Short human label for a spike event (``GOL · Richarlison``), None if unlabeled."""
    word = EVENT_LABELS.get(str(event.get("event_type", "")).lower())
    if not word:
        return None
    who = ""
    for key in ("player", "team"):  # NaN floats (pandas CSV round-trip) are not names
        v = event.get(key)
        if isinstance(v, str) and v.strip():
            who = v.strip()
            break
    return f"{word} · {who}" if who else word


# --------------------------------------------------------------------------------------
# Drawing helpers (matplotlib imported inside)
# --------------------------------------------------------------------------------------
def new_figure(nrows: int = 1, height_ratios=None, sharex: bool = False, margins: dict | None = None):
    """1.91:1 figure with the header/footer bands reserved. Returns ``(fig, axes)``.

    ``axes`` is a single Axes when ``nrows == 1``, else the array (matches
    ``plt.subplots`` semantics used by the renderers).
    """
    import matplotlib.pyplot as plt

    kwargs = {"sharex": sharex}
    if height_ratios is not None:
        kwargs["height_ratios"] = height_ratios
    fig, axes = plt.subplots(nrows, 1, figsize=FIGSIZE, **kwargs)
    fig.subplots_adjust(**{**MARGINS, **(margins or {})})
    return fig, axes


def add_header(fig, title: str, subtitle: str = "") -> None:
    """538 header: bold left-aligned title + a muted plain-language subtitle."""
    x = fig.subplotpars.left
    fig.text(x, 0.975, title, ha="left", va="top", fontsize=19, fontweight="bold", color=INK)
    if subtitle:
        fig.text(x, 0.915, subtitle, ha="left", va="top", fontsize=12.5, color=INK_MUTED)


def add_footer(fig, left: str | None = None, right: str = "") -> None:
    """Footer band: hairline rule + source line (left) and an optional right-side note."""
    from matplotlib.lines import Line2D

    x0, x1 = fig.subplotpars.left, fig.subplotpars.right
    fig.add_artist(Line2D([x0, x1], [0.085, 0.085], transform=fig.transFigure,
                          color=GRID, linewidth=1.0))
    fig.text(x0, 0.062, left if left is not None else SOURCE,
             ha="left", va="top", fontsize=9.5, color=INK_MUTED)
    if right:
        fig.text(x1, 0.062, right, ha="right", va="top", fontsize=9.5, color=INK_MUTED)


def top_legend(ax, handles=None, labels=None, ncols: int | None = None) -> None:
    """Frameless horizontal legend just above the axes (below the subtitle)."""
    args = []
    if handles is not None:
        args = [handles, labels] if labels is not None else [handles]
    if ncols is None:
        src = labels if labels is not None else (
            handles if handles is not None else ax.get_legend_handles_labels()[0]
        )
        ncols = max(1, len(src))
    ax.legend(*args, loc="lower left", bbox_to_anchor=(0.0, 1.01), ncols=ncols,
              borderaxespad=0.0, handlelength=1.2, columnspacing=1.4)


def mark_events(ax, events, label: bool = True) -> None:
    """Vertical event lines; spike events (goal/red/VAR/...) get a short readable label.

    ``events``: dicts with ``ts_video_ms_est`` (+ ``event_type``/``player``/``team``).
    Labels sit horizontally at the top of the axes, rotating through three heights so
    neighbors don't collide.
    """
    slot = 0
    y0, y1 = ax.get_ylim()
    span = y1 - y0 if y1 > y0 else 1.0
    heights = (0.02, 0.11, 0.20)
    for ev in events:
        ts = ev.get("ts_video_ms_est")
        if ts is None or (isinstance(ts, float) and ts != ts):  # None/NaN
            continue
        x = float(ts) / _MINUTE_MS
        ax.axvline(x, color=C_EVENT, linestyle="--", linewidth=1.1, alpha=0.75)
        if not label:
            continue
        text = event_label(ev)
        if not text:
            continue
        y = y1 - span * heights[slot % len(heights)]
        ax.text(x + 0.8, y, text, ha="left", va="top", fontsize=9.5, color=INK,
                fontweight="bold")
        slot += 1


def pt_thousands(ax) -> None:
    """pt-BR thousands separator on the y ticks (12.345 instead of 12,345)."""
    from matplotlib.ticker import FuncFormatter

    ax.yaxis.set_major_formatter(
        FuncFormatter(lambda v, _pos: f"{v:,.0f}".replace(",", "."))
    )


def save(fig, path) -> None:
    """Export at the LinkedIn resolution (2400x1256 px) and close the figure."""
    import matplotlib.pyplot as plt

    fig.savefig(path, dpi=DPI, facecolor=BG)
    plt.close(fig)
