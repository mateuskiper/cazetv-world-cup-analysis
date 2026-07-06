"""Unit tests for the pure helpers of the shared presentation layer (src/plot_style.py, D37).

Only the dep-free surface is tested here: importing the module must not pull matplotlib,
and ``rc_params`` / ``humanize_match`` / ``event_label`` are plain-dict/string helpers.
The drawing helpers are exercised end-to-end by test_report.py / test_temporal.py (the
PNG round-trips render through them).
"""

import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))
import plot_style  # noqa: E402


def test_import_is_dependency_free():
    # Importing the module must not bind matplotlib at module level (lazy-import pattern).
    module_type = type(sys)
    bound_modules = [v.__name__ for v in vars(plot_style).values() if isinstance(v, module_type)]
    assert not any(name.startswith("matplotlib") for name in bound_modules)


def test_rc_params_core_keys():
    rc = plot_style.rc_params()
    assert rc["figure.facecolor"] == plot_style.BG
    assert rc["axes.facecolor"] == plot_style.BG
    assert rc["savefig.dpi"] == plot_style.DPI == 200
    assert rc["figure.figsize"] == plot_style.FIGSIZE == (12.0, 6.28)  # 1.91:1 at dpi 200
    assert rc["axes.spines.top"] is False and rc["axes.spines.left"] is False
    assert rc["grid.color"] == plot_style.GRID


def test_humanize_match_explicit_title_wins():
    assert (
        plot_style.humanize_match({"match_id": "BRA_vs_SCO_2026", "title": "Brasil × Escócia"})
        == "Brasil × Escócia"
    )


def test_humanize_match_fallback_cleanup():
    assert plot_style.humanize_match({"match_id": "BRA_vs_SCO_2026"}) == "BRA × SCO · 2026"
    assert plot_style.humanize_match({"match_id": "FINAL_2026"}) == "FINAL · 2026"
    assert plot_style.humanize_match({"match_id": "amistoso"}) == "amistoso"


def test_event_label_spike_types_and_silence():
    ev = {"event_type": "goal", "player": "Richarlison", "team": "BRA"}
    assert plot_style.event_label(ev) == "GOL · Richarlison"
    assert plot_style.event_label({"event_type": "goal", "team": "BRA"}) == "GOL · BRA"
    # Non-spike events stay unlabeled lines.
    assert plot_style.event_label({"event_type": "substitution", "player": "X"}) is None
    # NaN player (pandas CSV round-trip) must not leak into the label.
    assert plot_style.event_label({"event_type": "var", "player": float("nan")}) == "VAR"
