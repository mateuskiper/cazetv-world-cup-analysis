"""Unit tests for the reporting layer (src/report.py).

The pure helpers (mood labeling, blame ranking, event n-gram lookup, blame-span aggregation,
message scan) run dep-free; the end-to-end ``run_match`` path (parquet/CSV/PNG/markdown
round-trip) is gated behind ``pytest.importorskip`` for pandas/pyarrow/matplotlib, mirroring
test_temporal.py.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))
import report  # noqa: E402


# ---- mood labeling -----------------------------------------------------------------------
def test_label_window_mood_bands():
    # Volume spike + direction wins first.
    assert report.label_window_mood(3.0, 0.1, 0.0, 0.0) == "euforia"
    assert report.label_window_mood(3.0, -0.1, 0.0, 0.0) == "revolta"
    # Strong polarity + hype upgrades without a spike.
    assert report.label_window_mood(0.0, 0.25, 0.3, 0.1) == "euforia"
    assert report.label_window_mood(0.0, -0.25, 0.3, 0.1) == "revolta"
    # Sustained polarity without hype.
    assert report.label_window_mood(0.0, 0.1, 0.0, 0.0) == "otimismo"
    assert report.label_window_mood(0.0, -0.1, 0.0, 0.0) == "pessimismo"
    # Flat.
    assert report.label_window_mood(0.0, 0.0, 0.0, 0.0) == "neutro"
    # A spike with no polarity direction falls through to the polarity bands.
    assert report.label_window_mood(3.0, 0.0, 0.0, 0.0) == "neutro"


def test_label_window_mood_respects_cfg():
    assert report.label_window_mood(1.5, 0.1, 0.0, 0.0, {"mood_z_hot": 1.0}) == "euforia"


# ---- blame ranking -----------------------------------------------------------------------
def _rows():
    return [
        {"entity": "Arbitragem", "n_messages": 40, "n_negative": 30, "n_positive": 2},
        {"entity": "Brasil", "n_messages": 100, "n_negative": 10, "n_positive": 60},
        {"entity": "Neymar", "n_messages": 3, "n_negative": 3, "n_positive": 0},  # < min
    ]


def test_rank_blame_uses_negative_count_not_mean():
    out = report.rank_blame(_rows(), min_mentions=5)
    # Brasil has more messages, but Arbitragem absorbs the anger.
    assert out["culpado"] == "Arbitragem"
    assert out["heroi"] == "Brasil"
    assert [r["entity"] for r in out["ranked"]] == ["Arbitragem", "Brasil"]  # Neymar filtered


def test_rank_blame_empty_and_no_negatives():
    assert report.rank_blame([], 5) == {"culpado": None, "heroi": None, "ranked": []}
    out = report.rank_blame(
        [{"entity": "Brasil", "n_messages": 10, "n_negative": 0, "n_positive": 5}], 5
    )
    assert out["culpado"] is None and out["heroi"] == "Brasil"


# ---- peak coalescing -----------------------------------------------------------------------
def test_coalesce_minutes_groups_episodes():
    assert report.coalesce_minutes([322, 323, 324, 326, 348]) == [[322, 323, 324], [326], [348]]
    assert report.coalesce_minutes([322, 323, 324, 326], max_gap=2) == [[322, 323, 324, 326]]
    assert report.coalesce_minutes([]) == []
    assert report.coalesce_minutes([5, 3, 4]) == [[3, 4, 5]]  # sorts first


# ---- event n-grams -----------------------------------------------------------------------
def test_top_ngrams_for_event_merges_event_window_and_next():
    rows = [
        {"window_index": 10, "ngram": "gol", "count": 50},
        {"window_index": 11, "ngram": "gol", "count": 30},
        {"window_index": 11, "ngram": "vini", "count": 40},
        {"window_index": 12, "ngram": "fora do lance", "count": 99},  # after the lag window
    ]
    top = report.top_ngrams_for_event(rows, ts_ms=10 * 60_000, window_ms=60_000, k=2)
    assert top == ["gol", "vini"]  # 80 vs 40; window 12 excluded
    assert report.top_ngrams_for_event([], 0, 60_000) == []


# ---- blame span aggregation ---------------------------------------------------------------
def test_blame_rows_for_span():
    entity_labels = {
        (10, "Arbitragem"): Counter({"negative": 5}),
        (11, "Arbitragem"): Counter({"negative": 3, "neutral": 1}),
        (30, "Arbitragem"): Counter({"negative": 99}),  # outside the span
        (10, "Brasil"): Counter({"positive": 4}),
    }
    rows = {r["entity"]: r for r in report.blame_rows_for_span(entity_labels, 10, 12)}
    assert rows["Arbitragem"]["n_negative"] == 8
    assert rows["Arbitragem"]["n_messages"] == 9
    assert rows["Brasil"]["n_positive"] == 4


# ---- streaming scan ------------------------------------------------------------------------
def test_scan_messages_counts_all_mentions_and_blame_grain(tmp_path):
    alias_index = {
        "vini": {"canonical": "Vinícius Júnior", "type": "player"},
        "ney": {"canonical": "Neymar", "type": "player"},
        "brasil": {"canonical": "Brasil", "type": "team"},
    }
    records = [
        # One message mentioning TWO players -> two mentions (target_entity would keep one).
        {"message_id": "a", "ts_video_ms": 30_000, "text_clean": "vini e ney jogaram",
         "target_entity": "Vinícius Júnior", "sentiment_label": "positive"},
        {"message_id": "b", "ts_video_ms": 70_000, "text_clean": "brasil demais",
         "target_entity": "Brasil", "sentiment_label": "positive"},
    ]
    p = tmp_path / "m.jsonl"
    with open(p, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    mentions, entity_labels, totals = report.scan_messages(p, alias_index, window_ms=30_000)
    assert mentions[(0, "Vinícius Júnior")] == 1
    assert mentions[(0, "Neymar")] == 1
    assert (0, "Brasil") not in mentions  # team is not a "pessoa" for viz 2
    assert totals["Neymar"] == 1
    # Blame grain: stage-4 windows and target_entity (window 1 = 30-60s? no: 70s -> w2).
    assert entity_labels[(1, "Vinícius Júnior")]["positive"] == 1
    assert entity_labels[(2, "Brasil")]["positive"] == 1


# ---- end-to-end ----------------------------------------------------------------------------
def test_run_match_end_to_end(tmp_path, monkeypatch):
    pd = pytest.importorskip("pandas")
    pytest.importorskip("pyarrow")
    pytest.importorskip("matplotlib")

    processed = tmp_path / "processed"
    processed.mkdir()

    # Stage-4 windows: 6 minutes, spike at minute 3 (windows are 30 s).
    rows = []
    for w in range(12):
        minute = w // 2
        n = 200 if minute == 3 else 10
        rows.append({
            "match_id": "M", "window_index": w, "ts_video_ms_start": w * 30_000, "window_s": 30,
            "n_messages": n, "n_unique": n, "unique_ratio": 1.0, "n_chatters": n,
            "n_superchat": 0, "n_member": 0, "n_words": n * 3, "n_shouting": n // 2,
            "n_elongated": 0, "n_laugh": 0,
            "n_positive": int(n * 0.6) if minute == 3 else 2,
            "n_negative": 2, "n_neutral": n - 4, "n_mixed": 0,
            "mean_sentiment_score": 0.5 if minute == 3 else 0.0,
            "sentiment_volatility": 0.1, "n_on_topic": n, "n_off_topic": 0,
            "on_topic_ratio": 1.0, "is_volume_peak": minute == 3, "is_polarity_peak": False,
        })
    pd.DataFrame(rows).to_parquet(processed / "M.temporal_windows.parquet", index=False)

    # Aligned events: a goal anchored right at the spike.
    pd.DataFrame([
        {"match_id": "M", "minute": 1, "ts_video_ms_est": 180_000, "event_type": "goal",
         "team": "BRA", "player": "Vini", "description": ""},
    ]).to_csv(processed / "M.events.aligned.csv", index=False)

    (processed / "M.temporal_meta.json").write_text(json.dumps({
        "match_id": "M", "n_messages": 260, "window_s": 30, "delay_source": "anchored",
        "delay_score": 5.0,
        "event_metrics": [{"minute": 1, "event_type": "goal", "ts_video_ms_est": 180_000,
                           "reaction_ms": 0, "peak_volume": 200, "peak_magnitude": 20.0,
                           "recovery_ms": 60_000}],
    }), encoding="utf-8")

    # Track-A n-grams at the goal's 60s window.
    pd.DataFrame([
        {"match_id": "M", "window_index": 3, "ts_video_ms_start": 180_000, "window_s": 60,
         "ngram": "gol do vini", "n": 3, "count": 42, "tfidf": 1.0, "rank": 1,
         "n_messages_window": 200},
    ]).to_parquet(processed / "M.ngrams_per_window.parquet", index=False)

    # Per-message JSONL for mentions + blame.
    with open(processed / "M.messages.topics.jsonl", "w", encoding="utf-8") as f:
        for i in range(10):
            f.write(json.dumps({
                "message_id": f"m{i}", "ts_video_ms": 180_000 + i * 1_000,
                "text_clean": "gol do vini", "target_entity": "Vinícius Júnior",
                "sentiment_label": "positive" if i < 8 else "negative",
            }, ensure_ascii=False) + "\n")
            f.write(json.dumps({
                "message_id": f"j{i}", "ts_video_ms": 180_000 + i * 1_000,
                "text_clean": "juiz ladrão", "target_entity": "Arbitragem",
                "sentiment_label": "negative",
            }, ensure_ascii=False) + "\n")

    # Point the lexicon loader at a tiny fixture (report imports it from topics_b).
    lex = {"entities": [
        {"canonical": "Vinícius Júnior", "type": "player", "team": "BRA", "aliases": ["vini"]},
        {"canonical": "Arbitragem", "type": "referee", "team": None, "aliases": ["juiz"]},
    ]}
    lex_path = tmp_path / "entities.json"
    lex_path.write_text(json.dumps(lex, ensure_ascii=False), encoding="utf-8")
    import topics_b
    monkeypatch.setattr(
        report, "load_entity_lexicon", lambda path=None: topics_b.load_entity_lexicon(lex_path)
    )

    rcfg = {**report._DEFAULT_REPORT_CFG, "blame_min_mentions": 2}
    report_path = report.run_match("M", processed, rcfg)

    md = report_path.read_text(encoding="utf-8")
    assert "gol do vini" in md                    # Track-A n-grams quoted in the event card
    assert "Arbitragem" in md                     # blame table
    assert "| goal |" in md.replace("| goal ", "| goal ")  # event row present
    assert (processed / "M_report_words_per_minute.png").exists()
    assert (processed / "M_report_mentions_per_minute.png").exists()
    assert (processed / "M_report_sentiment_per_minute.png").exists()
    assert (processed / "M_report_event_timeline.png").exists()
    assert (processed / "M_report_blame_per_event.png").exists()

    # The goal card's culpado: Arbitragem (10 negatives) beats Vinícius (2).
    goal_row = next(line for line in md.splitlines() if "| goal |" in line)
    assert "| Arbitragem |" in goal_row
