"""Unit tests for Stage 4 (src/temporal.py).

Covers the pure logic — video-minute mapping, stream-delay calibration, robust-z peak detection,
and the §8.4 reaction/recovery metrics — without pandas, so the suite stays fast and dep-free.
The end-to-end ``run_match`` path (parquet/CSV/JSON round-trip) is exercised behind
``pytest.importorskip("pandas")``/``("pyarrow")``; a ``--plot`` smoke test is gated on matplotlib.
The delay calibration is validated by injecting a known offset into a synthetic spike train and
confirming it is recovered — the real event CSV is intentionally empty (manual ground truth).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))
import temporal  # noqa: E402


def _record(
    message_id,
    ts_video_ms,
    label="neutral",
    score=0.0,
    dedup_group_id=None,
    author_id="u",
    author_type="normal",
    is_superchat=False,
    target_entity=None,
    on_topic=True,
    topic_id=0,
):
    """One on-disk JSONL row (Track-B ``messages.topics.jsonl`` shape)."""
    return {
        "match_id": "M",
        "message_id": message_id,
        "ts_video_ms": ts_video_ms,
        "author_id": author_id,
        "author_type": author_type,
        "text_raw": "x",
        "text_clean": "x",
        "dedup_group_id": dedup_group_id if dedup_group_id is not None else message_id,
        "is_superchat": is_superchat,
        "sentiment_label": label,
        "sentiment_score": score,
        "target_entity": target_entity,
        "topic_id": topic_id,
        "on_topic": on_topic,
    }


# ---- minute -> video ms ----------------------------------------------------------------
def test_minute_to_video_ms_adds_delay():
    assert temporal.minute_to_video_ms(0, 0) == 0
    assert temporal.minute_to_video_ms(1, 0) == 60_000
    assert temporal.minute_to_video_ms(23, 45_000) == 23 * 60_000 + 45_000


# ---- delay calibration -----------------------------------------------------------------
def test_estimate_delay_recovers_injected_offset():
    # Flat volume with a lone spike at window 4. An event at minute 1 (60_000 ms) is aligned so the
    # spike falls just after it; the lookahead credits the candidate one window early, so the
    # recovered delay places the event immediately before the spike window (30_000 ms).
    volume = {w: 5 for w in range(9)}
    volume[4] = 100
    delay_ms, score = temporal.estimate_delay_ms(
        event_minutes=[1], volume_by_window=volume, window_ms=30_000, search_range_s=180
    )
    assert delay_ms == 30_000
    assert score > 0

    # The mapped event window lands on or just before the spike.
    ev_w = temporal.minute_to_video_ms(1, delay_ms) // 30_000
    assert ev_w in (3, 4)


def test_estimate_delay_falls_back_without_events():
    assert temporal.estimate_delay_ms([], {0: 10}, 30_000, fallback_ms=5_000) == (5_000, 0.0)
    assert temporal.estimate_delay_ms([], {0: 10}, 30_000) == (0, 0.0)


# ---- anchored alignment ------------------------------------------------------------------
def test_anchor_alignment_score_high_on_spike_low_off_spike():
    volume = {w: 5 for w in range(9)}
    volume[4] = 100
    on_spike = temporal.anchor_alignment_score([4 * 30_000], volume, 30_000)
    # One window early still scores (the reaction lands just after the moment).
    just_before = temporal.anchor_alignment_score([3 * 30_000], volume, 30_000)
    far_away = temporal.anchor_alignment_score([0], volume, 30_000)
    assert on_spike > 1.0
    assert just_before == on_spike
    assert far_away < on_spike

    assert temporal.anchor_alignment_score([], volume, 30_000) == 0.0
    assert temporal.anchor_alignment_score([0], {}, 30_000) == 0.0


# ---- peak detection --------------------------------------------------------------------
def test_detect_peaks_flags_spike():
    series = {w: 5.0 for w in range(9)}
    series[4] = 100.0
    assert temporal.detect_peaks(series, z=2.0) == {4}
    assert temporal.detect_peaks({}, z=2.0) == set()


def test_detect_peaks_none_on_flat_series():
    assert temporal.detect_peaks({w: 7.0 for w in range(6)}, z=3.0) == set()


# ---- reaction / recovery ---------------------------------------------------------------
def test_reaction_recovery_metrics():
    events = [{"minute": 1, "event_type": "goal", "ts_video_ms_est": 120_000}]  # window 4 @ 30s
    volume = {w: 5 for w in range(15)}
    volume[4] = 100  # spike right on the event window
    polarity = {4: -0.5, 5: -0.3, 6: 0.1}  # dips below baseline 0.0, recovers at window 6
    out = temporal.reaction_recovery_metrics(
        events, volume, polarity, window_ms=30_000,
        baseline_polarity=0.0, baseline_volume=5.0, lookahead_ms=300_000,
    )
    assert len(out) == 1
    m = out[0]
    assert m["reaction_ms"] == 0            # peak is the event window itself
    assert m["peak_volume"] == 100
    assert m["peak_magnitude"] == pytest.approx(20.0)  # 100 / baseline 5
    assert m["recovery_ms"] == 60_000       # windows 4->6 = 2 windows * 30s


def test_reaction_recovery_skips_unaligned_events():
    events = [{"minute": 5, "event_type": "sub", "ts_video_ms_est": None}]
    out = temporal.reaction_recovery_metrics(
        events, {0: 5}, {0: 0.0}, 30_000, 0.0, 5.0, 300_000
    )
    assert out == []


# ---- end-to-end run_match --------------------------------------------------------------
def _write_events_csv(events_dir: Path):
    csv_path = events_dir / "M.csv"
    csv_path.write_text(
        "match_id,minute,ts_video_ms_est,event_type,team,player,description\n"
        "M,1,,goal,BRA,Vini,1-0\n",
        encoding="utf-8",
    )
    return csv_path


def test_run_match_end_to_end(tmp_path):
    pytest.importorskip("pandas")
    pytest.importorskip("pyarrow")
    import pandas as pd

    processed = tmp_path / "processed"
    processed.mkdir()
    events_dir = tmp_path / "events"
    events_dir.mkdir()
    _write_events_csv(events_dir)

    records = [
        # window 0: two identical-text messages (share dedup id) + one distinct -> unique_ratio 2/3
        _record("a", 0, label="positive", score=0.8, dedup_group_id="g1", author_id="u1",
                target_entity="vini", on_topic=True),
        _record("b", 1_000, label="positive", score=0.6, dedup_group_id="g1", author_id="u1",
                target_entity="vini", on_topic=True),
        _record("c", 2_000, label="negative", score=-0.4, dedup_group_id="g2", author_id="u2",
                target_entity="juiz", on_topic=False),
        # window 2 (ts >= 60_000): a distinct message
        _record("d", 61_000, label="neutral", score=0.0, dedup_group_id="g3", author_id="u3",
                on_topic=True),
    ]
    in_path = processed / "M.messages.topics.jsonl"
    with open(in_path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    tcfg = {
        **temporal._DEFAULT_TEMPORAL_CFG,
        "window_s": 30,
        "peak_z": 2.0,
        "entity_min_count": 1,  # tiny fixture: don't filter entities out
    }
    windows_pq, events_csv, meta_json = temporal.run_match("M", processed, events_dir, tcfg)

    # --- window parquet ---
    wdf = pd.read_parquet(windows_pq)
    assert list(wdf.columns) == temporal._WINDOW_COLUMNS
    assert set(wdf["window_index"]) == {0, 2}
    w0 = wdf[wdf["window_index"] == 0].iloc[0]
    assert w0["n_messages"] == 3            # keep-repeats: every row counted
    assert w0["n_unique"] == 2             # g1 (dup) + g2
    assert w0["unique_ratio"] == pytest.approx(2 / 3)
    assert w0["n_chatters"] == 2
    assert w0["n_positive"] == 2 and w0["n_negative"] == 1
    assert w0["mean_sentiment_score"] == pytest.approx((0.8 + 0.6 - 0.4) / 3)
    assert w0["on_topic_ratio"] == pytest.approx(2 / 3)  # a,b on-topic, c off-topic

    # --- entity parquet ---
    edf = pd.read_parquet(processed / "M.entity_polarity_per_window.parquet")
    assert list(edf.columns) == temporal._ENTITY_COLUMNS
    vini = edf[(edf["entity"] == "vini") & (edf["window_index"] == 0)].iloc[0]
    assert vini["n_messages"] == 2
    assert vini["mean_sentiment_score"] == pytest.approx(0.7)

    # --- aligned events: ts_video_ms_est filled ---
    ev = pd.read_csv(events_csv)
    assert ev.loc[0, "ts_video_ms_est"] == temporal.minute_to_video_ms(1, 0) or ev.loc[
        0, "ts_video_ms_est"
    ] >= 60_000

    # --- meta ---
    meta = json.loads(meta_json.read_text(encoding="utf-8"))
    assert meta["n_events"] == 1
    assert meta["delay_source"] in {"estimated", "config", "none"}
    assert meta["window_s"] == 30


def test_run_match_prefers_pre_anchored_events(tmp_path):
    """Events whose ts_video_ms_est comes pre-filled (events_api.py anchors) are kept as-is:
    delay_source == "anchored", no grid search, values not overwritten by minute*60k."""
    pytest.importorskip("pandas")
    pytest.importorskip("pyarrow")
    import pandas as pd

    processed = tmp_path / "processed"
    processed.mkdir()
    events_dir = tmp_path / "events"
    events_dir.mkdir()
    # Anchored ts (95_000) deliberately disagrees with minute*60_000 (60_000) — the anchor wins.
    (events_dir / "M.csv").write_text(
        "match_id,minute,ts_video_ms_est,event_type,team,player,description\n"
        "M,1,95000,goal,BRA,Vini,1-0\n"
        "M,0,0,kickoff,,,start\n",
        encoding="utf-8",
    )

    records = [_record("a", 0, score=0.5), _record("b", 96_000, score=0.9), _record("c", 97_000)]
    with open(processed / "M.messages.topics.jsonl", "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    tcfg = {**temporal._DEFAULT_TEMPORAL_CFG, "window_s": 30, "entity_min_count": 1}
    _, events_csv, meta_json = temporal.run_match("M", processed, events_dir, tcfg)

    meta = json.loads(meta_json.read_text(encoding="utf-8"))
    assert meta["delay_source"] == "anchored"
    assert meta["n_events_anchored"] == 2
    ev = pd.read_csv(events_csv)
    goal_ts = ev.loc[ev["event_type"] == "goal", "ts_video_ms_est"].iloc[0]
    assert goal_ts == 95_000  # preserved, NOT minute_to_video_ms(1, delay)


def test_run_match_counts_words_and_intensity(tmp_path):
    pytest.importorskip("pandas")
    pytest.importorskip("pyarrow")
    import pandas as pd

    processed = tmp_path / "processed"
    processed.mkdir()
    events_dir = tmp_path / "events"
    events_dir.mkdir()
    _write_events_csv(events_dir)

    r1 = _record("a", 0)
    r1.update(text_clean="gol do brasil [LAUGH]", is_shouting=True, is_elongated=True)
    r2 = _record("b", 1_000)
    r2.update(text_clean="que jogo")
    with open(processed / "M.messages.topics.jsonl", "w", encoding="utf-8") as f:
        for r in (r1, r2):
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    windows_pq, _, _ = temporal.run_match(
        "M", processed, events_dir, {**temporal._DEFAULT_TEMPORAL_CFG, "window_s": 30}
    )
    w0 = pd.read_parquet(windows_pq).iloc[0]
    assert w0["n_words"] == 4 + 2
    assert w0["n_shouting"] == 1
    assert w0["n_elongated"] == 1
    assert w0["n_laugh"] == 1


def test_run_match_falls_back_to_sentiment_input(tmp_path):
    pytest.importorskip("pandas")
    pytest.importorskip("pyarrow")
    import pandas as pd

    processed = tmp_path / "processed"
    processed.mkdir()
    events_dir = tmp_path / "events"
    events_dir.mkdir()
    _write_events_csv(events_dir)

    # Only the Stage-2 sentiment file exists -> entity metrics disabled, but aggregates still run.
    records = [_record("a", 0, label="positive", score=0.5), _record("b", 61_000, score=0.0)]
    in_path = processed / "M.messages.sentiment.jsonl"
    with open(in_path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    tcfg = {**temporal._DEFAULT_TEMPORAL_CFG, "window_s": 30}
    windows_pq, _, meta_json = temporal.run_match("M", processed, events_dir, tcfg)

    wdf = pd.read_parquet(windows_pq)
    assert set(wdf["window_index"]) == {0, 2}
    # No entity input -> on_topic_ratio is null and the entity parquet is empty.
    assert wdf["on_topic_ratio"].isna().all()
    edf = pd.read_parquet(processed / "M.entity_polarity_per_window.parquet")
    assert len(edf) == 0
    meta = json.loads(meta_json.read_text(encoding="utf-8"))
    assert meta["has_entities"] is False


def test_run_match_plot_smoke(tmp_path):
    pytest.importorskip("pandas")
    pytest.importorskip("pyarrow")
    pytest.importorskip("matplotlib")

    processed = tmp_path / "processed"
    processed.mkdir()
    events_dir = tmp_path / "events"
    events_dir.mkdir()
    _write_events_csv(events_dir)

    records = [_record("a", 0, score=0.5), _record("b", 61_000, score=-0.2)]
    with open(processed / "M.messages.sentiment.jsonl", "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    tcfg = {**temporal._DEFAULT_TEMPORAL_CFG, "window_s": 30, "plot": True}
    temporal.run_match("M", processed, events_dir, tcfg)
    assert (processed / "M_timeline.png").exists()
    assert (processed / "M_sentiment_distribution_timeline.png").exists()
