"""Stage 4 — Temporal analysis: event-aligned, delay-corrected timeline
(docs/PROJECT_REFERENCE.md §7 Stage 4 / §8).

Reads the per-message Stage-2/3 output (prefers the Track-B
``src/data/processed/<match_id>.messages.topics.jsonl`` for the entity/topic fields, falling back
to the Stage-2 ``<match_id>.messages.sentiment.jsonl``) and turns it into the project's headline
artifact: a timeline aligned with the match events answering *"did the chat feel the game the way
we did?"*

What it produces (all under ``src/data/processed/``, re-runnable, gitignored):
- ``<match_id>.temporal_windows.parquet`` — per fixed video-relative window (§8.1/8.2/8.5):
  volume, unique/repeated ratio, active chatters, superchat/member counts, 4-class distribution,
  mean polarity, within-window volatility (std dev), on/off-topic ratio, and peak flags.
- ``<match_id>.entity_polarity_per_window.parquet`` — §8.3 per-entity polarity + share of voice
  (long format), only when the Track-B input carries ``target_entity``.
- ``<match_id>.events.aligned.csv`` — the event ground truth with ``ts_video_ms_est`` filled by
  the per-match stream-delay calibration (D13).
- ``<match_id>.temporal_meta.json`` — the estimated delay + its source + the §8.4
  reaction/recovery/peak metrics.
- ``<match_id>_timeline.png`` / ``<match_id>_sentiment_distribution_timeline.png`` — only with
  ``--plot``.

Hard constraints honoured (see docs/PROJECT_REFERENCE.md §2, §11 and decisions D8/D13):
- **Never assume zero stream delay** — events whose ``ts_video_ms_est`` is pre-filled at the
  source (events_api.py's per-half video anchors, which also model the halftime break) are
  authoritative and never overwritten (``delay_source: "anchored"``; the robust-z volume at the
  anchored windows is reported as the §9 sanity score). Otherwise the offset is calibrated
  per-match from the chat's own volume spikes (a goal spike must land just *after* the real goal
  minute), or taken from a configured ``stream_delay_s``. When no events are present it degrades
  gracefully (offset 0 + a warning) but still emits every aggregate.
- **Timestamps are video-relative ms** (``ts_video_ms``); windows are ``ts // window_ms``, NOT
  wall-clock.
- **Deduplication is a fork (D8):** volume/intensity counts keep every repeat; the
  unique/repeated ratio is derived from ``dedup_group_id``. Nothing is silently deduped.

No ML model at this stage — pandas/pyarrow/matplotlib are all core deps (no ``nlp`` group). The
pure helpers (windowing, delay calibration, peak detection, reaction/recovery) import nothing
heavy so they unit-test without pandas installed.

CLI (run from the repo root): ``uv run python src/temporal.py --match <match_id>`` or ``--all``
(add ``--plot`` to also render the figures).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

# Allow ``uv run python src/temporal.py`` (script run, no package) to import sibling modules.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from collect import DEFAULT_CONFIG, REPO_ROOT, load_config, load_events_ground_truth  # noqa: E402
from schemas import EVENT_CSV_COLUMNS  # noqa: E402
from topics import window_index  # noqa: E402  (reuse — do not reimplement the bucketing)

# Stage 4 defaults; the `temporal:` block in config.yaml overrides these, then CLI flags.
_DEFAULT_TEMPORAL_CFG = {
    "window_s": 30,            # §7 recommends 30s windows; video-relative, NOT wall-clock
    "stream_delay_s": None,    # manual per-match offset fallback; None => auto-estimate from spikes
    "search_range_s": 180,     # delay-calibration grid search upper bound (0..this)
    "peak_z": 3.0,             # robust z-score threshold for volume/polarity peak detection
    "recovery_window_s": 600,  # max lookahead (s) for the §8.4 reaction/recovery metrics
    "entity_min_count": 50,    # min total messages before an entity gets a per-window row
    "plot": False,             # set from --plot; render + save the timeline figures
}

# Event types whose on-field moment is expected to drive a chat volume spike — used to calibrate
# the stream delay. Goals are the cleanest signal; fall back to all events if none are present.
_SPIKE_EVENT_TYPES = {"goal", "penalty", "red_card", "var", "big_chance"}

# CVD-safe diverging pair (ColorBrewer RdBu poles) + neutral gray — never green/red (matches the
# Stage-4 prototypes and the dataviz skill).
_C_POS = "#2166AC"   # positive (blue)
_C_NEG = "#B2182B"   # negative (red)
_C_NEU = "#BBBBBB"   # neutral / near-zero (gray)
_C_VOL = "#666666"   # volume curve ink
_C_EVENT = "#D95F02" # event marker


# --------------------------------------------------------------------------------------
# Pure helpers — no pandas/numpy/matplotlib, so they unit-test without the heavy deps.
# --------------------------------------------------------------------------------------
def minute_to_video_ms(minute: int, delay_ms: int) -> int:
    """Map an official match ``minute`` onto a video offset: ``minute*60_000 + delay_ms``.

    This is what fills ``MatchEvent.ts_video_ms_est`` once the broadcast delay is known (D13).
    """
    return int(minute) * 60_000 + int(delay_ms)


def _robust_z(values: list[float]) -> list[float]:
    """Robust z-scores via median + MAD (falls back to std when MAD is 0).

    Robust stats beat mean/std for spike detection — a couple of huge goal spikes would otherwise
    inflate the std and hide everything. Pure Python; returns a list aligned to ``values``.
    """
    n = len(values)
    if n == 0:
        return []
    ordered = sorted(values)
    median = ordered[n // 2] if n % 2 else (ordered[n // 2 - 1] + ordered[n // 2]) / 2
    deviations = sorted(abs(v - median) for v in values)
    mad = deviations[n // 2] if n % 2 else (deviations[n // 2 - 1] + deviations[n // 2]) / 2
    scale = 1.4826 * mad
    if scale == 0:  # degenerate (mostly-constant series): fall back to population std
        mean = sum(values) / n
        scale = (sum((v - mean) ** 2 for v in values) / n) ** 0.5
        median = mean
    if scale == 0:
        return [0.0] * n
    return [(v - median) / scale for v in values]


def detect_peaks(series_by_window: dict[int, float], z: float) -> set[int]:
    """Windows whose value is a robust-z outlier above ``z`` — pure over ``{window: value}``."""
    if not series_by_window:
        return set()
    windows = list(series_by_window)
    zs = _robust_z([series_by_window[w] for w in windows])
    return {w for w, zv in zip(windows, zs) if zv >= z}


def estimate_delay_ms(
    event_minutes: list[int],
    volume_by_window: dict[int, int],
    window_ms: int,
    search_range_s: int = 180,
    fallback_ms: int | None = None,
) -> tuple[int, float]:
    """Calibrate the per-match stream delay from the chat's own volume spikes (D13).

    Grid-searches candidate offsets ``0..search_range_s`` (step = one window). For each candidate,
    every event minute is mapped to a video window and scored by the robust-z volume there (or in
    the immediately following window, so a spike landing slightly late still counts); the offset
    with the highest summed response wins. Returns ``(delay_ms, score)``.

    With no events there is nothing to align to, so it returns ``(fallback_ms or 0, 0.0)`` — the
    caller is expected to warn. Pure over plain dicts/lists (deterministic, testable).
    """
    if not event_minutes:
        return (int(fallback_ms) if fallback_ms is not None else 0, 0.0)
    if not volume_by_window:
        return (int(fallback_ms) if fallback_ms is not None else 0, 0.0)

    windows = list(volume_by_window)
    zs = _robust_z([float(volume_by_window[w]) for w in windows])
    z_by_window = dict(zip(windows, zs))

    best_delay, best_score = 0, float("-inf")
    step = window_ms
    for delay_ms in range(0, search_range_s * 1000 + 1, step):
        score = 0.0
        for minute in event_minutes:
            w = minute_to_video_ms(minute, delay_ms) // window_ms
            score += max(z_by_window.get(w, 0.0), z_by_window.get(w + 1, 0.0))
        if score > best_score:
            best_delay, best_score = delay_ms, score
    return best_delay, best_score


def anchor_alignment_score(
    event_ts_list: list[int], volume_by_window: dict[int, int], window_ms: int
) -> float:
    """Sanity score for pre-anchored events: summed robust-z volume at each event's window.

    Same scoring as ``estimate_delay_ms`` (the event window or the immediately following one,
    since the chat reaction lands just *after* the on-field moment), but evaluated at fixed
    ``ts_video_ms_est`` values instead of grid-searching an offset. High = the anchors put the
    events on top of real chat spikes (the §9 sanity check); near 0 = suspect anchors.
    """
    if not event_ts_list or not volume_by_window:
        return 0.0
    windows = list(volume_by_window)
    zs = _robust_z([float(volume_by_window[w]) for w in windows])
    z_by_window = dict(zip(windows, zs))
    return sum(
        max(z_by_window.get(int(ts) // window_ms, 0.0), z_by_window.get(int(ts) // window_ms + 1, 0.0))
        for ts in event_ts_list
    )


def reaction_recovery_metrics(
    events: list[dict],
    volume_by_window: dict[int, int],
    polarity_by_window: dict[int, float],
    window_ms: int,
    baseline_polarity: float,
    baseline_volume: float,
    lookahead_ms: int,
) -> list[dict]:
    """Per-event §8.4 metrics on the delay-corrected series — pure over plain dicts.

    For each event carrying ``ts_video_ms_est``:
    - ``reaction_ms`` — latency from the (delay-corrected) event time to the peak-volume window in
      the lookahead span; ``peak_volume`` / ``peak_magnitude`` (× the baseline volume).
    - ``recovery_ms`` — emotional recovery: from the first window where mean polarity dips below
      baseline after the event, how long until it returns to baseline. ``0`` if it never dips,
      ``None`` if it dips but does not recover within the lookahead.
    """
    out: list[dict] = []
    look_windows = max(1, lookahead_ms // window_ms)
    for ev in events:
        ts = ev.get("ts_video_ms_est")
        if ts is None:
            continue
        ev_w = int(ts) // window_ms
        span = range(ev_w, ev_w + look_windows + 1)

        peak_w, peak_vol = ev_w, volume_by_window.get(ev_w, 0)
        for w in span:
            v = volume_by_window.get(w, 0)
            if v > peak_vol:
                peak_w, peak_vol = w, v
        reaction_ms = max(0, peak_w * window_ms - int(ts))
        peak_magnitude = (peak_vol / baseline_volume) if baseline_volume > 0 else None

        # Emotional recovery: find the first below-baseline dip, then the return to baseline.
        recovery_ms: int | None = 0
        dip_w = None
        for w in span:
            if w in polarity_by_window and polarity_by_window[w] < baseline_polarity:
                dip_w = w
                break
        if dip_w is not None:
            recovery_ms = None  # dipped but not yet recovered within the span
            for w in range(dip_w, ev_w + look_windows + 1):
                if polarity_by_window.get(w, baseline_polarity) >= baseline_polarity:
                    recovery_ms = (w - dip_w) * window_ms
                    break

        out.append(
            {
                "minute": ev.get("minute"),
                "event_type": ev.get("event_type"),
                "ts_video_ms_est": int(ts),
                "reaction_ms": reaction_ms,
                "peak_volume": int(peak_vol),
                "peak_magnitude": peak_magnitude,
                "recovery_ms": recovery_ms,
            }
        )
    return out


def _text_dedup_key(record: dict) -> str:
    """Dedup identity for the unique/repeated ratio: ``dedup_group_id`` else the message id.

    Empty-text messages have no ``dedup_group_id`` (Stage 1 hashes ``text_clean``); treating each
    as its own group keeps them counted as unique rather than collapsing them together.
    """
    return record.get("dedup_group_id") or record.get("message_id") or ""


# --------------------------------------------------------------------------------------
# Per-match aggregation
# --------------------------------------------------------------------------------------
def _resolve_input(processed_dir: Path, match_id: str) -> tuple[Path, bool]:
    """Prefer the Track-B topics file (has entity/topic fields); fall back to Stage-2 sentiment."""
    topics_path = processed_dir / f"{match_id}.messages.topics.jsonl"
    if topics_path.exists():
        return topics_path, True
    sentiment_path = processed_dir / f"{match_id}.messages.sentiment.jsonl"
    if sentiment_path.exists():
        return sentiment_path, False
    raise FileNotFoundError(
        f"input não encontrado: {topics_path.name} nem {sentiment_path.name} em {processed_dir} "
        f"(rode src/sentiment.py e/ou src/topics_b.py primeiro)"
    )


def run_match(
    match_id: str, processed_dir: Path, events_dir: Path, tcfg: dict
) -> tuple[Path, Path, Path]:
    """Run Stage 4 for one match; write the window/entity/aligned-events/meta artifacts.

    Returns ``(windows_parquet, events_csv, meta_json)``. Imports pandas lazily so the module (and
    the pure helpers above) load without pandas/pyarrow installed.
    """
    import pandas as pd

    in_path, has_entities = _resolve_input(processed_dir, match_id)

    out_windows = processed_dir / f"{match_id}.temporal_windows.parquet"
    out_entity = processed_dir / f"{match_id}.entity_polarity_per_window.parquet"
    out_events = processed_dir / f"{match_id}.events.aligned.csv"
    out_meta = processed_dir / f"{match_id}.temporal_meta.json"

    window_ms = int(tcfg["window_s"]) * 1000

    # --- streaming aggregation (never load the ~100 MB JSONL into a DataFrame) ----------------
    volume: Counter = Counter()                                # w -> message count (keep repeats)
    dedup_groups: dict[int, set] = defaultdict(set)            # w -> distinct dedup ids
    chatters: dict[int, set] = defaultdict(set)                # w -> distinct author ids
    n_superchat: Counter = Counter()
    n_member: Counter = Counter()
    n_words: Counter = Counter()                               # w -> whitespace tokens (text_clean)
    n_shouting: Counter = Counter()                            # w -> ALL-CAPS messages (intensity)
    n_elongated: Counter = Counter()                           # w -> elongated messages ("goool")
    n_laugh: Counter = Counter()                               # w -> messages with [LAUGH]
    label_counts: dict[int, Counter] = defaultdict(Counter)    # w -> {label: n}
    score_sum: dict[int, float] = defaultdict(float)
    score_sumsq: dict[int, float] = defaultdict(float)
    score_n: Counter = Counter()
    n_on_topic: Counter = Counter()
    n_off_topic: Counter = Counter()
    ent_sum: dict[tuple[int, str], float] = defaultdict(float)  # (w, entity) -> score sum
    ent_n: Counter = Counter()                                 # (w, entity) -> count
    ent_total: Counter = Counter()                             # entity -> total count (share/filter)

    n_read = 0
    with open(in_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            ts = r.get("ts_video_ms")
            if ts is None:
                continue
            n_read += 1
            w = window_index(ts, window_ms)

            volume[w] += 1
            dedup_groups[w].add(_text_dedup_key(r))
            author = r.get("author_id")
            if author:
                chatters[w].add(author)
            if r.get("is_superchat"):
                n_superchat[w] += 1
            if r.get("author_type") == "member":
                n_member[w] += 1

            text = r.get("text_clean") or ""
            if text:
                n_words[w] += len(text.split())
                if "[LAUGH]" in text:
                    n_laugh[w] += 1
            if r.get("is_shouting"):
                n_shouting[w] += 1
            if r.get("is_elongated"):
                n_elongated[w] += 1

            label = r.get("sentiment_label")
            if label:
                label_counts[w][label] += 1
            score = r.get("sentiment_score")
            if score is not None:
                score_sum[w] += score
                score_sumsq[w] += score * score
                score_n[w] += 1

            if has_entities:
                if r.get("on_topic", True):
                    n_on_topic[w] += 1
                else:
                    n_off_topic[w] += 1
                entity = r.get("target_entity")
                if entity:
                    ent_sum[(w, entity)] += score if score is not None else 0.0
                    ent_n[(w, entity)] += 1
                    ent_total[entity] += 1

    if not volume:
        raise SystemExit(f"nenhuma mensagem com ts_video_ms em {in_path.name} — verifique Stage 1/2.")

    windows_sorted = sorted(volume)

    # Per-window volume/polarity series for peak detection + delay calibration.
    volume_by_window = {w: volume[w] for w in windows_sorted}
    polarity_by_window = {
        w: (score_sum[w] / score_n[w]) for w in windows_sorted if score_n[w]
    }
    volume_peaks = detect_peaks({w: float(v) for w, v in volume_by_window.items()}, tcfg["peak_z"])
    polarity_peaks = detect_peaks(polarity_by_window, tcfg["peak_z"])

    # --- stream-delay calibration (D13) -------------------------------------------------------
    events = [e.to_dict() for e in load_events_ground_truth(match_id, events_dir)]
    spike_minutes = [e["minute"] for e in events if e["event_type"] in _SPIKE_EVENT_TYPES]
    if not spike_minutes:
        spike_minutes = [e["minute"] for e in events]

    # Pre-anchored events (ts_video_ms_est already filled at the source, e.g. by events_api.py's
    # per-half video anchors) are authoritative: they model the halftime break, which the linear
    # ``minute*60000 + delay`` map cannot. They are never overwritten; the delay logic below only
    # fills events whose ts is still missing.
    n_pre_anchored = sum(1 for ev in events if ev.get("ts_video_ms_est") is not None)
    anchored = bool(events) and n_pre_anchored == len(events)

    configured_delay = tcfg.get("stream_delay_s")
    configured_ms = int(configured_delay * 1000) if configured_delay is not None else None
    if anchored:
        # §9 sanity check: do the anchored spike-type events sit on real chat spikes?
        spike_ts = [
            ev["ts_video_ms_est"] for ev in events if ev["event_type"] in _SPIKE_EVENT_TYPES
        ] or [ev["ts_video_ms_est"] for ev in events]
        delay_ms, delay_source = 0, "anchored"
        delay_score = anchor_alignment_score(spike_ts, volume_by_window, window_ms)
        if configured_ms is not None:
            print(
                f"[note] {match_id}: stream_delay_s configurado é ignorado — todos os eventos já "
                f"vêm ancorados (ts_video_ms_est preenchido na origem)."
            )
    elif configured_ms is not None:
        delay_ms, delay_score, delay_source = configured_ms, 0.0, "config"
    elif spike_minutes:
        delay_ms, delay_score = estimate_delay_ms(
            spike_minutes, volume_by_window, window_ms, int(tcfg["search_range_s"])
        )
        delay_source = "estimated"
    else:
        delay_ms, delay_score, delay_source = 0, 0.0, "none"
        print(
            f"[warn] {match_id}: sem eventos em {events_dir / (match_id + '.csv')} e sem "
            f"stream_delay_s configurado — usando delay 0 (alinhamento NÃO calibrado, D13)."
        )

    for ev in events:
        if ev.get("ts_video_ms_est") is None:
            ev["ts_video_ms_est"] = minute_to_video_ms(ev["minute"], delay_ms)

    # --- build the per-window aggregate table -------------------------------------------------
    rows: list[dict] = []
    for w in windows_sorted:
        n = volume[w]
        n_unique = len(dedup_groups[w])
        mean_score = (score_sum[w] / score_n[w]) if score_n[w] else 0.0
        if score_n[w] > 0:
            variance = max(0.0, score_sumsq[w] / score_n[w] - mean_score * mean_score)
            volatility = variance ** 0.5
        else:
            volatility = 0.0
        on_off_total = n_on_topic[w] + n_off_topic[w]
        rows.append(
            {
                "match_id": match_id,
                "window_index": w,
                "ts_video_ms_start": w * window_ms,
                "window_s": window_ms // 1000,
                "n_messages": n,
                "n_unique": n_unique,
                "unique_ratio": n_unique / n if n else 0.0,
                "n_chatters": len(chatters[w]),
                "n_superchat": n_superchat[w],
                "n_member": n_member[w],
                "n_words": n_words[w],
                "n_shouting": n_shouting[w],
                "n_elongated": n_elongated[w],
                "n_laugh": n_laugh[w],
                "n_positive": label_counts[w].get("positive", 0),
                "n_negative": label_counts[w].get("negative", 0),
                "n_neutral": label_counts[w].get("neutral", 0),
                "n_mixed": label_counts[w].get("mixed", 0),
                "mean_sentiment_score": mean_score,
                "sentiment_volatility": volatility,
                "n_on_topic": n_on_topic[w],
                "n_off_topic": n_off_topic[w],
                "on_topic_ratio": (n_on_topic[w] / on_off_total) if on_off_total else None,
                "is_volume_peak": w in volume_peaks,
                "is_polarity_peak": w in polarity_peaks,
            }
        )
    df = pd.DataFrame(rows, columns=_WINDOW_COLUMNS)
    df.to_parquet(out_windows, index=False)

    # --- §8.3 per-entity polarity + share of voice (long format) ------------------------------
    ent_rows: list[dict] = []
    if has_entities:
        for (w, entity), cnt in sorted(ent_n.items()):
            if ent_total[entity] < int(tcfg["entity_min_count"]):
                continue
            ent_rows.append(
                {
                    "match_id": match_id,
                    "window_index": w,
                    "ts_video_ms_start": w * window_ms,
                    "entity": entity,
                    "n_messages": cnt,
                    "mean_sentiment_score": ent_sum[(w, entity)] / cnt if cnt else 0.0,
                    "share_of_voice": cnt / volume[w] if volume[w] else 0.0,
                }
            )
    pd.DataFrame(ent_rows, columns=_ENTITY_COLUMNS).to_parquet(out_entity, index=False)

    # --- aligned events + §8.4 reaction/recovery metrics --------------------------------------
    events_df = pd.DataFrame(events, columns=EVENT_CSV_COLUMNS)
    events_df.to_csv(out_events, index=False, encoding="utf-8")

    baseline_volume = _median([float(v) for v in volume_by_window.values()])
    baseline_polarity = _median(list(polarity_by_window.values())) if polarity_by_window else 0.0
    per_event = reaction_recovery_metrics(
        events,
        volume_by_window,
        polarity_by_window,
        window_ms,
        baseline_polarity,
        baseline_volume,
        int(tcfg["recovery_window_s"]) * 1000,
    )

    meta = {
        "match_id": match_id,
        "input": in_path.name,
        "has_entities": has_entities,
        "window_s": window_ms // 1000,
        "n_windows": len(windows_sorted),
        "n_messages": n_read,
        "n_events": len(events),
        "n_events_anchored": n_pre_anchored,
        "delay_ms": delay_ms,
        "delay_source": delay_source,
        "delay_score": delay_score,
        "baseline_volume": baseline_volume,
        "baseline_polarity": baseline_polarity,
        "n_volume_peaks": len(volume_peaks),
        "n_polarity_peaks": len(polarity_peaks),
        "event_metrics": per_event,
    }
    out_meta.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    _print_summary(match_id, out_windows, out_events, out_meta, meta)

    if tcfg.get("plot"):
        _render_figures(match_id, processed_dir, df, events_df, meta)

    return out_windows, out_events, out_meta


def _median(values: list[float]) -> float:
    """Plain median (used for the §8.4 baselines); ``0.0`` on an empty series."""
    n = len(values)
    if n == 0:
        return 0.0
    ordered = sorted(values)
    return ordered[n // 2] if n % 2 else (ordered[n // 2 - 1] + ordered[n // 2]) / 2


_WINDOW_COLUMNS = [
    "match_id",
    "window_index",
    "ts_video_ms_start",
    "window_s",
    "n_messages",
    "n_unique",
    "unique_ratio",
    "n_chatters",
    "n_superchat",
    "n_member",
    "n_words",
    "n_shouting",
    "n_elongated",
    "n_laugh",
    "n_positive",
    "n_negative",
    "n_neutral",
    "n_mixed",
    "mean_sentiment_score",
    "sentiment_volatility",
    "n_on_topic",
    "n_off_topic",
    "on_topic_ratio",
    "is_volume_peak",
    "is_polarity_peak",
]

_ENTITY_COLUMNS = [
    "match_id",
    "window_index",
    "ts_video_ms_start",
    "entity",
    "n_messages",
    "mean_sentiment_score",
    "share_of_voice",
]


def _print_summary(match_id, out_windows, out_events, out_meta, meta):
    delay_s = meta["delay_ms"] / 1000
    print(f"\n=== Stage 4 / temporal {match_id} ===")
    print(f"[read]   {meta['n_messages']} mensagens ({meta['input']})")
    print(
        f"[window] {meta['n_windows']} janelas de {meta['window_s']}s | "
        f"picos: {meta['n_volume_peaks']} volume / {meta['n_polarity_peaks']} polaridade"
    )
    print(
        f"[delay]  {delay_s:.0f}s ({meta['delay_source']}, score={meta['delay_score']:.1f}) | "
        f"{meta['n_events']} eventos alinhados"
    )
    print(f"[write]  {out_windows.name} + {out_events.name} + {out_meta.name}")


# --------------------------------------------------------------------------------------
# Figures (only under --plot)
# --------------------------------------------------------------------------------------
def _render_figures(match_id, processed_dir, window_df, events_df, meta):
    """Save the two timeline figures (D37 LinkedIn/538 style — shared ``plot_style`` layer).

    Lazy matplotlib import with the Agg backend (headless). Volume and polarity live in two
    stacked panels sharing the x axis — never a dual-axis (twinx) chart.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    import plot_style as ps

    minutes = window_df["ts_video_ms_start"] / 60_000
    events = [
        ev for ev in events_df.to_dict("records")
        if ev.get("ts_video_ms_est") is not None
        and not (isinstance(ev["ts_video_ms_est"], float) and ev["ts_video_ms_est"] != ev["ts_video_ms_est"])
    ]
    delay_s = meta["delay_ms"] / 1000
    rc = ps.rc_params()

    # --- Figure A: volume + mean polarity, two stacked panels ---------------------------------
    with plt.rc_context(rc):
        fig, (ax_vol, ax_pol) = ps.new_figure(nrows=2, height_ratios=[3, 2], sharex=True)
        fig.subplots_adjust(hspace=0.35)
        ax_vol.fill_between(minutes, window_df["n_messages"], color=_C_VOL, alpha=0.25,
                            step="mid")
        ax_vol.plot(minutes, window_df["n_messages"], color=_C_VOL, linewidth=1.2,
                    drawstyle="steps-mid")
        ax_vol.set_ylabel("Mensagens por janela")
        ps.pt_thousands(ax_vol)
        ps.mark_events(ax_vol, events)

        ax_pol.plot(minutes, window_df["mean_sentiment_score"], color=_C_POS, linewidth=1.6)
        ax_pol.axhline(0, color="#333333", linewidth=0.8)
        ax_pol.set_ylabel("Polaridade média (−1 a +1)")
        ax_pol.set_ylim(-1, 1)
        ax_pol.set_xlabel("Minuto do vídeo (corrigido pelo delay do broadcast)")
        ps.mark_events(ax_pol, events, label=False)

        ps.add_header(
            fig, "Volume e polaridade do chat",
            f"Mensagens por janela de {meta['window_s']}s e polaridade média · linhas laranja "
            f"= eventos da partida (delay {delay_s:.0f}s, {meta['delay_source']})",
        )
        ps.add_footer(fig, right=match_id)
        out_a = processed_dir / f"{match_id}_timeline.png"
        ps.save(fig, out_a)

    # --- Figure B: 100% stacked class distribution per window ---------------------------------
    totals = (
        window_df[["n_positive", "n_neutral", "n_negative", "n_mixed"]].sum(axis=1).replace(0, 1)
    )
    with plt.rc_context(rc):
        fig2, ax = ps.new_figure(margins={"top": 0.80})
        bottom = 0.0
        for col, color, lbl in [
            ("n_positive", _C_POS, "positivo"),
            ("n_neutral", _C_NEU, "neutro"),
            ("n_negative", _C_NEG, "negativo"),
            ("n_mixed", "#762A83", "misto"),
        ]:
            share = window_df[col] / totals
            ax.fill_between(minutes, bottom, bottom + share, color=color, label=lbl, step="mid")
            bottom = bottom + share
        ax.set_ylim(0, 1)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _pos: f"{v:.0%}"))
        ax.set_xlabel("Minuto do vídeo (corrigido pelo delay do broadcast)")
        ax.set_ylabel("Fatia das mensagens")
        ps.top_legend(ax)
        ps.mark_events(ax, events, label=False)
        ps.add_header(
            fig2, "Distribuição de sentimento por janela",
            f"Fatia de cada classe de sentimento por janela de {meta['window_s']}s · linhas "
            "laranja = eventos da partida",
        )
        ps.add_footer(fig2, right=match_id)
        out_b = processed_dir / f"{match_id}_sentiment_distribution_timeline.png"
        ps.save(fig2, out_b)

    print(f"[plot]   {out_a.name} + {out_b.name}")


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Stage 4 — event-aligned, delay-corrected temporal analysis (PT)."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--match", help="match_id to process (from config.yaml)")
    group.add_argument("--all", action="store_true", help="process every match in config.yaml")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="path to config.yaml")
    parser.add_argument("--window-s", type=int, default=None, help="override temporal.window_s")
    parser.add_argument(
        "--stream-delay-s", type=float, default=None,
        help="force a manual stream delay (seconds); skips auto-calibration",
    )
    parser.add_argument("--plot", action="store_true", help="also render + save the timeline figures")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    processed_dir = REPO_ROOT / cfg["paths"]["processed_dir"]
    events_dir = REPO_ROOT / cfg["paths"]["events_dir"]
    processed_dir.mkdir(parents=True, exist_ok=True)

    base_cfg = {**_DEFAULT_TEMPORAL_CFG, **(cfg.get("temporal") or {})}
    if args.window_s is not None:
        base_cfg["window_s"] = args.window_s
    if args.stream_delay_s is not None:
        base_cfg["stream_delay_s"] = args.stream_delay_s
    base_cfg["plot"] = args.plot

    matches = cfg.get("matches", [])
    by_id = {m["match_id"]: m for m in matches}
    if args.all:
        selected = list(by_id)
    else:
        if args.match not in by_id:
            parser.error(f"match_id {args.match!r} not in config. Known: {', '.join(by_id)}")
        selected = [args.match]

    for match_id in selected:
        # Per-match stream_delay_s (registry entry) overrides the global temporal default, unless
        # a --stream-delay-s CLI flag already forced it.
        tcfg = dict(base_cfg)
        if args.stream_delay_s is None and by_id[match_id].get("stream_delay_s") is not None:
            tcfg["stream_delay_s"] = by_id[match_id]["stream_delay_s"]
        run_match(match_id, processed_dir, events_dir, tcfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
