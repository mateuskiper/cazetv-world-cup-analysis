"""Reporting layer — the five headline visualizations + the per-event report.

Answers the five product questions from the processed artifacts (nearly read-only):
1. words per minute (bar) — ``temporal_windows.parquet`` ``n_words`` aggregated to minutes;
2. people mentions per minute (stacked bar) — re-streams ``messages.topics.jsonl`` counting
   **every** lexicon mention via the pure topics_b helpers (the persisted ``target_entity``
   keeps only one entity per message, which undercounts a mention chart);
3. sentiment per minute — 100% stacked class shares + mean-polarity panel + a heuristic
   mood band (euforia / otimismo / neutro / pessimismo / revolta) from polarity × volume-z ×
   intensity signals (shouting/elongation/laughter);
4. event cards — events (``events.aligned.csv``) × Track-A top n-grams ("what the chat said")
   × §8.4 reaction metrics × the sentiment distribution in the reaction window; chat-detected
   volume peaks with no nearby ground-truth event become "chat moments";
5. blame per event — per reaction window, entities ranked by **negative-mention count**
   (not just mean polarity): the "culpado", plus the top positive "herói".

Outputs under ``src/data/processed/``: ``<match_id>_report_*.png`` (5 figures) and
``<match_id>.report.md``. Core deps only (pandas/matplotlib); the pure helpers (mood
labeling, blame ranking, n-gram lookup) import nothing heavy and unit-test dep-free.

Colors follow the dataviz method: RdBu diverging pair for polarity (project standard),
validated darker RdBu steps for the mood band, fixed-order Okabe-Ito for entity identity
(assigned by total mentions, never cycled), events in the #D95F02 accent. Layout,
typography, and export resolution come from the shared ``plot_style`` layer (D37):
538-style gray surface, bold left header + subtitle, source footer, 2400x1256 px
(LinkedIn 1.91:1).

CLI (repo root): ``uv run python src/report.py --match <match_id>`` or ``--all``.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

# Allow ``uv run python src/report.py`` (script run, no package) to import siblings.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from collect import DEFAULT_CONFIG, REPO_ROOT, load_config  # noqa: E402
import plot_style as ps  # noqa: E402  (D37 presentation layer; dep-free at import)
from temporal import _robust_z  # noqa: E402  (reuse — same robust stats as Stage 4)
from topics import window_index  # noqa: E402
from topics_b import load_entity_lexicon, match_lexicon_entities  # noqa: E402 (pure, dep-free)

MINUTE_MS = 60_000

# Diverging pair + neutrals (project standard, see temporal.py) — never green/red.
C_POS = "#2166AC"
C_NEG = "#B2182B"
C_NEU = "#BBBBBB"
C_MIXED = "#762A83"
C_VOL = "#4393C3"
C_VOL_PEAK = "#2166AC"
C_EVENT = "#D95F02"
C_INK = "#333333"

# Mood band: darker RdBu steps + neutral gray midpoint (validated, see module docstring).
MOOD_COLORS = {
    "euforia": "#2166AC",
    "otimismo": "#4393C3",
    "neutro": "#DDDDDD",
    "pessimismo": "#D6604D",
    "revolta": "#B2182B",
}
MOOD_ORDER = ["euforia", "otimismo", "neutro", "pessimismo", "revolta"]

# Okabe-Ito categorical order for entities (fixed order, never cycled; overflow -> "outros").
ENTITY_COLORS = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00"]
C_OTHER = "#999999"

# Entity types that count as "pessoas" for the mention chart (viz 2).
PERSON_TYPES = {"player", "coach", "caster", "referee"}

# Stage-2b emotion sidecar: fixed color per class (Okabe-Ito; "others" is neutral gray)
# and pt-BR display names. Order is the legend/stack order — never cycled.
EMOTION_ORDER = ["joy", "anger", "sadness", "surprise", "fear", "disgust", "others"]
EMOTION_COLORS = {
    "joy": "#0072B2", "anger": "#D55E00", "sadness": "#56B4E9", "surprise": "#E69F00",
    "fear": "#CC79A7", "disgust": "#009E73", "others": "#BBBBBB",
}
EMOTION_PT = {
    "joy": "alegria", "anger": "raiva", "sadness": "tristeza", "surprise": "surpresa",
    "fear": "medo", "disgust": "nojo", "others": "outros",
}

_DEFAULT_REPORT_CFG = {
    "top_entities": 6,        # stacked-mention series before folding into "outros"
    "blame_min_mentions": 5,  # min mentions in the reaction window to be blamable
    "blame_span_s": 600,      # reaction span per event for blame/§8.4-style aggregation
    "blame_top_k": 5,         # entities shown per event in the blame figure
    "mood_z_hot": 2.0,        # volume robust-z that marks a "hot" minute
    "mood_pol_eps": 0.03,     # minimum |polarity| for a hot minute to take a direction
    "mood_pol_mild": 0.08,    # sustained optimism/pessimism threshold
    "mood_pol_strong": 0.20,  # strong polarity that, with hype, upgrades to euforia/revolta
    "mood_hype_hot": 0.35,    # (shouting+elongated+laugh)/messages ratio counting as hype
    "event_ngram_k": 5,       # top n-grams quoted per event card
    "peak_event_gap_min": 2,  # volume peak further than this from any event => "chat moment"
}

_SPIKE_EVENT_TYPES = {"goal", "penalty", "red_card", "var", "big_chance"}


# --------------------------------------------------------------------------------------
# Pure helpers — no pandas/matplotlib, unit-testable without the heavy deps.
# --------------------------------------------------------------------------------------
def label_window_mood(
    volume_z: float,
    mean_score: float,
    intensity_ratio: float,
    laugh_ratio: float,
    cfg: dict | None = None,
) -> str:
    """Heuristic mood label for one minute (the viz-3 band).

    ``euforia``/``revolta`` = a volume spike with a polarity direction, or strong polarity
    carried by hype signals (CAPS/elongation/laughter); ``otimismo``/``pessimismo`` =
    sustained polarity without the spike; else ``neutro``. Coarse by design — the §8
    aggregates stay the quantitative source; this is the qualitative strip on top.
    """
    c = {**_DEFAULT_REPORT_CFG, **(cfg or {})}
    hype = intensity_ratio + laugh_ratio
    if volume_z >= c["mood_z_hot"] and mean_score >= c["mood_pol_eps"]:
        return "euforia"
    if volume_z >= c["mood_z_hot"] and mean_score <= -c["mood_pol_eps"]:
        return "revolta"
    if mean_score >= c["mood_pol_strong"] and hype >= c["mood_hype_hot"]:
        return "euforia"
    if mean_score <= -c["mood_pol_strong"] and hype >= c["mood_hype_hot"]:
        return "revolta"
    if mean_score >= c["mood_pol_mild"]:
        return "otimismo"
    if mean_score <= -c["mood_pol_mild"]:
        return "pessimismo"
    return "neutro"


def rank_blame(entity_rows: list[dict], min_mentions: int = 5) -> dict:
    """Rank entities in an event's reaction window by blame (§8.3, "who gets blamed?").

    ``entity_rows``: ``{"entity", "n_messages", "n_negative", "n_positive"}`` aggregated over
    the reaction window. Blame is ranked by **negative-mention count** (ties → higher negative
    share): being merely discussed is not being blamed, and a positive-mean entity can still
    absorb the most anger. Returns ``{"culpado", "heroi", "ranked"}`` (names or ``None``).
    """
    eligible = [r for r in entity_rows if r.get("n_messages", 0) >= min_mentions]
    ranked = sorted(
        eligible,
        key=lambda r: (-r.get("n_negative", 0),
                       -(r.get("n_negative", 0) / r["n_messages"] if r.get("n_messages") else 0.0)),
    )
    culpado = ranked[0]["entity"] if ranked and ranked[0].get("n_negative", 0) > 0 else None
    by_pos = sorted(eligible, key=lambda r: -r.get("n_positive", 0))
    heroi = by_pos[0]["entity"] if by_pos and by_pos[0].get("n_positive", 0) > 0 else None
    return {"culpado": culpado, "heroi": heroi, "ranked": ranked}


def coalesce_minutes(minutes: list[int], max_gap: int = 1) -> list[list[int]]:
    """Group sorted peak minutes into episodes: consecutive (within ``max_gap``) minutes are
    one chat moment, not N near-identical cards (a 12-minute VAR meltdown is one episode)."""
    groups: list[list[int]] = []
    for m in sorted(minutes):
        if groups and m - groups[-1][-1] <= max_gap:
            groups[-1].append(m)
        else:
            groups.append([m])
    return groups


def top_ngrams_for_event(
    ngram_rows: list[dict], ts_ms: int, window_ms: int, k: int = 5
) -> list[str]:
    """Top-k n-grams around an event: its Track-A window and the next one (reaction lag).

    ``ngram_rows``: dicts with ``window_index``/``ngram``/``count`` (Track-A grain, typically
    60 s — pass *that* ``window_ms``, not the Stage-4 one). Merged by summed count.
    """
    w = window_index(ts_ms, window_ms)
    counts: Counter = Counter()
    for row in ngram_rows:
        if row["window_index"] in (w, w + 1):
            counts[row["ngram"]] += int(row["count"])
    return [ng for ng, _ in counts.most_common(k)]


# --------------------------------------------------------------------------------------
# Streaming pass over the per-message JSONL (mentions + per-window entity label counts)
# --------------------------------------------------------------------------------------
def scan_messages(
    jsonl_path: Path, alias_index: dict, window_ms: int
) -> tuple[Counter, dict, Counter]:
    """One streaming pass over ``messages.topics.jsonl`` (never a full DataFrame).

    Returns:
    - ``mentions_per_minute``: ``(minute, canonical) -> count`` of **every** lexicon mention
      of a person-type entity (viz 2; keep-repeats, all matches per message);
    - ``entity_labels``: ``(stage4_window, target_entity) -> Counter(sentiment_label)``
      (viz 5 blame input — aspect grain, consistent with §8.3);
    - ``mention_totals``: ``canonical -> total mentions`` (series order for viz 2).
    """
    mentions_per_minute: Counter = Counter()
    mention_totals: Counter = Counter()
    entity_labels: dict = defaultdict(Counter)

    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            ts = r.get("ts_video_ms")
            if ts is None:
                continue
            minute = window_index(ts, MINUTE_MS)

            text = r.get("text_clean") or ""
            if text:
                for ent in match_lexicon_entities(text, alias_index):
                    if ent.get("type") in PERSON_TYPES:
                        canonical = ent["canonical"]
                        mentions_per_minute[(minute, canonical)] += 1
                        mention_totals[canonical] += 1

            entity = r.get("target_entity")
            label = r.get("sentiment_label")
            if entity and label:
                entity_labels[(window_index(ts, window_ms), entity)][label] += 1

    return mentions_per_minute, entity_labels, mention_totals


def load_emotions_per_minute(path: Path) -> tuple[Counter, Counter]:
    """Stream the Stage-2b emotion sidecar into ``(minute, label) -> count`` + label totals."""
    per_minute: Counter = Counter()
    totals: Counter = Counter()
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            ts = r.get("ts_video_ms")
            label = r.get("emotion_label")
            if ts is None or not label:
                continue
            minute = window_index(ts, MINUTE_MS)
            per_minute[(minute, label)] += 1
            totals[label] += 1
    return per_minute, totals


def blame_rows_for_span(entity_labels: dict, w_start: int, w_end: int) -> list[dict]:
    """Aggregate the per-window entity label counts over ``[w_start, w_end]`` (inclusive)."""
    agg: dict[str, Counter] = defaultdict(Counter)
    for (w, entity), labels in entity_labels.items():
        if w_start <= w <= w_end:
            agg[entity].update(labels)
    return [
        {
            "entity": entity,
            "n_messages": sum(labels.values()),
            "n_negative": labels.get("negative", 0),
            "n_positive": labels.get("positive", 0),
        }
        for entity, labels in agg.items()
    ]


# --------------------------------------------------------------------------------------
# Per-match report
# --------------------------------------------------------------------------------------
def run_match(
    match_id: str, processed_dir: Path, rcfg: dict, display_title: str | None = None
) -> Path:
    """Build the five figures + ``<match_id>.report.md``; returns the report path."""
    import pandas as pd

    display_title = display_title or ps.humanize_match({"match_id": match_id})

    windows_pq = processed_dir / f"{match_id}.temporal_windows.parquet"
    if not windows_pq.exists():
        raise FileNotFoundError(f"{windows_pq.name} não encontrado — rode src/temporal.py primeiro.")
    wdf = pd.read_parquet(windows_pq)
    if "n_words" not in wdf.columns:
        raise SystemExit(
            f"{windows_pq.name} não tem a coluna n_words — re-rode src/temporal.py (Stage 4 atual)."
        )
    window_ms = int(wdf["window_s"].iloc[0]) * 1000

    meta_path = processed_dir / f"{match_id}.temporal_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}

    events_csv = processed_dir / f"{match_id}.events.aligned.csv"
    events = []
    if events_csv.exists():
        edf = pd.read_csv(events_csv)
        events = [
            ev for ev in edf.to_dict("records")
            if ev.get("ts_video_ms_est") is not None and pd.notna(ev.get("ts_video_ms_est"))
        ]

    ngrams_pq = processed_dir / f"{match_id}.ngrams_per_window.parquet"
    ngram_rows, ngram_window_ms = [], MINUTE_MS
    if ngrams_pq.exists():
        ndf = pd.read_parquet(ngrams_pq)
        ngram_window_ms = int(ndf["window_s"].iloc[0]) * 1000
        ngram_rows = ndf[["window_index", "ngram", "count"]].to_dict("records")

    jsonl_path = processed_dir / f"{match_id}.messages.topics.jsonl"
    mentions_per_minute: Counter = Counter()
    entity_labels: dict = {}
    mention_totals: Counter = Counter()
    if jsonl_path.exists():
        _, alias_index = load_entity_lexicon()
        mentions_per_minute, entity_labels, mention_totals = scan_messages(
            jsonl_path, alias_index, window_ms
        )
    else:
        print(f"[warn] {jsonl_path.name} ausente — viz 2 (menções) e viz 5 (culpado) desativadas.")

    # --- minute-grain aggregation of the Stage-4 windows --------------------------------------
    wdf = wdf.copy()
    wdf["minute"] = (wdf["ts_video_ms_start"] // MINUTE_MS).astype(int)
    per_min = wdf.groupby("minute").agg(
        n_messages=("n_messages", "sum"),
        n_words=("n_words", "sum"),
        n_shouting=("n_shouting", "sum"),
        n_elongated=("n_elongated", "sum"),
        n_laugh=("n_laugh", "sum"),
        n_positive=("n_positive", "sum"),
        n_negative=("n_negative", "sum"),
        n_neutral=("n_neutral", "sum"),
        n_mixed=("n_mixed", "sum"),
        score_weight=("mean_sentiment_score", lambda s: (s * wdf.loc[s.index, "n_messages"]).sum()),
    ).reset_index()
    per_min["mean_score"] = per_min["score_weight"] / per_min["n_messages"].replace(0, 1)

    volumes = per_min["n_messages"].astype(float).tolist()
    zs = _robust_z(volumes)
    per_min["volume_z"] = zs
    per_min["mood"] = [
        label_window_mood(
            z,
            row.mean_score,
            (row.n_shouting + row.n_elongated) / row.n_messages if row.n_messages else 0.0,
            row.n_laugh / row.n_messages if row.n_messages else 0.0,
            rcfg,
        )
        for z, row in zip(zs, per_min.itertuples())
    ]

    # --- event cards + chat moments ------------------------------------------------------------
    metrics_by_ts = {m.get("ts_video_ms_est"): m for m in meta.get("event_metrics", [])}
    # Blame/reaction span after each event, in Stage-4 windows (§8.4 lookahead).
    recovery_windows = max(1, int(rcfg["blame_span_s"]) * 1000 // window_ms)

    event_cards = []
    for ev in events:
        ts = int(ev["ts_video_ms_est"])
        w = window_index(ts, window_ms)
        span_rows = blame_rows_for_span(entity_labels, w, w + recovery_windows)
        blame = rank_blame(span_rows, int(rcfg["blame_min_mentions"]))
        minute_bin = window_index(ts, MINUTE_MS)
        sl = per_min[per_min["minute"].between(minute_bin, minute_bin + 1)]
        n = int(sl["n_messages"].sum())
        card = {
            "minute": ev.get("minute"),
            "event_type": ev.get("event_type"),
            "team": ev.get("team") if isinstance(ev.get("team"), str) else "",
            "player": ev.get("player") if isinstance(ev.get("player"), str) else "",
            "ts_video_ms_est": ts,
            "ngrams": top_ngrams_for_event(ngram_rows, ts, ngram_window_ms, int(rcfg["event_ngram_k"])),
            "n_messages": n,
            "pct_negative": (100.0 * sl["n_negative"].sum() / n) if n else 0.0,
            "pct_positive": (100.0 * sl["n_positive"].sum() / n) if n else 0.0,
            "mean_score": (sl["score_weight"].sum() / n) if n else 0.0,
            "culpado": blame["culpado"],
            "heroi": blame["heroi"],
            "blame_ranked": blame["ranked"],
            "metrics": metrics_by_ts.get(ts, {}),
            "is_ground_truth": True,
        }
        event_cards.append(card)

    # Volume peaks far from any known event become "chat moments" labeled by their n-grams.
    # Consecutive peak minutes are one episode (coalesced), represented by their loudest minute.
    gap_min = int(rcfg["peak_event_gap_min"])
    event_minutes = {window_index(int(ev["ts_video_ms_est"]), MINUTE_MS) for ev in events}
    peak_minutes = [
        int(row.minute)
        for row in per_min[per_min["volume_z"] >= rcfg["mood_z_hot"]].itertuples()
        if not any(abs(row.minute - em) <= gap_min for em in event_minutes)
    ]
    chat_moments = []
    for group in coalesce_minutes(peak_minutes):
        sl = per_min[per_min["minute"].isin(group)]
        rep = int(sl.loc[sl["n_messages"].idxmax(), "minute"])  # loudest minute of the episode
        ts = rep * MINUTE_MS
        w0 = window_index(group[0] * MINUTE_MS, window_ms)
        w1 = window_index(group[-1] * MINUTE_MS, window_ms) + recovery_windows
        blame = rank_blame(
            blame_rows_for_span(entity_labels, w0, w1), int(rcfg["blame_min_mentions"])
        )
        n = int(sl["n_messages"].sum())
        span = f"{group[0]}–{group[-1]}" if len(group) > 1 else str(group[0])
        chat_moments.append(
            {
                "minute": span,
                "event_type": "momento do chat",
                "team": "", "player": "",
                "ts_video_ms_est": ts,
                "ngrams": top_ngrams_for_event(ngram_rows, ts, ngram_window_ms, int(rcfg["event_ngram_k"])),
                "n_messages": n,
                "pct_negative": 100.0 * sl["n_negative"].sum() / n if n else 0.0,
                "pct_positive": 100.0 * sl["n_positive"].sum() / n if n else 0.0,
                "mean_score": sl["score_weight"].sum() / n if n else 0.0,
                "culpado": blame["culpado"],
                "heroi": blame["heroi"],
                "blame_ranked": blame["ranked"],
                "metrics": {},
                "is_ground_truth": False,
            }
        )

    # --- optional Stage-2b emotion sidecar ------------------------------------------------------
    emotion_path = processed_dir / f"{match_id}.messages.emotion.jsonl"
    emotions_per_minute: Counter = Counter()
    emotion_totals: Counter = Counter()
    if emotion_path.exists():
        emotions_per_minute, emotion_totals = load_emotions_per_minute(emotion_path)

    # --- figures -------------------------------------------------------------------------------
    figures = _render_figures(
        match_id, processed_dir, per_min, mentions_per_minute, mention_totals,
        events, event_cards, chat_moments, rcfg, display_title,
    )
    if emotions_per_minute:
        figures.append(
            _render_emotion_figure(
                match_id, processed_dir, per_min, emotions_per_minute, events, display_title
            )
        )

    # --- report.md -----------------------------------------------------------------------------
    report_path = processed_dir / f"{match_id}.report.md"
    report_path.write_text(
        _build_report_md(
            match_id, meta, per_min, mention_totals, event_cards, chat_moments, figures,
            emotion_totals,
        ),
        encoding="utf-8",
    )
    print(f"[write]  {report_path.name} + {len(figures)} figuras")
    return report_path


# --------------------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------------------
def _render_figures(
    match_id, processed_dir, per_min, mentions_per_minute, mention_totals,
    events, event_cards, chat_moments, rcfg, display_title,
):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    from matplotlib.ticker import FuncFormatter

    out: list = []
    minutes = per_min["minute"].to_numpy()
    rc = ps.rc_params()
    pct = FuncFormatter(lambda v, _pos: f"{v:.0%}")

    # --- 1. words per minute -------------------------------------------------------------------
    with plt.rc_context(rc):
        fig, ax = ps.new_figure()
        hot = per_min["volume_z"] >= rcfg["mood_z_hot"]
        ax.bar(minutes, per_min["n_words"], width=1.0, color=C_VOL, edgecolor="none")
        ax.bar(minutes[hot], per_min["n_words"][hot], width=1.0, color=C_VOL_PEAK,
               edgecolor="none")
        ps.mark_events(ax, events)
        ax.set_xlabel("Minuto do vídeo")
        ax.set_ylabel("Palavras por minuto")
        ps.pt_thousands(ax)
        ps.add_header(
            fig, "Quando o chat explodiu?",
            "Palavras enviadas por minuto no chat · barras escuras = picos de volume · "
            "linhas laranja = lances da partida",
        )
        ps.add_footer(fig, right=display_title)
        p = processed_dir / f"{match_id}_report_words_per_minute.png"
        ps.save(fig, p); out.append(p)

    # --- 2. people mentions per minute (stacked, fixed-order categorical) ----------------------
    with plt.rc_context(rc):
        fig, ax = ps.new_figure(margins={"top": 0.80})
        top = [e for e, _ in mention_totals.most_common(int(rcfg["top_entities"]))]
        if mentions_per_minute:
            import numpy as np

            bottom = np.zeros(len(minutes), dtype=float)
            series = {e: np.array([mentions_per_minute.get((m, e), 0) for m in minutes],
                                  dtype=float)
                      for e in top}
            others = np.array(
                [sum(c for (m, e), c in mentions_per_minute.items() if m == mm and e not in top)
                 for mm in minutes], dtype=float,
            )
            for i, e in enumerate(top):
                ax.bar(minutes, series[e], width=1.0, bottom=bottom,
                       color=ENTITY_COLORS[i % len(ENTITY_COLORS)], label=e, edgecolor="none")
                bottom += series[e]
            if others.any():
                ax.bar(minutes, others, width=1.0, bottom=bottom, color=C_OTHER, label="outros",
                       edgecolor="none")
            ps.top_legend(ax)
        ps.mark_events(ax, events, label=False)
        ax.set_xlabel("Minuto do vídeo")
        ax.set_ylabel("Menções por minuto")
        ps.add_header(
            fig, "De quem o chat falou?",
            "Menções a jogadores e outras pessoas por minuto · linhas laranja = lances da partida",
        )
        ps.add_footer(fig, right=display_title)
        p = processed_dir / f"{match_id}_report_mentions_per_minute.png"
        ps.save(fig, p); out.append(p)

    # --- 3. sentiment per minute: shares + polarity + mood band --------------------------------
    with plt.rc_context(rc):
        fig, (ax1, ax2, ax3) = ps.new_figure(
            nrows=3, height_ratios=[3, 2, 0.7], sharex=True, margins={"top": 0.79},
        )
        fig.subplots_adjust(hspace=0.45)
        totals = (
            per_min[["n_positive", "n_neutral", "n_negative", "n_mixed"]].sum(axis=1).replace(0, 1)
        )
        bottom = None
        for col, color, lbl in [
            ("n_positive", C_POS, "positivo"),
            ("n_neutral", C_NEU, "neutro"),
            ("n_negative", C_NEG, "negativo"),
            ("n_mixed", C_MIXED, "misto"),
        ]:
            share = (per_min[col] / totals).to_numpy()
            ax1.bar(minutes, share, width=1.0, bottom=bottom, color=color, label=lbl,
                    edgecolor="none")
            bottom = share if bottom is None else bottom + share
        ax1.set_ylim(0, 1)
        ax1.yaxis.set_major_formatter(pct)
        ax1.set_ylabel("Fatia das mensagens")
        ps.top_legend(ax1)
        ps.mark_events(ax1, events, label=False)

        ax2.plot(minutes, per_min["mean_score"], color=C_POS, linewidth=1.6)
        ax2.axhline(0, color=C_INK, linewidth=0.8)
        ax2.set_ylabel("Polaridade média")
        ax2.set_ylim(-1, 1)
        ps.mark_events(ax2, events, label=False)

        for row in per_min.itertuples():
            ax3.barh(0, 1, left=row.minute, height=1, color=MOOD_COLORS[row.mood],
                     edgecolor="none")
        ax3.set_yticks([])
        ax3.grid(False)
        ax3.set_xlabel("Minuto do vídeo")
        ax3.set_ylabel("humor  ", rotation=0, ha="right", va="center")
        ax3.legend(
            handles=[Patch(facecolor=MOOD_COLORS[m], label=m) for m in MOOD_ORDER],
            loc="lower left", bbox_to_anchor=(0.0, 1.05), ncols=5, fontsize=9.5,
            handlelength=1.0, columnspacing=1.2, borderaxespad=0.0,
        )
        ps.add_header(
            fig, "Como o humor do chat mudou?",
            "Fatia de cada sentimento por minuto, polaridade média (−1 a +1) e a faixa de humor "
            "· linhas laranja = lances da partida",
        )
        ps.add_footer(fig, right=display_title)
        p = processed_dir / f"{match_id}_report_sentiment_per_minute.png"
        ps.save(fig, p); out.append(p)

    # --- 4. event timeline ----------------------------------------------------------------------
    with plt.rc_context(rc):
        fig, ax = ps.new_figure()
        ax.fill_between(minutes, per_min["n_messages"], color=C_VOL, alpha=0.35, step="mid")
        ax.plot(minutes, per_min["n_messages"], color=C_VOL_PEAK, linewidth=1.4,
                drawstyle="steps-mid")
        ps.mark_events(ax, event_cards)
        ymax = float(per_min["n_messages"].max()) if len(per_min) else 1.0
        for i, cm in enumerate(chat_moments):
            x = cm["ts_video_ms_est"] / MINUTE_MS
            lbl = " / ".join(cm["ngrams"][:2]) or "pico"
            y = ymax * (0.62 if i % 2 == 0 else 0.74)
            ax.text(x + 0.8, y, f"“{lbl}”", ha="left", va="top", fontsize=9,
                    color=ps.INK_MUTED, style="italic")
        ax.set_xlabel("Minuto do vídeo")
        ax.set_ylabel("Mensagens por minuto")
        ps.pt_thousands(ax)
        ps.add_header(
            fig, "O jogo visto pelo chat",
            "Mensagens por minuto · laranja = lances da partida · em itálico, o que o chat "
            "gritou nos picos sem evento no jogo",
        )
        ps.add_footer(fig, right=display_title)
        p = processed_dir / f"{match_id}_report_event_timeline.png"
        ps.save(fig, p); out.append(p)

    # --- 5. blame per event ----------------------------------------------------------------------
    cards = [c for c in event_cards if c["event_type"] in _SPIKE_EVENT_TYPES] or event_cards
    cards = (cards + chat_moments)[:9]
    cards = [c for c in cards if c["blame_ranked"]]
    if cards:
        ncols = min(3, len(cards))
        nrows = (len(cards) + ncols - 1) // ncols
        height = 2.2 + 2.0 * nrows
        absfmt = FuncFormatter(lambda v, _pos: f"{abs(v):.0f}")
        with plt.rc_context(rc):
            fig, axes = plt.subplots(nrows, ncols, figsize=(ps.FIGSIZE[0], height),
                                     squeeze=False)
            fig.subplots_adjust(
                left=0.105, right=0.97, top=1.0 - 1.30 / height, bottom=0.95 / height,
                hspace=0.85, wspace=0.62,
            )
            for ax in axes.flat[len(cards):]:
                ax.axis("off")
            for ax, card in zip(axes.flat, cards):
                ranked = card["blame_ranked"][: int(rcfg["blame_top_k"])][::-1]
                names = [r["entity"] for r in ranked]
                ax.barh(names, [r["n_negative"] for r in ranked], color=C_NEG, height=0.6)
                ax.barh(names, [-r["n_positive"] for r in ranked], color=C_POS, height=0.6)
                ax.axvline(0, color=C_INK, linewidth=0.8)
                ax.grid(False)
                ax.grid(True, axis="x", color=ps.GRID, linewidth=0.8)
                ax.xaxis.set_major_formatter(absfmt)
                word = ps.EVENT_LABELS.get(str(card["event_type"]).lower(),
                                           str(card["event_type"])).capitalize()
                who = card["player"] or card["team"]
                head = f"{word} · {who}" if who else word
                when = (f"min {card['minute']}" if card["is_ground_truth"]
                        else f"{card['minute']} min de vídeo")
                ax.set_title(
                    f"{head} ({when})\nmais criticado: {card['culpado'] or '—'}",
                    fontsize=10, loc="left", color=ps.INK,
                )
                ax.tick_params(labelsize=9.5)
            fig.legend(
                handles=[Patch(facecolor=C_NEG, label="menções negativas →"),
                         Patch(facecolor=C_POS, label="← menções positivas")],
                loc="upper right", bbox_to_anchor=(0.97, 0.985), ncols=2, fontsize=10,
            )
            span_min = int(rcfg["blame_span_s"]) // 60
            ps.add_header(
                fig, "Quem levou a culpa?",
                f"Menções negativas (vermelho) e positivas (azul) a cada pessoa nos "
                f"{span_min} minutos após o lance",
            )
            ps.add_footer(fig, right=display_title)
            p = processed_dir / f"{match_id}_report_blame_per_event.png"
            ps.save(fig, p); out.append(p)

    return out


def _render_emotion_figure(
    match_id, processed_dir, per_min, emotions_per_minute, events, display_title
):
    """100% stacked emotion shares per minute (Stage-2b sidecar present)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.ticker import FuncFormatter

    minutes = per_min["minute"].to_numpy()
    labels = [e for e in EMOTION_ORDER if any(emotions_per_minute.get((m, e), 0) for m in minutes)]
    series = {
        e: np.array([emotions_per_minute.get((m, e), 0) for m in minutes], dtype=float)
        for e in labels
    }
    totals = np.maximum(1.0, sum(series.values()))

    with plt.rc_context(ps.rc_params()):
        fig, ax = ps.new_figure(margins={"top": 0.80})
        bottom = np.zeros(len(minutes), dtype=float)
        for e in labels:
            share = series[e] / totals
            ax.bar(minutes, share, width=1.0, bottom=bottom, color=EMOTION_COLORS[e],
                   label=EMOTION_PT[e], edgecolor="none")
            bottom += share
        ps.mark_events(ax, events, label=False)
        ax.set_ylim(0, 1)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _pos: f"{v:.0%}"))
        ax.set_xlabel("Minuto do vídeo")
        ax.set_ylabel("Fatia das mensagens")
        ps.top_legend(ax)
        ps.add_header(
            fig, "Quais emoções dominaram o chat?",
            "Fatia de cada emoção por minuto (modelo GoEmotions PT) · qualitativo, sem validação "
            "gold · linhas laranja = lances da partida",
        )
        ps.add_footer(fig, right=display_title)
        p = processed_dir / f"{match_id}_report_emotions_per_minute.png"
        ps.save(fig, p)
    return p


# --------------------------------------------------------------------------------------
# report.md
# --------------------------------------------------------------------------------------
def _build_report_md(
    match_id, meta, per_min, mention_totals, event_cards, chat_moments, figures,
    emotion_totals=None,
):
    lines = [f"# Relatório — {match_id}", ""]
    delay_source = meta.get("delay_source", "none")
    lines.append(
        f"- Mensagens: **{meta.get('n_messages', '?')}** | janelas de {meta.get('window_s', '?')}s | "
        f"alinhamento: **{delay_source}** (score {meta.get('delay_score', 0):.1f})"
    )
    if delay_source in ("none",):
        lines.append(
            "- ⚠️ **Eixo NÃO calibrado com o relógio da partida** — preencha o CSV de eventos "
            "(src/events_api.py) para ancorar os minutos."
        )
    lines.append(
        "- ⚠️ Sentimento validado apenas com rótulos **silver** (pré-anotados, revisão humana "
        "pendente): acc 0.605 / macro-F1 0.462 — ver docs/pipeline/stage-2-sentiment.md."
    )
    lines.append("")

    lines.append("## Humor por minuto (heurística)")
    mood_counts = Counter(per_min["mood"])
    lines.append("| humor | minutos |")
    lines.append("|---|---|")
    for m in MOOD_ORDER:
        lines.append(f"| {m} | {mood_counts.get(m, 0)} |")
    lines.append("")

    if emotion_totals:
        lines.append("## Emoções (Stage 2b, sidecar — qualitativo, sem validação gold)")
        lines.append("| emoção | mensagens |")
        lines.append("|---|---|")
        for e in EMOTION_ORDER:
            if emotion_totals.get(e):
                lines.append(f"| {EMOTION_PT[e]} | {emotion_totals[e]} |")
        lines.append("")

    if mention_totals:
        lines.append("## Pessoas mais citadas (léxico, todas as menções)")
        lines.append("| entidade | menções |")
        lines.append("|---|---|")
        for e, n in mention_totals.most_common(10):
            lines.append(f"| {e} | {n} |")
        lines.append("")

    def _card_rows(cards, title):
        if not cards:
            return
        lines.append(f"## {title}")
        lines.append(
            "| minuto | evento | quem | o que o chat disse | msgs | %neg | %pos | polaridade "
            "| culpado | herói |"
        )
        lines.append("|---|---|---|---|---|---|---|---|---|---|")
        for c in cards:
            when = c["minute"]
            who = c["player"] or c["team"] or "—"
            said = ", ".join(c["ngrams"]) or "—"
            lines.append(
                f"| {when} | {c['event_type']} | {who} | {said} | {c['n_messages']} "
                f"| {c['pct_negative']:.0f}% | {c['pct_positive']:.0f}% | {c['mean_score']:+.2f} "
                f"| {c['culpado'] or '—'} | {c['heroi'] or '—'} |"
            )
        lines.append("")

    _card_rows(event_cards, "Eventos da partida (ground truth)")
    _card_rows(chat_moments, "Momentos detectados pelo chat (sem evento no ground truth)")

    if any(c["metrics"] for c in event_cards):
        lines.append("## Reação e recuperação (§8.4)")
        lines.append("| minuto | evento | reação (s) | pico (msgs) | magnitude | recuperação (s) |")
        lines.append("|---|---|---|---|---|---|")
        for c in event_cards:
            m = c["metrics"]
            if not m:
                continue
            rec = m.get("recovery_ms")
            lines.append(
                f"| {c['minute']} | {c['event_type']} | {m.get('reaction_ms', 0) / 1000:.0f} "
                f"| {m.get('peak_volume', '—')} | {m.get('peak_magnitude') or 0:.1f}× "
                f"| {'—' if rec is None else f'{rec / 1000:.0f}'} |"
            )
        lines.append("")

    lines.append("## Figuras")
    for p in figures:
        lines.append(f"- `{p.name}`")
    lines.append("")
    return "\n".join(lines)


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Reporting layer — the five headline visualizations + report.md."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--match", help="match_id to process (from config.yaml)")
    group.add_argument("--all", action="store_true", help="process every match in config.yaml")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="path to config.yaml")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    processed_dir = REPO_ROOT / cfg["paths"]["processed_dir"]
    processed_dir.mkdir(parents=True, exist_ok=True)
    rcfg = {**_DEFAULT_REPORT_CFG, **(cfg.get("report") or {})}

    matches = cfg.get("matches", [])
    known = [m["match_id"] for m in matches]
    if args.all:
        selected = known
    else:
        if args.match not in known:
            parser.error(f"match_id {args.match!r} not in config. Known: {', '.join(known)}")
        selected = [args.match]

    by_id = {m["match_id"]: m for m in matches}
    for match_id in selected:
        run_match(match_id, processed_dir, rcfg, display_title=ps.humanize_match(by_id[match_id]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
