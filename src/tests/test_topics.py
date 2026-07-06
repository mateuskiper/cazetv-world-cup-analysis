"""Unit tests for Stage 3 Track A (src/topics.py).

Covers the pure logic — tokenization (bracket-token toggles, stopwords, min-length), window
bucketing, and top-K selection — without scikit-learn, so the suite stays fast and dep-free. The
end-to-end ``run_match`` path is exercised behind ``pytest.importorskip("sklearn")`` so it only runs
when the ``nlp`` group is installed.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))
import topics  # noqa: E402

STOPWORDS = frozenset({"de", "que", "jogo", "bola"})


# ---- tokenizer -------------------------------------------------------------------------
def test_tokenizer_keeps_words_drops_stopwords_and_short():
    tok = topics.make_tokenizer(STOPWORDS)
    assert tok("juiz ladrao de novo") == ["juiz", "ladrao", "novo"]  # 'de' stop, all >=3 chars
    assert tok("o var e") == ["var"]  # 'o'/'e' too short, kept token 'var'


def test_tokenizer_lowercases_words_but_preserves_bracket_tokens():
    tok = topics.make_tokenizer(STOPWORDS)
    assert tok("GOOOL [LAUGH]") == ["goool", "[LAUGH]"]


def test_tokenizer_laugh_toggle():
    on = topics.make_tokenizer(STOPWORDS, include_laugh=True)
    off = topics.make_tokenizer(STOPWORDS, include_laugh=False)
    assert on("massa [LAUGH]") == ["massa", "[LAUGH]"]
    assert off("massa [LAUGH]") == ["massa"]


def test_tokenizer_emoji_emote_toggle():
    off = topics.make_tokenizer(STOPWORDS)  # default excludes emoji/emote
    on = topics.make_tokenizer(STOPWORDS, include_emoji_emote=True)
    assert off("gol [EMOJI_BR_FLAG] [EMOTE_membergg]") == ["gol"]
    assert on("gol [EMOJI_BR_FLAG] [EMOTE_membergg]") == [
        "gol",
        "[EMOJI_BR_FLAG]",
        "[EMOTE_membergg]",
    ]


def test_tokenizer_strips_edge_punctuation():
    tok = topics.make_tokenizer(STOPWORDS)
    assert tok("gol!!! (penalti),") == ["gol", "penalti"]


# ---- window bucketing ------------------------------------------------------------------
def test_window_index_buckets_on_boundary():
    assert topics.window_index(0, 60_000) == 0
    assert topics.window_index(59_999, 60_000) == 0
    assert topics.window_index(60_000, 60_000) == 1
    assert topics.window_index(130_000, 60_000) == 2


# ---- top-K selection -------------------------------------------------------------------
def test_select_top_k_ranks_by_count_then_tfidf():
    terms = [
        ("gol", 10, 0.2),
        ("juiz", 4, 0.9),
        ("var", 4, 0.5),
        ("rare", 2, 0.99),  # below min_count -> dropped
    ]
    top = topics.select_top_k(terms, top_k=3, min_count=3)
    assert [t[0] for t in top] == ["gol", "juiz", "var"]  # count desc, then tfidf desc


def test_select_top_k_min_count_floor_and_limit():
    terms = [("a", 5, 0.1), ("b", 5, 0.1), ("c", 2, 0.1)]
    top = topics.select_top_k(terms, top_k=1, min_count=3)
    assert len(top) == 1 and top[0][1] >= 3


# ---- stopword loader -------------------------------------------------------------------
def test_load_stopwords_reads_default_resource():
    sw = topics.load_stopwords()
    assert "de" in sw and "gente" in sw
    assert all(w == w.lower() for w in sw)


# ---- end-to-end run_match (needs scikit-learn) -----------------------------------------
def _record(message_id: str, ts_video_ms: int, text_clean: str) -> dict:
    return {
        "match_id": "M",
        "message_id": message_id,
        "ts_video_ms": ts_video_ms,
        "author_id": "u",
        "author_type": "normal",
        "text_raw": text_clean,
        "text_clean": text_clean,
        "sentiment_label": "neutral",
        "sentiment_score": 0.0,
    }


def test_run_match_writes_parquet_and_keeps_repeats(tmp_path):
    pytest.importorskip("sklearn")
    pytest.importorskip("pandas")
    processed = tmp_path / "processed"
    processed.mkdir()

    # Window 0 (0-60s): "juiz ladrao" repeated 5x (copypasta) should dominate its window (D8).
    # Window 1 (60-120s): calmer chatter. min_df=1 so the tiny fixture keeps terms.
    records = []
    for i in range(5):
        records.append(_record(f"a{i}", i * 1000, "juiz ladrao roubo"))
    records.append(_record("b0", 65_000, "que golaco rapaz"))
    records.append(_record("b1", 66_000, "golaco demais rapaz"))

    in_path = processed / "M.messages.sentiment.jsonl"
    with open(in_path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    tcfg = {**topics._DEFAULT_TOPICS_CFG, "window_s": 60, "min_df": 1, "min_count": 1, "top_k": 10}
    parquet_path, csv_path = topics.run_match("M", processed, tcfg)

    import pandas as pd

    df = pd.read_parquet(parquet_path)
    assert list(df.columns) == topics._OUTPUT_COLUMNS
    assert set(df["window_index"]) == {0, 1}

    # D8 keep-repeats: the copypasta term is counted 5x and tops window 0.
    w0_top = df[(df["window_index"] == 0) & (df["rank"] == 1)].iloc[0]
    assert w0_top["ngram"] in {"juiz", "ladrao", "roubo", "juiz ladrao", "ladrao roubo"}
    assert w0_top["count"] == 5
    assert w0_top["n_messages_window"] == 5

    # The companion CSV holds exactly the rank-1 row per window and drops the rank column.
    top1 = pd.read_csv(csv_path)
    assert "rank" not in top1.columns
    assert len(top1) == 2
