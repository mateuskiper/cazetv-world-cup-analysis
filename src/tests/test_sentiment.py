"""Unit tests for Stage 2 sentiment (src/sentiment.py).

Covers the pure logic — label/score mapping, text selection, and the dedup-broadcast in
``classify_match`` — without loading the pysentimiento model (the analyzer is monkeypatched), so
the suite stays fast and GPU-free.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))
import sentiment  # noqa: E402


@pytest.mark.parametrize(
    "output,probas,label",
    [
        ("POS", {"POS": 0.9, "NEU": 0.07, "NEG": 0.03}, "positive"),
        ("NEG", {"POS": 0.05, "NEU": 0.15, "NEG": 0.80}, "negative"),
        ("NEU", {"POS": 0.20, "NEU": 0.70, "NEG": 0.10}, "neutral"),
    ],
)
def test_label_and_score_maps_three_classes(output, probas, label):
    got_label, got_score = sentiment.label_and_score(output, probas)
    assert got_label == label
    assert got_score == pytest.approx(probas["POS"] - probas["NEG"])
    assert -1.0 <= got_score <= 1.0


def test_score_sign_follows_polarity():
    assert sentiment.label_and_score("POS", {"POS": 0.8, "NEG": 0.1})[1] > 0
    assert sentiment.label_and_score("NEG", {"POS": 0.1, "NEG": 0.8})[1] < 0


def test_unknown_output_defaults_to_neutral():
    label, _ = sentiment.label_and_score("WHATEVER", {"POS": 0.0, "NEG": 0.0})
    assert label == "neutral"


def test_text_for_model_prefers_clean_then_falls_back_to_raw():
    assert sentiment._text_for_model({"text_clean": "gol", "text_raw": "gooool"}) == "gol"
    assert sentiment._text_for_model({"text_clean": "  ", "text_raw": "gooool"}) == "gooool"
    assert sentiment._text_for_model({"text_clean": None, "text_raw": None}) == ""


def _record(message_id: str, text_clean: str, text_raw: str = "x") -> dict:
    return {
        "match_id": "M",
        "message_id": message_id,
        "ts_video_ms": 0,
        "author_id": "u",
        "author_type": "normal",
        "text_raw": text_raw,
        "text_clean": text_clean,
    }


def test_classify_match_broadcasts_and_handles_empty(tmp_path, monkeypatch):
    interim = tmp_path / "interim"
    processed = tmp_path / "processed"
    interim.mkdir()
    processed.mkdir()
    records = [
        _record("a", "que golaço"),
        _record("b", "que golaço"),  # duplicate text -> must share the prediction
        _record("c", "juiz ladrao"),
        _record("d", "", text_raw=""),  # no textual signal -> neutral / 0.0
    ]
    in_path = interim / "M.messages.clean.jsonl"
    with open(in_path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Fake the model: deterministic predictions keyed by the unique texts, and assert the caller
    # only asks us to classify each unique text once (the dedup contract).
    table = {"que golaço": ("positive", 0.9), "juiz ladrao": ("negative", -0.8)}

    def fake_classify_texts(analyzer, texts):
        assert texts == list(dict.fromkeys(texts)), "duplicates must be collapsed before inference"
        return [table[t] for t in texts]

    monkeypatch.setattr(sentiment, "classify_texts", fake_classify_texts)

    out_path = sentiment.classify_match("M", interim, processed, analyzer=None)
    rows = [json.loads(line) for line in out_path.read_text(encoding="utf-8").splitlines()]

    by_id = {r["message_id"]: r for r in rows}
    assert by_id["a"]["sentiment_label"] == "positive"
    assert by_id["b"]["sentiment_label"] == "positive"  # broadcast to the duplicate
    assert by_id["a"]["sentiment_score"] == pytest.approx(0.9)
    assert by_id["c"]["sentiment_label"] == "negative"
    assert by_id["d"]["sentiment_label"] == "neutral"
    assert by_id["d"]["sentiment_score"] == 0.0
    # Mixed/sarcasm is deferred: is_sarcasm is always False this pass.
    assert all(r["is_sarcasm"] is False for r in rows)
    # Output is a canonical ChatMessage (transient helper key dropped, author_type preserved).
    assert "_model_text" not in by_id["a"]
    assert by_id["a"]["author_type"] == "normal"
