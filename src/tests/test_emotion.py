"""Unit tests for Stage 2b (src/emotion.py) — pure mapping + dedup-broadcast sidecar e2e.

The heavy model is never loaded: ``classify_texts`` is monkeypatched, mirroring
test_sentiment.py's approach.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))
import emotion  # noqa: E402


# ---- pure mapping -------------------------------------------------------------------------
def test_top_emotion_maps_label_and_confidence():
    assert emotion.top_emotion("joy", {"joy": 0.9, "anger": 0.1}) == ("joy", 0.9)
    label, score = emotion.top_emotion("ANGER", {"ANGER": 0.7})
    assert label == "anger" and score == 0.7
    assert emotion.top_emotion("", {}) == ("others", 0.0)


def test_top_emotion_handles_multilabel_output():
    # The pt model is GoEmotions-style: .output is a LIST; primary = highest-probability label.
    label, score = emotion.top_emotion(
        ["anger", "neutral"], {"anger": 0.6, "neutral": 0.8, "joy": 0.1}
    )
    assert label == "neutral" and score == 0.8
    # Empty list -> overall argmax of probas.
    assert emotion.top_emotion([], {"curiosity": 0.4, "joy": 0.2}) == ("curiosity", 0.4)


def test_ekman_group():
    assert emotion.ekman_group("admiration") == "joy"
    assert emotion.ekman_group("annoyance") == "anger"
    assert emotion.ekman_group("disappointment") == "sadness"
    assert emotion.ekman_group("curiosity") == "surprise"
    assert emotion.ekman_group("neutral") == "others"
    assert emotion.ekman_group("whatever") == "others"


# ---- e2e sidecar with dedup broadcast -------------------------------------------------------
def _record(message_id, ts, text):
    return {
        "match_id": "M", "message_id": message_id, "ts_video_ms": ts,
        "author_id": "u", "author_type": "normal",
        "text_raw": text, "text_clean": text,
    }


def test_classify_match_writes_sidecar_and_broadcasts(tmp_path, monkeypatch):
    interim = tmp_path / "interim"
    interim.mkdir()
    processed = tmp_path / "processed"
    processed.mkdir()

    records = [
        _record("a", 0, "que golaço"),
        _record("b", 1_000, "que golaço"),   # duplicate text -> classified once
        _record("c", 2_000, "juiz ladrão"),
        _record("d", 3_000, ""),             # empty -> others without hitting the model
    ]
    with open(interim / "M.messages.clean.jsonl", "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    calls = []

    def fake_classify(analyzer, texts):
        calls.append(list(texts))
        # Fine GoEmotions labels, as top_emotion would return them.
        mapping = {"que golaço": ("excitement", 0.9), "juiz ladrão": ("annoyance", 0.8)}
        return [mapping[t] for t in texts]

    monkeypatch.setattr(emotion, "classify_texts", fake_classify)
    out = emotion.classify_match("M", interim, processed, analyzer=None)

    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert [r["message_id"] for r in rows] == ["a", "b", "c", "d"]
    # Grouped Ekman label persisted alongside the fine one.
    assert rows[0]["emotion_label"] == rows[1]["emotion_label"] == "joy"
    assert rows[0]["emotion_raw"] == "excitement"
    assert rows[2]["emotion_label"] == "anger" and rows[2]["emotion_raw"] == "annoyance"
    assert rows[3]["emotion_label"] == "others" and rows[3]["emotion_score"] == 0.0
    # Sidecar shape only — no ChatMessage payload duplicated.
    assert set(rows[0]) == {
        "match_id", "message_id", "ts_video_ms", "emotion_label", "emotion_raw", "emotion_score",
    }
    # Dedup broadcast: the duplicate text was sent to the model once.
    assert calls == [["que golaço", "juiz ladrão"]]
