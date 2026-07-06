"""Unit tests for Stage 3 Track B (src/topics_b.py).

Covers the pure logic — lexicon loading / alias matching, target-entity selection, the on-topic
heuristic, and the per-entity aggregation — without BERTopic/spaCy, so the suite stays fast and
model-free. The end-to-end ``run_match`` path monkeypatches the two heavy stages (``assign_topics``
/ ``extract_entities``) so it exercises the read → broadcast → write plumbing without loading any
model (needs only pandas/pyarrow, gated with ``importorskip``).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))
import topics_b  # noqa: E402


# ---- lexicon loading -------------------------------------------------------------------
def _write_lexicon(tmp_path: Path) -> Path:
    data = {
        "_comment": "test fixture",
        "entities": [
            {"canonical": "Arbitragem", "type": "referee", "team": None,
             "aliases": ["juiz", "VAR", "árbitro"]},
            {"canonical": "Vinícius Júnior", "type": "player", "team": "BRA",
             "aliases": ["vini", "vini jr"]},
            {"canonical": "Brasil", "type": "team", "team": "BRA",
             "aliases": ["brasil", "seleção"]},
        ],
    }
    path = tmp_path / "entities.json"
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return path


def test_load_entity_lexicon_builds_lowercased_alias_index(tmp_path):
    entities, alias_index = topics_b.load_entity_lexicon(_write_lexicon(tmp_path))
    assert len(entities) == 3
    # aliases are normalized to lowercase, punctuation-stripped keys
    assert alias_index["juiz"]["canonical"] == "Arbitragem"
    assert alias_index["var"]["canonical"] == "Arbitragem"  # 'VAR' lowercased
    assert alias_index["vini jr"]["canonical"] == "Vinícius Júnior"  # multiword key


def test_load_default_lexicon_resource():
    """The shipped entities.json maps the Track-A top terms 'juiz'/'vini' to canonical entities."""
    _entities, alias_index = topics_b.load_entity_lexicon()
    assert alias_index["juiz"]["canonical"] == "Arbitragem"
    assert alias_index["vini"]["canonical"] == "Vinícius Júnior"


# ---- alias matching --------------------------------------------------------------------
def test_match_lexicon_entities_finds_words_in_order(tmp_path):
    _e, idx = topics_b.load_entity_lexicon(_write_lexicon(tmp_path))
    hits = topics_b.match_lexicon_entities("o juiz roubou o vini de novo", idx)
    assert [h["canonical"] for h in hits] == ["Arbitragem", "Vinícius Júnior"]


def test_match_lexicon_entities_matches_multiword_and_dedups(tmp_path):
    _e, idx = topics_b.load_entity_lexicon(_write_lexicon(tmp_path))
    # "vini jr" (2-gram) and a later bare "vini" resolve to the same entity -> single hit.
    hits = topics_b.match_lexicon_entities("golaço do vini jr, vini decide!", idx)
    assert [h["canonical"] for h in hits] == ["Vinícius Júnior"]


def test_match_lexicon_entities_none(tmp_path):
    _e, idx = topics_b.load_entity_lexicon(_write_lexicon(tmp_path))
    assert topics_b.match_lexicon_entities("que jogo sem graça", idx) == []


# ---- target-entity selection -----------------------------------------------------------
def _ent(canonical: str, etype: str) -> dict:
    return {"canonical": canonical, "type": etype}


def test_select_target_entity_prefers_priority_type_then_occurrence():
    # referee outranks team even though the team was mentioned first.
    hits = [_ent("Brasil", "team"), _ent("Arbitragem", "referee")]
    assert topics_b.select_target_entity(hits, []) == "Arbitragem"
    # among equal-priority hits, first occurrence wins.
    two_players = [_ent("Neymar", "player"), _ent("Vinícius Júnior", "player")]
    assert topics_b.select_target_entity(two_players, []) == "Neymar"


def test_select_target_entity_falls_back_to_ner_then_none():
    assert topics_b.select_target_entity([], ["Richarlison", "Casemiro"]) == "Richarlison"
    assert topics_b.select_target_entity([], ["  "]) is None
    assert topics_b.select_target_entity([], []) is None


# ---- NER surface hygiene ---------------------------------------------------------------
def test_is_ner_surface_rejects_stage1_bracket_tokens_and_junk():
    # real names pass
    assert topics_b._is_ner_surface("Richarlison") is True
    assert topics_b._is_ner_surface("Vini Jr") is True
    # Stage-1 bracket tokens / laughter / emoji-emote surfaces are rejected
    assert topics_b._is_ner_surface("[LAUGH]") is False
    assert topics_b._is_ner_surface("LAUGH") is False
    assert topics_b._is_ner_surface("EMOJI_FLAG_GBSCT") is False
    assert topics_b._is_ner_surface("EMOTE_HAND_PINK_WAVING") is False
    assert topics_b._is_ner_surface("   ") is False


# ---- on-topic heuristic ----------------------------------------------------------------
def test_is_on_topic():
    assert topics_b.is_on_topic(3, None) is True          # real cluster
    assert topics_b.is_on_topic(-1, None) is False         # outlier, no entity
    assert topics_b.is_on_topic(-1, "Arbitragem") is True  # outlier but names an entity
    assert topics_b.is_on_topic(None, "Brasil") is True
    assert topics_b.is_on_topic(None, None) is False


# ---- per-entity aggregation ------------------------------------------------------------
def test_aggregate_entity_sentiment_keeps_repeats_and_computes_shares():
    rows = [
        {"target_entity": "Arbitragem", "sentiment_score": -0.8, "sentiment_label": "negative"},
        {"target_entity": "Arbitragem", "sentiment_score": -0.6, "sentiment_label": "negative"},
        {"target_entity": "Brasil", "sentiment_score": 0.5, "sentiment_label": "positive"},
        {"target_entity": None, "sentiment_score": 0.0, "sentiment_label": "neutral"},  # skipped
    ]
    out = topics_b.aggregate_entity_sentiment(
        rows, type_by_entity={"Arbitragem": "referee", "Brasil": "team"}
    )
    assert [r["target_entity"] for r in out] == ["Arbitragem", "Brasil"]  # count desc
    arb = out[0]
    assert arb["n_messages"] == 2  # D8 keep-repeats
    assert arb["entity_type"] == "referee"
    assert arb["n_negative"] == 2
    assert arb["mean_sentiment_score"] == pytest.approx(-0.7)
    assert arb["share_pct"] == pytest.approx(100 * 2 / 3)
    assert out[1]["share_pct"] == pytest.approx(100 * 1 / 3)


# ---- end-to-end run_match (monkeypatched heavy stages; needs pandas) -------------------
def _record(message_id: str, ts_video_ms: int, text_clean: str, score: float = 0.0,
            label: str = "neutral", text_raw: str = "x") -> dict:
    return {
        "match_id": "M",
        "message_id": message_id,
        "ts_video_ms": ts_video_ms,
        "author_id": "u",
        "author_type": "normal",
        "text_raw": text_raw,
        "text_clean": text_clean,
        "sentiment_label": label,
        "sentiment_score": score,
    }


def test_run_match_broadcasts_topics_and_entities(tmp_path, monkeypatch):
    pytest.importorskip("pandas")
    pytest.importorskip("pyarrow")
    import pandas as pd

    processed = tmp_path / "processed"
    processed.mkdir()
    records = [
        _record("a", 0, "juiz ladrao roubou", score=-0.8, label="negative"),
        _record("b", 1000, "juiz ladrao roubou", score=-0.8, label="negative"),  # dup text
        _record("c", 2000, "que golaco do vini", score=0.7, label="positive"),
        _record("d", 3000, "", text_raw=""),  # no text -> no topic / entity
    ]
    in_path = processed / "M.messages.sentiment.jsonl"
    with open(in_path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    def fake_assign_topics(texts, tbcfg, emb_path, stopwords):
        t2t = {t: (0 if "juiz" in t else 1) for t in texts}
        info = pd.DataFrame(
            {
                "Topic": [-1, 0, 1],
                "Count": [0, 2, 1],
                "Name": ["-1_outlier", "0_juiz_ladrao", "1_gol_vini"],
                "Representation": [["outlier"], ["juiz", "ladrao"], ["gol", "vini"]],
            }
        )
        return t2t, info

    def fake_extract_entities(texts, alias_index, tbcfg):
        return {
            t: topics_b.select_target_entity(topics_b.match_lexicon_entities(t, alias_index), [])
            for t in texts
        }

    monkeypatch.setattr(topics_b, "assign_topics", fake_assign_topics)
    monkeypatch.setattr(topics_b, "extract_entities", fake_extract_entities)

    tbcfg = {**topics_b._DEFAULT_TOPICS_B_CFG, "persist_embeddings": False}
    out_jsonl, out_topics, out_entities = topics_b.run_match("M", processed, tbcfg)

    rows = [json.loads(line) for line in out_jsonl.read_text(encoding="utf-8").splitlines()]
    by_id = {r["message_id"]: r for r in rows}
    # dedup-broadcast: the duplicate text shares topic + entity
    assert by_id["a"]["topic_id"] == 0 and by_id["b"]["topic_id"] == 0
    assert by_id["a"]["target_entity"] == "Arbitragem"  # from the shipped lexicon
    assert by_id["c"]["target_entity"] == "Vinícius Júnior"
    assert by_id["a"]["on_topic"] is True
    # empty message: no topic, no entity, off-topic
    assert by_id["d"]["topic_id"] is None
    assert by_id["d"]["target_entity"] is None
    assert by_id["d"]["on_topic"] is False
    assert "_model_text" not in by_id["a"]  # transient key dropped on write

    # entity aggregate: keep-repeats (Arbitragem counted twice), canonical schema
    ent = pd.read_parquet(out_entities)
    assert list(ent.columns) == topics_b._ENTITY_COLUMNS
    arb = ent[ent["target_entity"] == "Arbitragem"].iloc[0]
    assert arb["n_messages"] == 2
    assert arb["entity_type"] == "referee"

    # topic table normalized to the module schema
    tp = pd.read_parquet(out_topics)
    assert list(tp.columns) == topics_b._TOPIC_COLUMNS
    assert set(tp["topic_id"]) == {-1, 0, 1}
