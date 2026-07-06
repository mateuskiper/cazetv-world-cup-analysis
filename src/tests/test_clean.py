"""Unit tests for Stage 1 cleaning (src/clean.py).

Run: ``uv run pytest src/tests/test_clean.py``. Covers each normalization step, the low-content /
vertical-spam detection (D23), and the elongation (D24) and dedup (D8) passes.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))

import clean  # noqa: E402


@pytest.fixture(scope="module")
def maps():
    return clean.load_resources()


def _norm(text, maps, emojis=None, emotes=None):
    slang, emoji = maps
    msg = {
        "text_raw": text,
        "emojis": emojis or [],
        "emotes": emotes or [],
        "author_id": "u",
    }
    return clean.normalize_message(msg, slang, emoji)


# --- elongation (D24) -----------------------------------------------------------------
@pytest.mark.parametrize(
    "raw,expected",
    [("gooooool", "gol"), ("gollllll", "gol"), ("naaao", "nao"), ("bommmm", "bom")],
)
def test_elongation_collapses_to_one_char(raw, expected):
    text, changed = clean.collapse_elongations(raw)
    assert text == expected
    assert changed is True


def test_elongation_leaves_legit_doubles_untouched():
    # Portuguese legitimately doubles letters (carro, terra); only 3+ runs collapse.
    text, changed = clean.collapse_elongations("carro")
    assert text == "carro"
    assert changed is False


def test_normalize_sets_is_elongated_flag(maps):
    msg = _norm("GOOOOL", maps)
    assert msg["text_clean"] == "gol"
    assert msg["is_elongated"] is True


# --- laughter -------------------------------------------------------------------------
@pytest.mark.parametrize("raw", ["kkkk", "kkkkkkk", "rsrs", "hahaha", "hehe", "huehue"])
def test_laughter_maps_to_token(raw):
    assert clean.replace_laughter(raw).strip() == "[LAUGH]"


def test_laughter_runs_before_elongation(maps):
    # "kkkk" must become [LAUGH], not collapse to "k".
    assert _norm("kkkk", maps)["text_clean"] == "[LAUGH]"


# --- shouting -------------------------------------------------------------------------
def test_is_shouting_detected_before_lowercasing():
    assert clean.detect_shouting("GOL") is True
    assert clean.detect_shouting("Gol") is False
    assert clean.detect_shouting("gol") is False


def test_is_shouting_ignores_short_messages():
    assert clean.detect_shouting("VAR") is True
    assert clean.detect_shouting("AI") is False  # < 3 letters


# --- slang ----------------------------------------------------------------------------
def test_slang_expansion(maps):
    assert _norm("vc eh mto bom", maps)["text_clean"] == "você é muito bom"


# --- emoji / emote tokenization -------------------------------------------------------
def test_emoji_becomes_stable_token(maps):
    msg = _norm("gol 🔥", maps, emojis=["🔥"])
    assert msg["text_clean"] == "gol [EMOJI_FIRE]"


def test_country_flag_token(maps):
    msg = _norm("brasil 🇦🇷", maps, emojis=["🇦🇷"])
    assert msg["text_clean"] == "brasil [EMOJI_FLAG_AR]"


def test_custom_emote_shortcut_tokenized(maps):
    msg = _norm(":text-yellow-goal: eba", maps, emotes=["chan/text-yellow-goal"])
    assert msg["text_clean"] == "[EMOTE_TEXT_YELLOW_GOAL] eba"


# --- low content (vertical spam member, D23) ------------------------------------------
def test_single_char_is_low_content(maps):
    assert _norm("O", maps)["is_low_content"] is True


def test_lone_emoji_is_not_low_content(maps):
    # A pure-emoji message carries signal and must not be flagged as vertical spam.
    assert _norm("❤", maps, emojis=["❤"])["is_low_content"] is False


def test_normal_word_is_not_low_content(maps):
    assert _norm("gol", maps)["is_low_content"] is False


# --- vertical-spam grouping (D23) -----------------------------------------------------
def test_vspam_groups_same_author_run(maps):
    slang, emoji = maps

    def mk(mid, author, ts, text):
        m = {
            "message_id": mid,
            "author_id": author,
            "ts_video_ms": ts,
            "text_raw": text,
            "emojis": [],
            "emotes": [],
        }
        return clean.normalize_message(m, slang, emoji)

    recs = [
        mk("1", "u1", 1000, "G"),
        mk("2", "u1", 2000, "O"),
        mk("3", "u2", 2500, "x"),  # different author, singleton
        mk("4", "u1", 3000, "O"),
        mk("5", "u1", 4000, "L"),
        mk("6", "u1", 999999, "K"),  # far in time -> not part of the run
    ]
    n_groups = clean.assign_vspam_ids(recs)

    assert n_groups == 1
    run = [r for r in recs if r["author_id"] == "u1" and r["message_id"] in {"1", "2", "4", "5"}]
    assert {r["vspam_group_id"] for r in run} == {0}
    assert all(r["reconstructed"] == "gool" for r in run)
    # The distant "K" and the other author's singleton stay ungrouped.
    assert next(r for r in recs if r["message_id"] == "6").get("vspam_group_id") is None
    assert next(r for r in recs if r["message_id"] == "3").get("vspam_group_id") is None


# --- dedup (D8) -----------------------------------------------------------------------
def test_dedup_ids_shared_by_identical_clean_text(maps):
    slang, emoji = maps

    def mk(text):
        m = {"text_raw": text, "emojis": [], "emotes": [], "author_id": "u"}
        return clean.normalize_message(m, slang, emoji)

    recs = [mk("gooool"), mk("gol"), mk("outra coisa")]  # first two normalize to "gol"
    clean.assign_dedup_ids(recs)
    assert recs[0]["dedup_group_id"] == recs[1]["dedup_group_id"]
    assert recs[0]["dedup_group_id"] != recs[2]["dedup_group_id"]
