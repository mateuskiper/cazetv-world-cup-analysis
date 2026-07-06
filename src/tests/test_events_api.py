"""Unit tests for src/events_api.py (event ground truth from API-Football).

Pure helpers (anchor parsing, half-aware minute→video mapping, API event mapping, row
building, lineup→lexicon merge) run without network; the end-to-end ``run_match`` path
monkeypatches ``_http_get_json`` and round-trips the written CSV through the Stage-0
loader ``load_events_ground_truth``, mirroring test_temporal.py's style.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))
import events_api  # noqa: E402
from collect import load_events_ground_truth  # noqa: E402

KICKOFF_MS = 3_600_000  # match starts 1h into the stream
SECOND_HALF_MS = 7_500_000  # 2h05 into the stream (65 min later: 45+3 played + break)


# ---- anchors ----------------------------------------------------------------------------
def test_parse_video_anchor_accepts_seconds_and_clock():
    assert events_api.parse_video_anchor(90) == 90_000
    assert events_api.parse_video_anchor("90") == 90_000
    assert events_api.parse_video_anchor("1:02:03") == (3600 + 123) * 1000
    assert events_api.parse_video_anchor("02:03") == 123_000


def test_parse_video_anchor_rejects_garbage():
    with pytest.raises(ValueError):
        events_api.parse_video_anchor("1:2:3:4")
    with pytest.raises(ValueError):
        events_api.parse_video_anchor("abc")


# ---- half-aware minute -> video ms ------------------------------------------------------
def test_event_video_ms_uses_the_right_anchor_per_half():
    # 23' first half: kickoff + 23 min.
    assert events_api.event_video_ms(23, None, KICKOFF_MS, SECOND_HALF_MS) == (
        KICKOFF_MS + 23 * 60_000
    )
    # 45+3 stoppage still first half, counted from kickoff.
    assert events_api.event_video_ms(45, 3, KICKOFF_MS, SECOND_HALF_MS) == (
        KICKOFF_MS + 48 * 60_000
    )
    # 67' second half: second-half anchor + 22 min — NOT kickoff + 67 (halftime break!).
    assert events_api.event_video_ms(67, None, KICKOFF_MS, SECOND_HALF_MS) == (
        SECOND_HALF_MS + 22 * 60_000
    )


# ---- API event mapping -------------------------------------------------------------------
@pytest.mark.parametrize(
    "api_type,detail,expected",
    [
        ("Goal", "Normal Goal", "goal"),
        ("Goal", "Own Goal", "goal"),
        ("Goal", "Penalty", "penalty"),
        ("Goal", "Missed Penalty", "penalty"),
        ("Card", "Yellow Card", "yellow_card"),
        ("Card", "Red Card", "red_card"),
        ("Card", "Second Yellow card", "red_card"),
        ("subst", "Substitution 1", "sub"),
        ("Var", "Goal cancelled", "var"),
    ],
)
def test_map_api_event_types(api_type, detail, expected):
    out = events_api.map_api_event({"type": api_type, "detail": detail})
    assert out is not None and out[0] == expected


def test_map_api_event_unknown_type_returns_none():
    assert events_api.map_api_event({"type": "Weather", "detail": "Rain"}) is None


def test_map_api_event_descriptions():
    assert events_api.map_api_event({"type": "Goal", "detail": "Own Goal"})[1] == "gol contra"
    assert "perdido" in events_api.map_api_event({"type": "Goal", "detail": "Missed Penalty"})[1]


# ---- row building ------------------------------------------------------------------------
def _api_event(elapsed, extra=None, type_="Goal", detail="Normal Goal", team="Brazil", player="X"):
    return {
        "time": {"elapsed": elapsed, "extra": extra},
        "team": {"name": team},
        "player": {"name": player},
        "assist": {"name": None},
        "type": type_,
        "detail": detail,
        "comments": None,
    }


def test_build_event_rows_synthesizes_anchors_and_sorts():
    rows = events_api.build_event_rows(
        "M",
        [_api_event(67), _api_event(23), _api_event(45, extra=3, type_="Card", detail="Yellow Card")],
        KICKOFF_MS,
        SECOND_HALF_MS,
    )
    types = [r["event_type"] for r in rows]
    assert types == ["kickoff", "goal", "yellow_card", "halftime", "goal", "fulltime"]
    # Sorted by video time and every row validates against the §6.2 schema.
    ts = [int(r["ts_video_ms_est"]) for r in rows]
    assert ts == sorted(ts)
    from schemas import validate_event_row

    assert all(validate_event_row(r) == [] for r in rows)
    # Halftime uses the max first-half stoppage (45+3); fulltime the last elapsed (90+0).
    halftime = next(r for r in rows if r["event_type"] == "halftime")
    assert int(halftime["ts_video_ms_est"]) == KICKOFF_MS + 48 * 60_000
    fulltime = next(r for r in rows if r["event_type"] == "fulltime")
    assert fulltime["minute"] == "90"
    # Stoppage is recorded in the description ("45+3").
    yellow = next(r for r in rows if r["event_type"] == "yellow_card")
    assert "45+3" in yellow["description"]


# ---- lineup -> lexicon merge --------------------------------------------------------------
def _lexicon():
    return {
        "entities": [
            {"canonical": "Brasil", "type": "team", "team": "BRA",
             "aliases": ["brasil", "brazil", "seleção"]},
            {"canonical": "Escócia", "type": "team", "team": "SCO",
             "aliases": ["escocia", "escócia", "scotland"]},
            {"canonical": "Vinícius Júnior", "type": "player", "team": "BRA",
             "aliases": ["vini", "vinicius", "vinícius"]},
        ]
    }


def _lineups():
    return [
        {
            "team": {"name": "Brazil"},
            "coach": {"name": "Carlo Ancelotti"},
            "startXI": [
                {"player": {"name": "Vinícius Júnior"}},  # already in the lexicon
                {"player": {"name": "Endrick"}},
            ],
            "substitutes": [{"player": {"name": "Gabriel Martinelli"}}],
        },
        {
            "team": {"name": "Scotland"},
            "coach": {"name": "Steve Clarke"},
            "startXI": [{"player": {"name": "Scott McTominay"}}],
            "substitutes": [],
        },
    ]


def test_merge_lineups_adds_missing_players_with_team_codes():
    lex, added = events_api.merge_lineups_into_lexicon(_lineups(), _lexicon())
    by_name = {e["canonical"]: e for e in lex["entities"]}
    assert by_name["Endrick"]["type"] == "player" and by_name["Endrick"]["team"] == "BRA"
    assert by_name["Scott McTominay"]["team"] == "SCO"
    assert by_name["Carlo Ancelotti"]["type"] == "coach"
    # Existing entity untouched (no duplicate, aliases preserved).
    assert by_name["Vinícius Júnior"]["aliases"] == ["vini", "vinicius", "vinícius"]
    assert sum(e["canonical"] == "Vinícius Júnior" for e in lex["entities"]) == 1
    assert "Vinícius Júnior (player/BRA)" not in added


def test_merge_lineups_aliases_are_conservative_and_collision_free():
    lex, _ = events_api.merge_lineups_into_lexicon(_lineups(), _lexicon())
    by_name = {e["canonical"]: e for e in lex["entities"]}
    mctominay = by_name["Scott McTominay"]["aliases"]
    assert "scott mctominay" in mctominay and "mctominay" in mctominay
    all_aliases = [a for e in lex["entities"] for a in e.get("aliases", [])]
    assert len(all_aliases) == len(set(all_aliases))  # no cross-entity collisions


def test_merge_is_idempotent():
    lex, added1 = events_api.merge_lineups_into_lexicon(_lineups(), _lexicon())
    lex2, added2 = events_api.merge_lineups_into_lexicon(_lineups(), lex)
    assert added1 and added2 == []
    assert lex2 == lex


# ---- end-to-end run_match -----------------------------------------------------------------
def _payload(response):
    return {"get": "x", "parameters": {}, "errors": [], "results": len(response), "response": response}


def test_run_match_end_to_end(tmp_path, monkeypatch):
    events_dir = tmp_path / "events"
    events_dir.mkdir()
    entities_path = tmp_path / "entities.json"
    entities_path.write_text(json.dumps(_lexicon(), ensure_ascii=False), encoding="utf-8")

    calls = []

    def fake_get(url, headers):
        calls.append(url)
        assert headers["x-apisports-key"] == "k"
        if "fixtures/events" in url:
            return _payload([_api_event(23), _api_event(67, type_="Card", detail="Red Card")])
        return _payload(_lineups())

    monkeypatch.setattr(events_api, "_http_get_json", fake_get)
    monkeypatch.setenv("API_FOOTBALL_KEY", "k")

    match = {
        "match_id": "M",
        "fixture_id": 1234,
        "kickoff_video_s": "1:00:00",
        "second_half_video_s": "2:05:00",
    }
    out_csv = events_api.run_match(
        match, events_dir, dict(events_api._DEFAULT_EVENTS_API_CFG),
        lineups=True, entities_path=entities_path,
    )

    # The written CSV round-trips through the Stage-0 loader (provenance comment skipped).
    events = load_events_ground_truth("M", events_dir)
    by_type = {e.event_type.value: e for e in events}
    assert set(by_type) == {"kickoff", "goal", "red_card", "halftime", "fulltime"}
    assert by_type["goal"].ts_video_ms_est == KICKOFF_MS + 23 * 60_000
    assert by_type["red_card"].ts_video_ms_est == SECOND_HALF_MS + 22 * 60_000
    assert "# source" in out_csv.read_text(encoding="utf-8")

    # Raw API payloads cached; lexicon merged on disk.
    assert (events_dir / "M.api_events.json").exists()
    assert (events_dir / "M.api_lineups.json").exists()
    merged = json.loads(entities_path.read_text(encoding="utf-8"))
    assert any(e["canonical"] == "Endrick" for e in merged["entities"])

    # Re-run without --force refuses to clobber the (now data-bearing) CSV.
    with pytest.raises(SystemExit):
        events_api.run_match(match, events_dir, dict(events_api._DEFAULT_EVENTS_API_CFG))

    # With --force it reuses the cache instead of re-fetching.
    n_calls = len(calls)
    events_api.run_match(match, events_dir, dict(events_api._DEFAULT_EVENTS_API_CFG), force=True)
    assert len(calls) == n_calls


def test_run_match_reports_api_subscription_errors(tmp_path, monkeypatch):
    events_dir = tmp_path / "events"
    events_dir.mkdir()

    def fake_get(url, headers):
        return {"errors": {"plan": "Fixture events are not available in your plan"},
                "response": []}

    monkeypatch.setattr(events_api, "_http_get_json", fake_get)
    monkeypatch.setenv("API_FOOTBALL_KEY", "k")
    match = {"match_id": "M", "fixture_id": 1, "kickoff_video_s": 0, "second_half_video_s": 60}
    with pytest.raises(RuntimeError, match="manualmente"):
        events_api.run_match(match, events_dir, dict(events_api._DEFAULT_EVENTS_API_CFG))


def test_run_match_requires_anchors(tmp_path):
    events_dir = tmp_path / "events"
    events_dir.mkdir()
    with pytest.raises(SystemExit, match="kickoff_video_s"):
        events_api.run_match(
            {"match_id": "M", "fixture_id": 1}, events_dir,
            dict(events_api._DEFAULT_EVENTS_API_CFG),
        )
