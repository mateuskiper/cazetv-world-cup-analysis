"""Match event ground truth from API-Football (docs/PROJECT_REFERENCE.md §6.2, D6).

Builds ``src/data/events/<match_id>.csv`` from the API-Football v3 ``GET /fixtures/events``
endpoint instead of a manual fill-in. The user supplies, per match, the API ``fixture_id``
and TWO video anchors — the stream timestamp where the match kicks off and where the
second half starts. Every event then gets an exact ``ts_video_ms_est`` computed from its
half's anchor, which a single scalar broadcast delay cannot do across the halftime break
(the Stage-4 linear map is ``minute*60000 + delay``; see temporal.py). Stage 4 prefers
these pre-anchored values (``delay_source: "anchored"``).

With ``--lineups`` the same fixture's ``GET /fixtures/lineups`` squads (startXI +
substitutes + coaches) are merged non-destructively into the entity nickname lexicon
(``src/resources/entities/entities.json``) so Track B can resolve player mentions.

Raw API responses are cached under ``events_dir`` (``<match_id>.api_events.json`` /
``.api_lineups.json``) and reused on re-runs — mirror of the "raw is immutable" rule;
``--refresh`` forces a new fetch. The API key is read from the ``API_FOOTBALL_KEY``
environment variable (only needed on a cache miss).

CLI:
    uv run python src/events_api.py --match <match_id> [--lineups] [--refresh] [--force]
    uv run python src/events_api.py --all
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from datetime import date
from pathlib import Path

# Allow ``uv run python src/events_api.py`` (script run, no package) to import siblings.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from collect import DEFAULT_CONFIG, REPO_ROOT, load_config  # noqa: E402
from schemas import EVENT_CSV_COLUMNS, validate_event_row  # noqa: E402

_DEFAULT_EVENTS_API_CFG = {
    "base_url": "https://v3.football.api-sports.io",
    "api_key_env": "API_FOOTBALL_KEY",
}

# Generic surname suffixes that make terrible standalone aliases ("júnior" would match
# every "Fulano Júnior" and half the chat).
_GENERIC_NAME_TOKENS = {"junior", "júnior", "jr", "filho", "neto", "santos", "silva"}

_ENTITIES_PATH = Path(__file__).resolve().parent / "resources" / "entities" / "entities.json"


# --------------------------------------------------------------------------------------
# Pure helpers (no I/O — unit-testable without network)
# --------------------------------------------------------------------------------------
def parse_video_anchor(value) -> int:
    """Parse a stream-video anchor into milliseconds.

    Accepts plain seconds (int/float) or a clock string ``"H:MM:SS"`` / ``"MM:SS"``.
    """
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return int(round(float(value) * 1000))
    text = str(value).strip()
    if ":" in text:
        parts = [p.strip() for p in text.split(":")]
        if not 2 <= len(parts) <= 3 or not all(p.isdigit() for p in parts):
            raise ValueError(f"invalid video anchor {value!r} (expected seconds or H:MM:SS)")
        parts = [int(p) for p in parts]
        if len(parts) == 2:
            parts = [0, *parts]
        h, m, s = parts
        return (h * 3600 + m * 60 + s) * 1000
    return int(round(float(text) * 1000))


def event_video_ms(elapsed: int, extra: int | None, kickoff_ms: int, second_half_ms: int) -> int:
    """Map an official match minute (+ stoppage) onto a video offset via the half anchors.

    First half (``elapsed <= 45``) counts from the kickoff anchor; second half counts from
    the second-half anchor (where ``elapsed`` restarts the count at 46 → 1 minute in).
    """
    extra = extra or 0
    if elapsed <= 45:
        return kickoff_ms + (elapsed + extra) * 60_000
    return second_half_ms + (elapsed - 45 + extra) * 60_000


def map_api_event(api_ev: dict) -> tuple[str, str] | None:
    """Map one API-Football event onto ``(event_type, description)``.

    Returns ``None`` for event types outside the §6.2 vocabulary (logged by the caller).
    ``detail`` disambiguates within a type (own goal, missed penalty, second yellow).
    """
    ev_type = (api_ev.get("type") or "").strip().lower()
    detail = (api_ev.get("detail") or "").strip()
    detail_l = detail.lower()
    comments = (api_ev.get("comments") or "").strip()

    def _desc(*parts: str) -> str:
        return "; ".join(p for p in parts if p)

    if ev_type == "goal":
        if "own" in detail_l:
            return "goal", _desc("gol contra", comments)
        if "missed" in detail_l:
            return "penalty", _desc("pênalti perdido", comments)
        if "penalty" in detail_l:
            return "penalty", _desc("gol de pênalti", comments)
        return "goal", _desc(detail if detail_l != "normal goal" else "", comments)
    if ev_type == "card":
        if "red" in detail_l or "second yellow" in detail_l:
            return "red_card", _desc(detail, comments)
        return "yellow_card", _desc(comments)
    if ev_type == "subst":
        return "sub", _desc(comments)
    if ev_type == "var":
        return "var", _desc(detail, comments)
    return None


def build_event_rows(
    match_id: str,
    api_events: list[dict],
    kickoff_ms: int,
    second_half_ms: int,
) -> list[dict]:
    """Turn the API event list + anchors into §6.2 CSV rows (EVENT_CSV_COLUMNS keys).

    Adds synthetic ``kickoff`` / ``halftime`` / ``fulltime`` rows derived from the anchors
    (halftime/fulltime whistles use the max stoppage seen in each half). Rows are sorted
    by ``ts_video_ms_est``. Unknown API event types are skipped and reported.
    """
    rows: list[dict] = []
    skipped: list[str] = []
    max_extra = {1: 0, 2: 0}
    last_elapsed = 90

    for ev in api_events:
        t = ev.get("time") or {}
        elapsed = t.get("elapsed")
        if elapsed is None:
            skipped.append(f"event without time.elapsed: {ev.get('type')}/{ev.get('detail')}")
            continue
        elapsed = int(elapsed)
        extra = int(t.get("extra") or 0)
        half = 1 if elapsed <= 45 else 2
        max_extra[half] = max(max_extra[half], extra)
        last_elapsed = max(last_elapsed, elapsed)

        mapped = map_api_event(ev)
        if mapped is None:
            skipped.append(f"unmapped event type: {ev.get('type')}/{ev.get('detail')}")
            continue
        event_type, description = mapped
        if extra:
            description = "; ".join(p for p in (f"{elapsed}+{extra}", description) if p)

        rows.append(
            {
                "match_id": match_id,
                "minute": str(elapsed),
                "ts_video_ms_est": str(event_video_ms(elapsed, extra, kickoff_ms, second_half_ms)),
                "event_type": event_type,
                "team": ((ev.get("team") or {}).get("name") or "").strip(),
                "player": ((ev.get("player") or {}).get("name") or "").strip(),
                "description": description,
            }
        )

    def _synthetic(minute: int, event_type: str, ts_ms: int, description: str) -> dict:
        return {
            "match_id": match_id,
            "minute": str(minute),
            "ts_video_ms_est": str(ts_ms),
            "event_type": event_type,
            "team": "",
            "player": "",
            "description": description,
        }

    rows.append(_synthetic(0, "kickoff", kickoff_ms, "início da partida (âncora do vídeo)"))
    rows.append(
        _synthetic(
            45,
            "halftime",
            event_video_ms(45, max_extra[1], kickoff_ms, second_half_ms),
            f"intervalo (45+{max_extra[1]})",
        )
    )
    rows.append(
        _synthetic(
            last_elapsed,
            "fulltime",
            event_video_ms(last_elapsed, max_extra[2], kickoff_ms, second_half_ms),
            f"fim de jogo ({last_elapsed}+{max_extra[2]})",
        )
    )

    rows.sort(key=lambda r: int(r["ts_video_ms_est"]))
    for msg in skipped:
        print(f"  [skip] {msg}")
    return rows


def _strip_accents(text: str) -> str:
    return "".join(
        c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c)
    )


def _candidate_aliases(name: str, existing: set[str]) -> list[str]:
    """Conservative aliases for a roster name: full lowercase, de-accented variant, and the
    last token when it is distinctive. Anything colliding with an existing alias is dropped
    (first entity keeps it) — nicknames stay a manual curation step (D12).
    """
    out: list[str] = []

    def _add(alias: str):
        alias = alias.strip().lower()
        if alias and len(alias.split()) <= 3 and alias not in existing and alias not in out:
            out.append(alias)

    _add(name)
    _add(_strip_accents(name))
    tokens = _strip_accents(name.lower()).replace(".", " ").split()
    if tokens:
        last = tokens[-1]
        if len(last) >= 4 and last not in _GENERIC_NAME_TOKENS:
            _add(last)
    return out


def merge_lineups_into_lexicon(lineups: list[dict], lexicon: dict) -> tuple[dict, list[str]]:
    """Merge the fixture squads into the entity lexicon, non-destructively.

    Adds missing players (``type: player``) and coaches (``type: coach``) with conservative
    aliases; existing entities and aliases are never modified. The player's ``team`` code is
    resolved by matching the API team name against the lexicon's existing team entities.
    Returns ``(lexicon, added_canonical_names)``.
    """
    entities = lexicon.setdefault("entities", [])
    existing_canonicals = {e["canonical"].strip().lower() for e in entities}
    existing_aliases = {
        a.strip().lower() for e in entities for a in e.get("aliases", [])
    } | existing_canonicals

    def _team_code(api_team_name: str) -> str | None:
        needle = _strip_accents(api_team_name.strip().lower())
        for e in entities:
            if e.get("type") != "team":
                continue
            names = [e["canonical"], *e.get("aliases", [])]
            if any(_strip_accents(n.strip().lower()) == needle for n in names):
                return e.get("team")
        return None

    added: list[str] = []

    def _add_entity(name: str, ent_type: str, team: str | None):
        name = (name or "").strip()
        if not name or name.strip().lower() in existing_canonicals:
            return
        aliases = _candidate_aliases(name, existing_aliases)
        entities.append({"canonical": name, "type": ent_type, "team": team, "aliases": aliases})
        existing_canonicals.add(name.strip().lower())
        existing_aliases.update(aliases)
        added.append(f"{name} ({ent_type}/{team or '-'})")

    for side in lineups:
        team = _team_code(((side.get("team") or {}).get("name") or ""))
        coach_name = ((side.get("coach") or {}).get("name") or "").strip()
        if coach_name:
            _add_entity(coach_name, "coach", team)
        for group in ("startXI", "substitutes"):
            for slot in side.get(group) or []:
                _add_entity(((slot.get("player") or {}).get("name") or ""), "player", team)

    return lexicon, added


# --------------------------------------------------------------------------------------
# HTTP + cache
# --------------------------------------------------------------------------------------
def _http_get_json(url: str, headers: dict) -> dict:
    """Single GET returning parsed JSON. Isolated so tests can monkeypatch it."""
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _api_errors(payload: dict) -> list[str]:
    """Normalize the API's ``errors`` field (dict or list) into a list of strings."""
    errors = payload.get("errors")
    if not errors:
        return []
    if isinstance(errors, dict):
        return [f"{k}: {v}" for k, v in errors.items()]
    return [str(e) for e in errors]


def fetch_api(
    endpoint: str,
    fixture_id: int,
    cache_path: Path,
    api_cfg: dict,
    refresh: bool = False,
) -> list[dict]:
    """Fetch ``/<endpoint>?fixture=<id>`` (or reuse the on-disk cache) and return ``response``.

    The raw payload is cached beside the events CSV; the API key (env var, see config
    ``api_key_env``) is only required on a cache miss. Subscription/season errors from the
    API ``errors`` field abort with a pointer to the manual-fill fallback.
    """
    if cache_path.exists() and not refresh:
        print(f"  [cache] usando resposta salva: {cache_path.name}")
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
    else:
        key_env = api_cfg.get("api_key_env", "API_FOOTBALL_KEY")
        api_key = os.environ.get(key_env, "").strip()
        if not api_key:
            raise RuntimeError(
                f"variável de ambiente {key_env} não definida — necessária para consultar a "
                f"API-Football (cache {cache_path.name} inexistente)."
            )
        url = f"{api_cfg['base_url'].rstrip('/')}/{endpoint}?" + urllib.parse.urlencode(
            {"fixture": fixture_id}
        )
        print(f"  [fetch] GET {url}")
        try:
            payload = _http_get_json(url, {"x-apisports-key": api_key})
        except urllib.error.HTTPError as exc:  # pragma: no cover - network failure path
            raise RuntimeError(f"API-Football HTTP {exc.code} em {endpoint}: {exc.reason}") from exc
        errors = _api_errors(payload)
        if errors:
            raise RuntimeError(
                "API-Football retornou erro (plano free pode não cobrir a temporada 2026 — "
                "use uma chave paga ou preencha o CSV manualmente, ver "
                "src/data/events/README.md): " + "; ".join(errors)
            )
        cache_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"  [cache] resposta salva em {cache_path.name}")

    response = payload.get("response") or []
    if not response:
        raise RuntimeError(
            f"API-Football devolveu 0 registros para fixture {fixture_id} em /{endpoint} — "
            f"confira o fixture_id (e a cobertura do seu plano)."
        )
    return response


# --------------------------------------------------------------------------------------
# CSV writing
# --------------------------------------------------------------------------------------
def _csv_has_data_rows(path: Path) -> bool:
    """True when the events CSV already holds real (non-comment, non-blank) rows."""
    if not path.exists():
        return False
    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            first = (row.get(EVENT_CSV_COLUMNS[0]) or "").strip()
            if first.startswith("#"):
                continue
            if any((v or "").strip() for v in row.values()):
                return True
    return False


def write_events_csv(rows: list[dict], out_path: Path, fixture_id: int) -> None:
    """Validate + write the §6.2 CSV with a provenance comment row (loader-skipped)."""
    problems: list[str] = []
    for i, row in enumerate(rows, start=1):
        errors = validate_event_row(row)
        if errors:
            problems.append(f"  row {i}: {'; '.join(errors)} -> {row}")
    if problems:
        raise ValueError("linhas inválidas geradas a partir da API:\n" + "\n".join(problems))

    with open(out_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=EVENT_CSV_COLUMNS)
        writer.writeheader()
        writer.writerow(
            {
                EVENT_CSV_COLUMNS[0]: f"# source: API-Football fixture {fixture_id}"
                f" + video anchors; generated by events_api.py on {date.today().isoformat()}"
            }
        )
        writer.writerows(rows)
    print(f"  [ok] {len(rows)} eventos -> {out_path.name}")


# --------------------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------------------
def run_match(
    match: dict,
    events_dir: Path,
    api_cfg: dict,
    *,
    lineups: bool = False,
    refresh: bool = False,
    force: bool = False,
    entities_path: Path = _ENTITIES_PATH,
) -> Path:
    """Build the events CSV for one match registry entry; optionally merge the lineups."""
    match_id = match["match_id"]
    print(f"[events] {match_id}")

    missing = [k for k in ("fixture_id", "kickoff_video_s", "second_half_video_s") if match.get(k) is None]
    if missing:
        raise SystemExit(
            f"faltam chaves no registro do match {match_id!r} em config.yaml (ou flags CLI): "
            + ", ".join(missing)
        )
    fixture_id = int(match["fixture_id"])
    kickoff_ms = parse_video_anchor(match["kickoff_video_s"])
    second_half_ms = parse_video_anchor(match["second_half_video_s"])
    if second_half_ms <= kickoff_ms:
        raise SystemExit("second_half_video_s deve ser maior que kickoff_video_s")

    out_csv = events_dir / f"{match_id}.csv"
    if _csv_has_data_rows(out_csv) and not force:
        raise SystemExit(
            f"{out_csv.name} já tem linhas de dados (pode haver curadoria manual) — "
            f"use --force para sobrescrever."
        )

    api_events = fetch_api(
        "fixtures/events", fixture_id, events_dir / f"{match_id}.api_events.json", api_cfg, refresh
    )
    rows = build_event_rows(match_id, api_events, kickoff_ms, second_half_ms)
    write_events_csv(rows, out_csv, fixture_id)

    if lineups:
        api_lineups = fetch_api(
            "fixtures/lineups",
            fixture_id,
            events_dir / f"{match_id}.api_lineups.json",
            api_cfg,
            refresh,
        )
        lexicon = json.loads(entities_path.read_text(encoding="utf-8"))
        lexicon, added = merge_lineups_into_lexicon(api_lineups, lexicon)
        if added:
            entities_path.write_text(
                json.dumps(lexicon, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            print(f"  [lexicon] {len(added)} entidades adicionadas a {entities_path.name}:")
            for name in added:
                print(f"    + {name}")
            print("  [lexicon] apelidos (ex. 'vini', 'ney') seguem curadoria manual (D12).")
        else:
            print("  [lexicon] nenhum nome novo — léxico já cobre as escalações.")

    return out_csv


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build the match event ground-truth CSV from the API-Football v3 API."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--match", help="match_id to process (from config.yaml)")
    group.add_argument("--all", action="store_true", help="process every match in config.yaml")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="path to config.yaml")
    parser.add_argument("--fixture", type=int, help="override the registry fixture_id")
    parser.add_argument(
        "--kickoff-video", help="override kickoff anchor (seconds or H:MM:SS of the stream video)"
    )
    parser.add_argument(
        "--second-half-video", help="override second-half anchor (seconds or H:MM:SS)"
    )
    parser.add_argument(
        "--lineups", action="store_true",
        help="also fetch /fixtures/lineups and merge the squads into entities.json",
    )
    parser.add_argument(
        "--refresh", action="store_true", help="ignore the cached API responses and re-fetch"
    )
    parser.add_argument(
        "--force", action="store_true", help="overwrite an events CSV that already has data rows"
    )
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    events_dir = REPO_ROOT / cfg["paths"]["events_dir"]
    events_dir.mkdir(parents=True, exist_ok=True)
    api_cfg = {**_DEFAULT_EVENTS_API_CFG, **(cfg.get("events_api") or {})}

    matches = cfg.get("matches", [])
    if args.all:
        selected = matches
    else:
        by_id = {m["match_id"]: m for m in matches}
        if args.match not in by_id:
            parser.error(
                f"match_id {args.match!r} not in config. Known: {', '.join(by_id)}"
            )
        selected = [by_id[args.match]]

    for match in selected:
        match = dict(match)  # CLI overrides shouldn't mutate the loaded config
        if args.fixture is not None:
            match["fixture_id"] = args.fixture
        if args.kickoff_video is not None:
            match["kickoff_video_s"] = args.kickoff_video
        if args.second_half_video is not None:
            match["second_half_video_s"] = args.second_half_video
        run_match(
            match,
            events_dir,
            api_cfg,
            lineups=args.lineups,
            refresh=args.refresh,
            force=args.force,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
