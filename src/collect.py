"""Stage 0 — Collection (docs/PROJECT_REFERENCE.md §7).

Retrieve the full YouTube live-chat replay of a match and reshape it into the §6.1 data
contract, plus a loader for the match event ground truth (§6.2).

Design (per the spec's hard constraints):
- ``src/data/raw/`` is IMMUTABLE: the download is cached and skipped if already present;
  never re-download to iterate.
- ``ts_video_ms`` is a video-relative millisecond integer, sourced from the replay's own
  ``videoOffsetTimeMsec`` (falling back to the ``timestampText`` string only if absent).
- Super Chats, membership, and system items are TYPED, not dropped — filtering is Stage 1.
- Emojis/emotes are preserved as signal, not stripped.

Outputs (both under ``raw_dir``, both Stage 0 immutable artifacts):
- ``<match_id>.live_chat.json`` — the raw yt-dlp download (NDJSON).
- ``<match_id>.messages.jsonl`` — parsed §6.1 ChatMessage records, one per line.

CLI:
    uv run python src/collect.py --match <match_id>
    uv run python src/collect.py --all
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Iterator

import yaml

# Allow ``uv run python src/collect.py`` (script run, no package) to import sibling modules.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from schemas import (  # noqa: E402
    EVENT_CSV_COLUMNS,
    AuthorType,
    ChatMessage,
    EventType,
    MatchEvent,
    validate_event_row,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = Path(__file__).resolve().parent / "config" / "config.yaml"


# --------------------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------------------
def load_config(path: Path = DEFAULT_CONFIG) -> dict:
    """Load the YAML pipeline config."""
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _resolve_dir(cfg: dict, key: str) -> Path:
    """Resolve a configured path (relative to the repo root) and ensure it exists."""
    p = REPO_ROOT / cfg["paths"][key]
    p.mkdir(parents=True, exist_ok=True)
    return p


# --------------------------------------------------------------------------------------
# Download (immutable cache)
# --------------------------------------------------------------------------------------
def download_chat(match_id: str, url: str, raw_dir: Path) -> Path:
    """Download the live-chat replay via yt-dlp into ``raw_dir`` and return its path.

    The download is cached: if ``<match_id>.live_chat.json`` already exists it is reused
    (``src/data/raw/`` is immutable — we never re-fetch to iterate).
    """
    out_path = raw_dir / f"{match_id}.live_chat.json"
    if out_path.exists():
        print(f"[cache] chat replay já existe, pulando download: {out_path.name}")
        return out_path

    # yt-dlp appends ".live_chat.json" to the -o template, so pass the stem.
    out_template = str(raw_dir / match_id)
    cmd = [
        "yt-dlp",
        "--skip-download",
        "--write-subs",
        "--sub-langs",
        "live_chat",
        # YouTube now gates extraction behind JS challenges. yt-dlp solves them with an
        # external runtime + solver script ("EJS"): this flag fetches the solver from
        # GitHub and a JavaScript runtime (Deno) must be on PATH. Without both, the
        # live-chat replay download truncates partway (observed: it stopped at ~5.4h of a
        # 9h44 stream). See https://github.com/yt-dlp/yt-dlp/wiki/EJS
        "--remote-components",
        "ejs:github",
        url,
        "-o",
        out_template,
    ]
    print(f"[download] yt-dlp -> {out_path.name}")
    subprocess.run(cmd, check=True)

    if not out_path.exists():
        raise FileNotFoundError(
            f"yt-dlp finished but {out_path} was not produced — the video may have no "
            f"live-chat replay available."
        )
    return out_path


# --------------------------------------------------------------------------------------
# Download backend B — InnerTube seek/resume (for streams yt-dlp truncates)
# --------------------------------------------------------------------------------------
# yt-dlp follows the live-chat replay continuation chain *sequentially*; on very long
# streams that chain dies partway (observed: a 9h44 VOD truncated at 5h24 — at peak chat
# volume, not a natural end). The YouTube player itself can *seek* the replay via
# ``currentPlayerState.playerOffsetMs``; seeking past the dead point returns the rest of
# the chat (verified). This backend reuses yt-dlp's *working* session (it solves YouTube's
# JS/anti-bot challenges — keep a JS runtime such as Deno on PATH) to obtain the InnerTube
# api_key/context + the initial continuation, then walks the replay following continuations
# and seek-jumping past any stall, deduplicating by message id, until progress stops.
#
# Note: this depends on yt-dlp INTERNAL APIs (``extract_ytcfg`` / ``extract_yt_initial_data``),
# which are not a stable public interface and may change across yt-dlp versions; it is
# isolated here so a break is contained to this backend.

_REPLAY_ENDPOINT = "https://www.youtube.com/youtubei/v1/live_chat/get_live_chat_replay"
_CONTINUATION_KEYS = (
    "reloadContinuationData",
    "liveChatReplayContinuationData",
    "timedContinuationData",
    "invalidationContinuationData",
    "playerSeekContinuationData",
)
# Escalating seek-jump deltas (ms) applied on consecutive stalls, to skip a gap (e.g. a
# stretch where chat was disabled) and find where data resumes. Bounded => no runaway.
_STALL_JUMPS_MS = (1_000, 5_000, 30_000, 120_000, 300_000, 900_000, 1_800_000)


def _find_first(obj, key):
    """Depth-first search for the first value under ``key`` in a nested dict/list."""
    stack = [obj]
    while stack:
        cur = stack.pop()
        if isinstance(cur, dict):
            if key in cur:
                return cur[key]
            stack.extend(cur.values())
        elif isinstance(cur, list):
            stack.extend(cur)
    return None


def _continuation_token(node) -> str | None:
    """Extract the next continuation token from a node carrying ``continuations``."""
    for cont in (node or {}).get("continuations", []):
        for k in _CONTINUATION_KEYS:
            data = cont.get(k)
            if data and data.get("continuation"):
                return data["continuation"]
    return None


def _action_message_id(action: dict) -> str | None:
    """Pull the message id out of a replayChatItemAction (for deduplication)."""
    for inner in action.get("replayChatItemAction", {}).get("actions", []):
        item = inner.get("addChatItemAction", {}).get("item", {})
        for renderer in item.values():
            if isinstance(renderer, dict) and "id" in renderer:
                return renderer["id"]
    return None


def _action_fingerprint(action: dict) -> str:
    """Stable content hash for actions lacking an id (so dedup never treats a repeat as new).

    Must NOT depend on mutable state (an earlier bug keyed on the running count, which made
    every id-less repeat look new and caused a runaway loop at the replay's end).
    """
    blob = json.dumps(action, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return "fp:" + hashlib.sha1(blob).hexdigest()


def _action_key(action: dict) -> str:
    """Dedup key for a replay action: its message id, or a stable content fingerprint."""
    return _action_message_id(action) or _action_fingerprint(action)


def _load_partial(tmp_path: Path) -> tuple[set[str], int, int]:
    """Rebuild (seen keys, count, max_offset_ms) from an existing ``.part`` for resume."""
    seen: set[str] = set()
    total = 0
    max_offset = -1
    with open(tmp_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                action = json.loads(line)
            except json.JSONDecodeError:
                continue
            seen.add(_action_key(action))
            total += 1
            rep = action.get("replayChatItemAction", {})
            if "videoOffsetTimeMsec" in rep:
                off = int(rep["videoOffsetTimeMsec"])
                if off > max_offset:
                    max_offset = off
    return seen, total, max_offset


def _post_replay(ie, api_key, context, token, video_id, offset_ms=None, retries=6):
    """POST one get_live_chat_replay request with exponential backoff on errors."""
    import time

    body = {"context": context, "continuation": token}
    if offset_ms is not None:
        body["currentPlayerState"] = {"playerOffsetMs": str(int(offset_ms))}
    payload = json.dumps(body).encode()
    delay = 1.0
    for attempt in range(retries):
        try:
            return ie._download_json(
                f"{_REPLAY_ENDPOINT}?key={api_key}&prettyPrint=false",
                video_id,
                note=False,
                data=payload,
                headers={"content-type": "application/json"},
            )
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(delay)
            delay = min(delay * 2, 20.0)
    return None


def _innertube_replay_session(url: str, video_id: str):
    """Open a yt-dlp YouTube session and return (ie, api_key, context, reload_token)."""
    from yt_dlp import YoutubeDL

    ydl = YoutubeDL({"quiet": True, "skip_download": True})
    ie = ydl.get_info_extractor("Youtube")
    ie.set_downloader(ydl)
    webpage = ie._download_webpage(url, video_id, note="Carregando watch page")
    ytcfg = ie.extract_ytcfg(video_id, webpage)
    initial = ie.extract_yt_initial_data(video_id, webpage)
    api_key = ytcfg.get("INNERTUBE_API_KEY")
    context = ytcfg.get("INNERTUBE_CONTEXT")
    live_chat = _find_first(initial, "liveChatRenderer")
    if not live_chat:
        raise RuntimeError(f"{video_id}: no live-chat replay found on the watch page")
    reload_token = _continuation_token(live_chat)
    if not (api_key and context and reload_token):
        raise RuntimeError(f"{video_id}: could not extract InnerTube api_key/context/token")
    return ie, api_key, context, reload_token


def download_chat_innertube_seek(
    match_id: str,
    url: str,
    raw_dir: Path,
    video_id: str,
    safety_cap_h: float = 13.0,
    request_delay: float = 0.05,
) -> Path:
    """Collect the FULL live-chat replay via seek/resume; write yt-dlp-compatible NDJSON.

    Output is byte-compatible with yt-dlp's ``*.live_chat.json`` (one ``replayChatItemAction``
    per line) so ``parse_chat`` consumes it unchanged. Cached/immutable like the yt-dlp path.
    """
    out_path = raw_dir / f"{match_id}.live_chat.json"
    if out_path.exists():
        print(f"[cache] chat replay já existe, pulando download: {out_path.name}")
        return out_path

    tmp_path = out_path.with_suffix(".json.part")

    # Resume from an interrupted run if a partial file exists: rebuild the dedup set and the
    # frontier, then re-seek to it. Seek windows look backward ([offset-3min, offset]), so the
    # frontier is re-covered (and deduped) on resume — no gap.
    seen: set[str] = set()
    total = 0
    max_offset = -1
    if tmp_path.exists():
        seen, total, max_offset = _load_partial(tmp_path)
        print(
            f"[seek] retomando de {tmp_path.name}: {total} msgs já coletadas, "
            f"frente em {max_offset/60000:.1f} min"
        )

    ie, api_key, context, reload_token = _innertube_replay_session(url, video_id)
    print(f"[seek] sessão InnerTube ok -> {out_path.name}")

    safety_cap_ms = int(safety_cap_h * 3600 * 1000)
    seek_jumps = 0
    stall_idx = 0  # index into _STALL_JUMPS_MS for the current stall streak

    resuming = max_offset >= 0
    offset = max_offset if resuming else 0
    token = reload_token
    use_seek = True  # first call seeks (to the frontier on resume, else to 0)

    with open(tmp_path, "a" if resuming else "w", encoding="utf-8") as f:
        while True:
            resp = _post_replay(
                ie, api_key, context, token, video_id, offset if use_seek else None
            )
            lcc = _find_first(resp, "liveChatContinuation") or {}
            actions = lcc.get("actions", []) or []

            batch_new = 0
            batch_max = max_offset
            for action in actions:
                rep = action.get("replayChatItemAction")
                if not rep or "videoOffsetTimeMsec" not in rep:
                    continue
                off = int(rep["videoOffsetTimeMsec"])
                mid = _action_message_id(action) or _action_fingerprint(action)
                if mid in seen:
                    continue
                seen.add(mid)
                f.write(json.dumps(action, ensure_ascii=False) + "\n")
                total += 1
                batch_new += 1
                if off > batch_max:
                    batch_max = off

            advanced = batch_max > max_offset
            if advanced:
                max_offset = batch_max
            next_token = _continuation_token(lcc)

            if next_token and advanced:
                # contiguous data — keep walking forward
                token = next_token
                use_seek = False
                stall_idx = 0
            else:
                # the forward chain produced nothing new past the frontier. Seek-JUMP ahead
                # by an escalating delta to skip any gap (e.g. a stretch with chat off) and
                # find where data resumes. Bounded by _STALL_JUMPS_MS so it cannot run away.
                if stall_idx >= len(_STALL_JUMPS_MS) or max_offset >= safety_cap_ms:
                    break
                seek_jumps += 1
                offset = max_offset + _STALL_JUMPS_MS[stall_idx]
                stall_idx += 1
                token = reload_token
                use_seek = True

            if total % 5000 < batch_new:  # occasional progress line
                print(
                    f"[seek] {total} msgs | frente: {max_offset/60000:.1f} min "
                    f"| saltos: {seek_jumps}",
                    flush=True,
                )
            if request_delay:
                time.sleep(request_delay)

    tmp_path.replace(out_path)
    print(
        f"[seek] concluído: {total} mensagens | até {max_offset/60000:.1f} min "
        f"| {seek_jumps} saltos de seek"
    )
    return out_path


# --------------------------------------------------------------------------------------
# Parsing (NDJSON -> §6.1 ChatMessage)
# --------------------------------------------------------------------------------------
def _parse_timestamp_to_ms(ts_str: str) -> int:
    """Fallback: convert a 'MM:SS' / 'HH:MM:SS' (optionally negative) string to ms.

    Only used when the replay action lacks ``videoOffsetTimeMsec``. Negative offsets are
    the pre-kickoff portion of the stream.
    """
    try:
        is_negative = ts_str.startswith("-")
        if is_negative:
            ts_str = ts_str[1:]
        parts = list(map(int, ts_str.split(":")))
        if len(parts) == 2:  # MM:SS
            seconds = parts[0] * 60 + parts[1]
        elif len(parts) == 3:  # HH:MM:SS
            seconds = parts[0] * 3600 + parts[1] * 60 + parts[2]
        else:
            return 0
        return (-seconds if is_negative else seconds) * 1000
    except (ValueError, AttributeError):
        return 0


def _author_type_from_badges(renderer: dict) -> AuthorType:
    """Infer author type from a text renderer's author badges.

    Precedence: owner > moderator > member > normal. YouTube encodes owner/moderator as a
    badge ``icon.iconType`` and channel membership as a ``customThumbnail`` badge.
    """
    has_member = False
    for badge in renderer.get("authorBadges", []):
        b = badge.get("liveChatAuthorBadgeRenderer", {})
        icon_type = b.get("icon", {}).get("iconType")
        if icon_type == "OWNER":
            return AuthorType.OWNER
        if icon_type == "MODERATOR":
            return AuthorType.MODERATOR
        if "customThumbnail" in b:
            has_member = True
    return AuthorType.MEMBER if has_member else AuthorType.NORMAL


def _parse_runs(message: dict) -> tuple[str, list[str], list[str]]:
    """Walk ``message.runs[]`` -> (text_raw, emojis, emotes).

    Emoji signal is preserved: Unicode emojis are appended to both ``text_raw`` and the
    ``emojis`` list; channel-custom (member) emotes go to ``emotes`` and are rendered into
    ``text_raw`` as a readable ``:shortcut:`` token so nothing is silently dropped.
    """
    text_parts: list[str] = []
    emojis: list[str] = []
    emotes: list[str] = []

    for run in message.get("runs", []):
        if "text" in run:
            text_parts.append(run["text"])
        elif "emoji" in run:
            emoji = run["emoji"]
            emoji_id = emoji.get("emojiId", "")
            shortcuts = emoji.get("shortcuts") or []
            label = shortcuts[0] if shortcuts else emoji_id
            if emoji.get("isCustomEmoji"):
                emotes.append(emoji_id or label)
                text_parts.append(label)  # e.g. ":membergg:"
            else:
                # Unicode emoji: emojiId is the character itself.
                char = emoji_id or label
                emojis.append(char)
                text_parts.append(char)

    return "".join(text_parts), emojis, emotes


def _build_message(match_id: str, ts_video_ms: int, item: dict) -> ChatMessage | None:
    """Dispatch on the renderer type inside an ``addChatItemAction`` item -> ChatMessage.

    Returns ``None`` for renderers we don't collect (viewer engagement, mode changes, ...).
    """
    if "liveChatTextMessageRenderer" in item:
        r = item["liveChatTextMessageRenderer"]
        text_raw, emojis, emotes = _parse_runs(r.get("message", {}))
        return ChatMessage(
            match_id=match_id,
            message_id=r.get("id", ""),
            ts_video_ms=ts_video_ms,
            author_id=r.get("authorExternalChannelId", ""),
            author_type=_author_type_from_badges(r),
            text_raw=text_raw,
            emojis=emojis,
            emotes=emotes,
            is_superchat=False,
        )

    if "liveChatPaidMessageRenderer" in item:
        r = item["liveChatPaidMessageRenderer"]
        text_raw, emojis, emotes = _parse_runs(r.get("message", {}))
        amount = r.get("purchaseAmountText", {}).get("simpleText")
        return ChatMessage(
            match_id=match_id,
            message_id=r.get("id", ""),
            ts_video_ms=ts_video_ms,
            author_id=r.get("authorExternalChannelId", ""),
            author_type=AuthorType.SUPERCHAT,
            text_raw=text_raw,
            emojis=emojis,
            emotes=emotes,
            is_superchat=True,
            superchat_value=amount,
        )

    if "liveChatPaidStickerRenderer" in item:
        # Super Sticker: paid, but carries no text runs.
        r = item["liveChatPaidStickerRenderer"]
        amount = r.get("purchaseAmountText", {}).get("simpleText")
        return ChatMessage(
            match_id=match_id,
            message_id=r.get("id", ""),
            ts_video_ms=ts_video_ms,
            author_id=r.get("authorExternalChannelId", ""),
            author_type=AuthorType.SUPERCHAT,
            text_raw="",
            is_superchat=True,
            superchat_value=amount,
        )

    if "liveChatMembershipItemRenderer" in item:
        # Automated membership announcement — typed as system; Stage 1 filters it.
        r = item["liveChatMembershipItemRenderer"]
        text_raw, emojis, emotes = _parse_runs(r.get("message", {}))
        return ChatMessage(
            match_id=match_id,
            message_id=r.get("id", ""),
            ts_video_ms=ts_video_ms,
            author_id=r.get("authorExternalChannelId", ""),
            author_type=AuthorType.SYSTEM,
            text_raw=text_raw,
            emojis=emojis,
            emotes=emotes,
        )

    return None  # renderer we don't collect


def parse_chat(raw_json_path: Path, match_id: str) -> Iterator[ChatMessage]:
    """Parse the yt-dlp NDJSON replay file into §6.1 ChatMessage records.

    Each line is a ``replayChatItemAction`` whose ``videoOffsetTimeMsec`` is the
    authoritative video-relative timestamp for every chat item it contains.
    """
    with open(raw_json_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
            except json.JSONDecodeError:
                continue

            replay = data.get("replayChatItemAction", {})
            offset = replay.get("videoOffsetTimeMsec")
            ts_video_ms = int(offset) if offset is not None else None

            for action in replay.get("actions", []):
                item = action.get("addChatItemAction", {}).get("item", {})
                if not item:
                    continue

                # Fallback timestamp from the renderer if the action lacked the offset.
                ts = ts_video_ms
                if ts is None:
                    renderer = next(iter(item.values()), {})
                    ts_text = renderer.get("timestampText", {}).get("simpleText", "0:00")
                    ts = _parse_timestamp_to_ms(ts_text)

                msg = _build_message(match_id, ts, item)
                if msg is not None:
                    yield msg


def write_jsonl(records: Iterator[ChatMessage], out_path: Path) -> Counter:
    """Write ChatMessage records as JSONL; return summary counts."""
    counts: Counter = Counter()
    with open(out_path, "w", encoding="utf-8") as f:
        for msg in records:
            f.write(json.dumps(msg.to_dict(), ensure_ascii=False) + "\n")
            counts["total"] += 1
            counts[f"author_type:{msg.author_type.value}"] += 1
            if msg.is_superchat:
                counts["superchats"] += 1
            if msg.emotes:
                counts["with_emotes"] += 1
            if msg.emojis:
                counts["with_emojis"] += 1
    return counts


# --------------------------------------------------------------------------------------
# Event ground truth (§6.2)
# --------------------------------------------------------------------------------------
def load_events_ground_truth(match_id: str, events_dir: Path) -> list[MatchEvent]:
    """Load + validate the match event ground-truth CSV for ``match_id``.

    Tolerates a header-only placeholder file (returns ``[]``). Comment rows (first cell
    starting with ``#``) and fully blank rows are skipped, so the template's example rows
    don't have to be deleted before a real fill-in. Raises ``ValueError`` listing every
    bad row if validation fails.
    """
    path = events_dir / f"{match_id}.csv"
    if not path.exists():
        raise FileNotFoundError(f"event ground-truth file not found: {path}")

    events: list[MatchEvent] = []
    problems: list[str] = []
    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for lineno, row in enumerate(reader, start=2):  # line 1 is the header
            first = (row.get(EVENT_CSV_COLUMNS[0]) or "").strip()
            if first.startswith("#"):  # commented example row
                continue
            if not any((v or "").strip() for v in row.values()):  # blank row
                continue

            errors = validate_event_row(row)
            if errors:
                problems.append(f"  line {lineno}: {'; '.join(errors)}")
                continue

            ts_est = (row.get("ts_video_ms_est") or "").strip()
            events.append(
                MatchEvent(
                    match_id=row["match_id"].strip(),
                    minute=int(row["minute"].strip()),
                    event_type=EventType(row["event_type"].strip()),
                    team=(row.get("team") or "").strip() or None,
                    player=(row.get("player") or "").strip() or None,
                    description=(row.get("description") or "").strip() or None,
                    ts_video_ms_est=int(ts_est) if ts_est else None,
                )
            )

    if problems:
        raise ValueError(
            f"invalid event ground-truth rows in {path.name}:\n" + "\n".join(problems)
        )
    return events


# --------------------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------------------
def collect_match(match: dict, raw_dir: Path, default_downloader: str = "yt-dlp") -> Path:
    """Run download -> parse -> write JSONL for one match entry; print a summary.

    The downloader backend is ``match["downloader"]`` if set, else ``default_downloader``:
    ``yt-dlp`` (standard; fine for single-match VODs) or ``innertube-seek`` (seek/resume,
    for long streams yt-dlp truncates).
    """
    match_id = match["match_id"]
    downloader = match.get("downloader") or default_downloader
    print(f"\n=== Coletando {match_id} (downloader: {downloader}) ===")
    if downloader == "innertube-seek":
        raw_path = download_chat_innertube_seek(
            match_id, match["url"], raw_dir, match["video_id"]
        )
    elif downloader == "yt-dlp":
        raw_path = download_chat(match_id, match["url"], raw_dir)
    else:
        raise ValueError(f"unknown downloader {downloader!r} (use 'yt-dlp' or 'innertube-seek')")

    out_path = raw_dir / f"{match_id}.messages.jsonl"
    counts = write_jsonl(parse_chat(raw_path, match_id), out_path)

    print(f"[parse] {counts['total']} mensagens -> {out_path.name}")
    by_type = {
        k.split(":", 1)[1]: v for k, v in sorted(counts.items()) if k.startswith("author_type:")
    }
    print(f"        por tipo de autor: {by_type}")
    print(
        f"        super chats: {counts['superchats']} | "
        f"com emotes: {counts['with_emotes']} | com emojis: {counts['with_emojis']}"
    )
    return out_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage 0 — collect YouTube live-chat replays.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--match", help="match_id to collect (from config.yaml)")
    group.add_argument("--all", action="store_true", help="collect every match in config.yaml")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="path to config.yaml")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    raw_dir = _resolve_dir(cfg, "raw_dir")
    default_downloader = cfg.get("collection", {}).get("downloader", "yt-dlp")
    matches = cfg.get("matches", [])

    if args.all:
        selected = matches
    else:
        selected = [m for m in matches if m["match_id"] == args.match]
        if not selected:
            known = ", ".join(m["match_id"] for m in matches) or "(none)"
            parser.error(f"match_id {args.match!r} not in config. Known: {known}")

    for match in selected:
        collect_match(match, raw_dir, default_downloader)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
