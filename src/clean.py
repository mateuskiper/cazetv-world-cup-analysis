"""Stage 1 — cleaning & preprocessing (docs/PROJECT_REFERENCE.md §7 Stage 1).

Reads the immutable Stage-0 records (``src/data/raw/<match_id>.messages.jsonl``) and writes a
normalized, noise-filtered interim dataset (``src/data/interim/<match_id>.messages.clean.jsonl``)
that **preserves sentiment-bearing signal** (D7) so Stages 2-3 see a consistent vocabulary.

What this stage does per message (``text_raw`` -> ``text_clean``):
1. Drop system / moderator / owner noise (§7.1); keep normal / member / super-chat authors.
2. Flag ALL-CAPS shouting **before** lowercasing (``is_shouting``).
3. Map laughter variants (``kkkk``/``rsrs``/``hahaha``) to a single ``[LAUGH]`` token — kept, not
   deleted; laughter carries mood (joy or mockery).
4. Collapse horizontal spam / elongation: runs of 3+ identical letters -> 1 char, matching the
   dictionary form (``gooooool`` -> ``gol``), flagged with ``is_elongated`` (D24). This is ~24% of
   a real match's messages.
5. Expand common pt-BR slang via ``resources/lexicons/slang_map.json``.
6. Tokenize emojis and channel emotes to stable ``[EMOJI_*]`` / ``[EMOTE_*]`` tokens (preserved,
   never dropped).

Cross-message passes over the whole match:
- ``dedup_group_id`` — repeats share an id so downstream metrics choose their view (D8): keep
  copies for intensity/virality, dedup for average sentiment.
- Vertical spam (one letter per message, ``g``->``o``->``o``->``l`` on separate lines): each such
  message is flagged ``is_low_content``; a same-author run within a short time window gets a shared
  ``vspam_group_id`` and a ``reconstructed`` word. Kept, not deleted (D23).
- ``is_spam`` — a conservative link / self-promo heuristic; flagged, not deleted.

CLI (run from the repo root): ``uv run python src/clean.py --match <match_id>`` or ``--all``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

# Allow ``uv run python src/clean.py`` (script run, no package) to import sibling modules.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from collect import DEFAULT_CONFIG, REPO_ROOT, load_config  # noqa: E402
from schemas import AuthorType, ChatMessage  # noqa: E402

RESOURCES_DIR = Path(__file__).resolve().parent / "resources" / "lexicons"

# Author types that are pure noise for crowd-sentiment analysis and are dropped (§7.1). Normal,
# member and super-chat authors are kept.
_DROP_AUTHOR_TYPES = {AuthorType.SYSTEM.value, AuthorType.MODERATOR.value, AuthorType.OWNER.value}

# Shouting: a message with at least this many letters, of which this fraction are uppercase.
_SHOUT_MIN_LETTERS = 3
_SHOUT_RATIO = 0.6

# Vertical-spam grouping: same-author single-char messages this close together (video ms) are one
# run (someone spelling a word one line at a time).
_VSPAM_WINDOW_MS = 15_000

# Laughter variants -> [LAUGH]. Applied after lowercasing, before elongation collapse (so "kkkk"
# becomes a token instead of collapsing to "k").
_LAUGH_RE = re.compile(r"(?:k{2,}|(?:rs){2,}|(?:ha){2,}|(?:he){2,}|(?:hue){2,})")

# Elongation: 3+ of the SAME letter (Unicode-aware, digits/underscore/emoji excluded) -> 1 char.
_ELONG_RE = re.compile(r"([^\W\d_])\1{2,}", re.UNICODE)

# Custom channel emotes render inline as a ``:shortcut:`` label (e.g. ``:face-blue-smiling:``).
_EMOTE_RE = re.compile(r":([^:\s]{2,}):")

# Conservative link / self-promo spam signal.
_SPAM_RE = re.compile(r"https?://|www\.|t\.me/|wa\.me/|bit\.ly/|\binscrev", re.IGNORECASE)

# Bracket tokens injected by this stage (used to strip them out for the low-content check).
_TOKEN_RE = re.compile(r"\[[^\]]*\]")


# --------------------------------------------------------------------------------------
# Resources
# --------------------------------------------------------------------------------------
def _load_json_map(path: Path) -> dict[str, str]:
    """Load a lexicon JSON map, dropping the ``_comment`` documentation key."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    data.pop("_comment", None)
    return data


def load_resources() -> tuple[dict[str, str], dict[str, str]]:
    """Load the slang and emoji lexicon maps from ``resources/lexicons/``."""
    slang = _load_json_map(RESOURCES_DIR / "slang_map.json")
    emoji = _load_json_map(RESOURCES_DIR / "emoji_map.json")
    return slang, emoji


# --------------------------------------------------------------------------------------
# Text normalization helpers (each independently unit-tested)
# --------------------------------------------------------------------------------------
def slugify(text: str) -> str:
    """Turn arbitrary text into a stable UPPER_SNAKE token slug (accent- and case-insensitive)."""
    stripped = "".join(
        c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c)
    )
    return re.sub(r"[^0-9A-Za-z]+", "_", stripped).strip("_").upper()


def detect_shouting(text_raw: str) -> bool:
    """True when the message is ALL-CAPS emphasis. Must run BEFORE lowercasing."""
    letters = [c for c in text_raw if c.isalpha()]
    if len(letters) < _SHOUT_MIN_LETTERS:
        return False
    uppercase = sum(1 for c in letters if c.isupper())
    return uppercase / len(letters) >= _SHOUT_RATIO


def replace_laughter(text: str) -> str:
    """Map laughter runs to a single ``[LAUGH]`` token (input already lowercased)."""
    return _LAUGH_RE.sub(" [LAUGH] ", text)


def collapse_elongations(text: str) -> tuple[str, bool]:
    """Collapse runs of 3+ identical letters to one char (D24). Returns (text, changed)."""
    collapsed = _ELONG_RE.sub(r"\1", text)
    return collapsed, collapsed != text


def expand_slang(text: str, slang_map: dict[str, str]) -> str:
    """Expand whitespace-delimited slang tokens, preserving edge punctuation.

    ``[LAUGH]`` / bracket tokens contain no spaces around the word, so they pass through untouched.
    """
    out: list[str] = []
    for tok in text.split(" "):
        if not tok:
            out.append(tok)
            continue
        m = re.match(r"^(\W*)(.*?)(\W*)$", tok, re.UNICODE)
        lead, core, trail = m.group(1), m.group(2), m.group(3)
        replacement = slang_map.get(core)
        out.append(f"{lead}{replacement}{trail}" if replacement is not None else tok)
    return " ".join(out)


def emoji_token(ch: str, emoji_map: dict[str, str]) -> str:
    """Map one emoji grapheme to a stable ``[EMOJI_<slug>]`` token.

    Order: curated map -> regional-indicator country flag -> tag-sequence subdivision flag ->
    map after stripping skin-tone/variation selectors -> ``unicodedata.name`` fallback.
    """
    if ch in emoji_map:
        return f"[EMOJI_{emoji_map[ch]}]"

    cps = [ord(c) for c in ch]
    # Country flag: a pair of regional-indicator symbols (U+1F1E6..U+1F1FF -> A..Z).
    ri = [c for c in cps if 0x1F1E6 <= c <= 0x1F1FF]
    if ri and len(ri) == len(cps):
        code = "".join(chr(c - 0x1F1E6 + ord("A")) for c in ri)
        return f"[EMOJI_FLAG_{code}]"
    # Subdivision flag: waving black flag + tag characters (e.g. Scotland = gbsct).
    if cps and cps[0] == 0x1F3F4:
        tags = "".join(chr(c - 0xE0000) for c in cps if 0xE0000 <= c <= 0xE007E)
        tags = "".join(t for t in tags if t.isalnum())
        if tags:
            return f"[EMOJI_FLAG_{tags.upper()}]"
    # Retry the map after dropping skin-tone modifiers / variation selector / ZWJ.
    base = "".join(
        c for c in ch if not (0x1F3FB <= ord(c) <= 0x1F3FF) and ord(c) not in (0xFE0F, 0x200D)
    )
    if base and base != ch and base in emoji_map:
        return f"[EMOJI_{emoji_map[base]}]"

    try:
        return f"[EMOJI_{slugify(unicodedata.name(ch[0]))}]"
    except (ValueError, IndexError):
        return "[EMOJI_UNKNOWN]"


def tokenize_emojis(text: str, emojis: list[str], emoji_map: dict[str, str]) -> str:
    """Replace custom-emote ``:shortcut:`` labels and Unicode emoji chars with stable tokens."""
    text = _EMOTE_RE.sub(lambda m: f" [EMOTE_{slugify(m.group(1))}] ", text)
    # Replace longer graphemes first so multi-codepoint emoji aren't broken by a substring match.
    for e in sorted(set(emojis), key=len, reverse=True):
        if e:
            text = text.replace(e, f" {emoji_token(e, emoji_map)} ")
    return text


def _alnum_core(text_clean: str) -> str:
    """Letters/digits left after removing bracket tokens and whitespace (for low-content check)."""
    core = _TOKEN_RE.sub("", text_clean)
    return "".join(c for c in core if c.isalnum())


# --------------------------------------------------------------------------------------
# Per-message normalization
# --------------------------------------------------------------------------------------
def normalize_message(msg: dict, slang_map: dict[str, str], emoji_map: dict[str, str]) -> dict:
    """Fill the Stage-1 text fields on one record dict in place and return it.

    Sets ``text_clean``, ``is_shouting``, ``is_elongated`` and ``is_low_content``. The cross-message
    ids (``dedup_group_id`` / ``vspam_group_id`` / ``reconstructed``) and ``is_spam`` are set later.
    """
    raw = msg.get("text_raw") or ""
    msg["is_shouting"] = detect_shouting(raw)

    text = raw.lower()
    text = replace_laughter(text)
    text, elongated = collapse_elongations(text)
    msg["is_elongated"] = elongated
    text = expand_slang(text, slang_map)
    text = tokenize_emojis(text, msg.get("emojis") or [], emoji_map)
    text = re.sub(r"\s+", " ", text).strip()
    msg["text_clean"] = text

    # Vertical-spam member: <=1 alphanumeric char and not carrying emoji/emote signal.
    has_symbol_signal = bool(msg.get("emojis")) or bool(msg.get("emotes"))
    msg["is_low_content"] = len(_alnum_core(text)) <= 1 and not has_symbol_signal
    msg["is_spam"] = bool(_SPAM_RE.search(raw))
    return msg


# --------------------------------------------------------------------------------------
# Cross-message passes
# --------------------------------------------------------------------------------------
def assign_dedup_ids(records: list[dict]) -> None:
    """Assign ``dedup_group_id`` (short hash of ``text_clean``); identical text shares an id (D8)."""
    for r in records:
        text = r.get("text_clean") or ""
        r["dedup_group_id"] = hashlib.blake2b(text.encode("utf-8"), digest_size=8).hexdigest()


def assign_vspam_ids(records: list[dict]) -> int:
    """Group same-author runs of consecutive low-content messages (vertical spam, D23).

    A run is 2+ ``is_low_content`` messages from one author whose successive ``ts_video_ms`` gaps
    are within ``_VSPAM_WINDOW_MS``. Each run gets a shared ``vspam_group_id`` and a ``reconstructed``
    word (the single chars joined in time order). Singletons keep ``is_low_content`` but no group.
    Returns the number of groups formed.
    """
    by_author: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        if r.get("is_low_content"):
            by_author[r.get("author_id") or ""].append(r)

    next_group = 0
    for msgs in by_author.values():
        msgs.sort(key=lambda r: r.get("ts_video_ms") or 0)
        run: list[dict] = []

        def flush(run: list[dict]) -> None:
            nonlocal next_group
            if len(run) < 2:
                return
            word = "".join(_alnum_core(r["text_clean"]) for r in run)
            for r in run:
                r["vspam_group_id"] = next_group
                r["reconstructed"] = word
            next_group += 1

        for r in msgs:
            ts = r.get("ts_video_ms") or 0
            if run and ts - (run[-1].get("ts_video_ms") or 0) > _VSPAM_WINDOW_MS:
                flush(run)
                run = []
            run.append(r)
        flush(run)

    return next_group


# --------------------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------------------
def clean_match(match_id: str, raw_dir: Path, interim_dir: Path) -> Path:
    """Run the full Stage-1 pipeline for one match; write the interim JSONL and print a summary."""
    in_path = raw_dir / f"{match_id}.messages.jsonl"
    if not in_path.exists():
        raise FileNotFoundError(
            f"Stage-0 messages not found: {in_path} — run `uv run python src/collect.py "
            f"--match {match_id}` first."
        )
    out_path = interim_dir / f"{match_id}.messages.clean.jsonl"
    slang_map, emoji_map = load_resources()

    counts: Counter = Counter()
    records: list[dict] = []
    with open(in_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            msg = json.loads(line)
            counts["read"] += 1
            if msg.get("author_type") in _DROP_AUTHOR_TYPES:
                counts[f"dropped:{msg['author_type']}"] += 1
                continue
            normalize_message(msg, slang_map, emoji_map)
            records.append(msg)

    assign_dedup_ids(records)
    n_vspam_groups = assign_vspam_ids(records)

    with open(out_path, "w", encoding="utf-8") as f:
        for r in records:
            # Emit a canonical, fully-populated §6.1 record (fills any field Stage 0 omitted).
            f.write(json.dumps(ChatMessage(**_coerce(r)).to_dict(), ensure_ascii=False) + "\n")
            counts["written"] += 1
            if r.get("is_elongated"):
                counts["elongated"] += 1
            if r.get("is_shouting"):
                counts["shouting"] += 1
            if r.get("is_low_content"):
                counts["low_content"] += 1
            if r.get("vspam_group_id") is not None:
                counts["vspam_members"] += 1
            if r.get("is_spam"):
                counts["spam"] += 1

    n_dedup_groups = len({r["dedup_group_id"] for r in records})
    _print_summary(match_id, out_path, counts, n_dedup_groups, n_vspam_groups)
    return out_path


# Fields the ChatMessage dataclass accepts (so extra/unknown keys in a record are ignored).
_CHATMESSAGE_FIELDS = set(ChatMessage.__dataclass_fields__)


def _coerce(record: dict) -> dict:
    """Keep only known ChatMessage fields and re-type ``author_type`` back to the enum."""
    d = {k: v for k, v in record.items() if k in _CHATMESSAGE_FIELDS}
    d["author_type"] = AuthorType(d["author_type"])
    return d


def _print_summary(
    match_id: str, out_path: Path, counts: Counter, n_dedup_groups: int, n_vspam_groups: int
) -> None:
    dropped = {
        k.split(":", 1)[1]: v for k, v in sorted(counts.items()) if k.startswith("dropped:")
    }
    print(f"\n=== Limpeza {match_id} ===")
    print(f"[read]    {counts['read']} mensagens brutas")
    print(f"[drop]    ruído system/mod/owner: {dict(dropped)} (total {sum(dropped.values())})")
    print(f"[write]   {counts['written']} mensagens -> {out_path.name}")
    print(
        f"          elongadas: {counts['elongated']} | caixa-alta: {counts['shouting']} | "
        f"spam link: {counts['spam']}"
    )
    print(
        f"          dedup groups: {n_dedup_groups} | "
        f"low-content: {counts['low_content']} | "
        f"vertical-spam: {counts['vspam_members']} msgs em {n_vspam_groups} grupos"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage 1 — clean & normalize live-chat messages.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--match", help="match_id to clean (from config.yaml)")
    group.add_argument("--all", action="store_true", help="clean every match in config.yaml")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="path to config.yaml")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    raw_dir = REPO_ROOT / cfg["paths"]["raw_dir"]
    interim_dir = REPO_ROOT / cfg["paths"]["interim_dir"]
    interim_dir.mkdir(parents=True, exist_ok=True)
    matches = cfg.get("matches", [])

    if args.all:
        selected = [m["match_id"] for m in matches]
    else:
        known = [m["match_id"] for m in matches]
        if args.match not in known:
            parser.error(f"match_id {args.match!r} not in config. Known: {', '.join(known)}")
        selected = [args.match]

    for match_id in selected:
        clean_match(match_id, raw_dir, interim_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
