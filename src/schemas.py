"""Data contract for the pipeline.

Single source of truth for the record shapes every stage agrees on
(`docs/PROJECT_REFERENCE.md` §6). Implemented with stdlib ``dataclasses`` + ``enum`` to
avoid a heavyweight dependency — these records are plain, serializable structs.

Conventions:
- ``ts_video_ms`` is a video-relative millisecond offset (NOT wall-clock).
- JSON Lines (``.jsonl``) is used for per-message records; Parquet for downstream aggregates.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum


class AuthorType(str, Enum):
    """Type of the chat author / message (§6.1).

    ``str`` mixin so the value serializes directly to its string form in JSON.
    """

    NORMAL = "normal"
    MEMBER = "member"
    SUPERCHAT = "superchat"
    MODERATOR = "moderator"
    OWNER = "owner"
    SYSTEM = "system"


class EventType(str, Enum):
    """Match event ground-truth categories (§6.2)."""

    GOAL = "goal"
    PENALTY = "penalty"
    VAR = "var"
    RED_CARD = "red_card"
    YELLOW_CARD = "yellow_card"
    SUB = "sub"
    KICKOFF = "kickoff"
    HALFTIME = "halftime"
    FULLTIME = "fulltime"
    BIG_CHANCE = "big_chance"


@dataclass
class ChatMessage:
    """A single collected chat message (§6.1).

    Stage 0 fills everything except ``text_clean`` (Stage 1) and the sentiment/topic
    fields (Stages 2–3, not part of this struct yet).
    """

    match_id: str
    message_id: str
    ts_video_ms: int  # video-relative offset in milliseconds, NOT wall-clock
    author_id: str
    author_type: AuthorType
    text_raw: str
    emojis: list[str] = field(default_factory=list)  # Unicode emoji chars
    emotes: list[str] = field(default_factory=list)  # channel-custom (member) emotes
    is_superchat: bool = False
    superchat_value: str | None = None  # raw amount text, e.g. "R$ 5,00"

    # ---- Stage 1 (cleaning) fields; None/False until clean.py fills them (§7 Stage 1) ----
    text_clean: str | None = None  # normalized text (laughter/elongation/emoji tokens)
    dedup_group_id: str | None = None  # short hash of text_clean; repeats share an id (D8)
    is_shouting: bool = False  # ALL-CAPS emphasis, detected BEFORE lowercasing
    is_elongated: bool = False  # had a 3+ char run collapsed ("goool" -> "gol") (D24)
    is_low_content: bool = False  # single-char / vertical-spam member ("g","o","l") (D23)
    vspam_group_id: int | None = None  # groups a same-author run of single-char messages (D23)
    reconstructed: str | None = None  # a vspam run's chars joined in order, e.g. "gool" (D23)
    is_spam: bool = False  # link / self-promo heuristic hit; flagged, not deleted

    # ---- Stage 2 (sentiment) fields; None/False until sentiment.py fills them (§7 Stage 2) ----
    # The label field permits "mixed", but the first pass emits only the 3 base classes and leaves
    # is_sarcasm False — Mixed = sentiment incongruence = sarcasm (D10) is a deferred follow-up.
    sentiment_label: str | None = None  # "positive"|"negative"|"neutral"|"mixed" (§6.3)
    sentiment_score: float | None = None  # continuous polarity in [-1, 1] = P(pos) - P(neg)
    is_sarcasm: bool = False  # true when label == "mixed" via incongruence (deferred: always False)

    # ---- Stage 3 Track B (topics/entities) fields; None/True until topics_b.py fills them (§6.3) ----
    target_entity: str | None = None  # entity the sentiment is about (NER/nickname-resolved) (D12)
    topic_id: int | None = None  # BERTopic cluster id (-1 = outlier); None until assigned (D12)
    on_topic: bool = True  # match talk vs. side chatter; feeds the §8.5 on/off-topic ratio

    def to_dict(self) -> dict:
        """Serialize to a JSON-ready dict (enum -> its string value)."""
        d = asdict(self)
        d["author_type"] = self.author_type.value
        return d


@dataclass
class MatchEvent:
    """One match event ground-truth record (§6.2).

    ``ts_video_ms_est`` is left ``None`` until Stage 4 estimates the broadcast delay and
    maps the official match minute onto a video offset.
    """

    match_id: str
    minute: int  # official match minute
    event_type: EventType
    team: str | None = None
    player: str | None = None
    description: str | None = None
    ts_video_ms_est: int | None = None  # filled after Stage 4 delay calibration

    def to_dict(self) -> dict:
        d = asdict(self)
        d["event_type"] = self.event_type.value
        return d


# Column order for the match event ground-truth CSV (one row per event).
# Used by the events template and the loader/validator in collect.py.
EVENT_CSV_COLUMNS = [
    "match_id",
    "minute",
    "ts_video_ms_est",
    "event_type",
    "team",
    "player",
    "description",
]

_VALID_EVENT_TYPES = {e.value for e in EventType}


def validate_event_row(row: dict) -> list[str]:
    """Validate one event ground-truth CSV row; return a list of error strings.

    An empty list means the row is valid. Designed for the events loader to collect and
    report every problem in a file at once rather than failing on the first bad row.
    """
    errors: list[str] = []

    match_id = (row.get("match_id") or "").strip()
    if not match_id:
        errors.append("missing match_id")

    minute_raw = (row.get("minute") or "").strip()
    if not minute_raw:
        errors.append("missing minute")
    else:
        try:
            int(minute_raw)
        except ValueError:
            errors.append(f"minute is not an integer: {minute_raw!r}")

    event_type = (row.get("event_type") or "").strip()
    if not event_type:
        errors.append("missing event_type")
    elif event_type not in _VALID_EVENT_TYPES:
        errors.append(
            f"unknown event_type {event_type!r} "
            f"(expected one of {sorted(_VALID_EVENT_TYPES)})"
        )

    ts_est_raw = (row.get("ts_video_ms_est") or "").strip()
    if ts_est_raw:  # optional; only validate when present
        try:
            int(ts_est_raw)
        except ValueError:
            errors.append(f"ts_video_ms_est is not an integer: {ts_est_raw!r}")

    return errors
