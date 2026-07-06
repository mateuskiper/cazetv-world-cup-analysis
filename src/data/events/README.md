# Match Event Ground Truth

One CSV per match (`<match_id>.csv`), a first-class deliverable (D6): without a per-minute
timeline of goals/cards/VAR/subs the temporal analysis (Stage 4 — the project's main hook)
cannot be done. See `docs/PROJECT_REFERENCE.md` §6.2 and §7 Stage 0.

These files are **filled manually** — source from a minute-by-minute stats feed or annotate
from the video.

## Schema (`schemas.EVENT_CSV_COLUMNS`)
| Column | Meaning |
|---|---|
| `match_id` | Stable match id, matching the entry in `src/config/config.yaml`. |
| `minute` | **Official match minute** (integer). |
| `ts_video_ms_est` | Estimated video offset (ms). **Leave empty** — filled after Stage 4 stream-delay calibration. |
| `event_type` | One of: `goal, penalty, var, red_card, yellow_card, sub, kickoff, halftime, fulltime, big_chance`. |
| `team` | Team code (optional). |
| `player` | Player name (optional). |
| `description` | Free text, e.g. "2-0, bicycle kick" (optional). |

## Loader behavior (`collect.load_events_ground_truth`)
- Rows whose first cell starts with `#` are treated as comments and skipped — so the template's
  example rows can stay until you replace them.
- Fully blank rows are skipped.
- A header-only / all-placeholder file loads as an empty event list (no error).
- Every malformed row (unknown `event_type`, non-integer `minute`, …) is reported together.
