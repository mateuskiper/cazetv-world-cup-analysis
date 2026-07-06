# live-stream-chat-analysis

Offline (post-stream) analysis of YouTube **live-chat replays** from CazeTV's 2026 World Cup
match broadcasts. The chat is **primarily Portuguese (pt-BR)**. For each match, the pipeline
answers five questions:

1. **Words per minute** — chat volume over the stream.
2. **People mentions per minute** — which players/people the chat talks about, when.
3. **Sentiment per minute** — polarity plus a mood axis (euforia / otimismo / neutro /
   pessimismo / revolta), aligned to the match timeline.
4. **Event detection** — the match's key moments, what the chat said about them, and how it felt.
5. **Blame** — for each event, who the chat holds responsible (the "culpado") and who it
   celebrates (the "herói").

All analysis runs **after the stream ends**, so accuracy is prioritized over latency and the
full message history is processed at once.

> The full build specification lives in
> **[`docs/PROJECT_REFERENCE.md`](./docs/PROJECT_REFERENCE.md)** — pipeline stages, data schemas,
> metrics catalog, validation strategy, and hard constraints. Per-stage progress notes, the
> decision log (D1–D36) and the environment/tooling rationale live under
> **[`docs/`](./docs/index.md)**. Read these before working on the pipeline. Technical playbook
> reference:
> [Gamesight — Chat Sentiment Analysis](https://blog.gamesight.io/product-feature-chat-sentiment-analysis/).

## Pipeline

```
[0] COLLECTION ──► [1] CLEANING ──► [2] SENTIMENT ──► [3] TOPICS/ENTITIES ──► [4] TEMPORAL ──► [R] REPORT
   chat replay       normalize        3-class +          A: n-grams/moments     windowed          5 headline
   + event ground    filter noise     polarity score     B: BERTopic + NER      aggregation,      figures +
   truth (API-       pt-BR prep       (+2b: emotion         + nickname          anchored event    report.md
   Football)                          sidecar)              lexicon             alignment
```

Stages are file-in/file-out and re-runnable; each writes a versioned artifact under `src/data/`.

**Stage 3 has two distinct tracks** (not a simple/advanced spectrum — they answer different
questions):
- **Track A — moment detection (n-grams + keyword frequency):** which expressions spike in a
  time window. Cheap and transparent; most of the value for the event-aligned timeline.
- **Track B — grouped topics + entity assignment (BERTopic + spaCy NER + nickname lexicon):**
  semantic grouping (collapsing "juiz ladrão" / "VAR é uma vergonha" into one
  *referee-complaints* topic) and **aspect-based sentiment** — the "who gets the blame?" metric.

## Current state

**All stages (0–4), the event-ground-truth builder, the report layer and the validation harness
are implemented.** See [`docs/index.md`](./docs/index.md) for the live per-stage snapshot.

- Reference match `BRA_vs_NOR_2026` processed end to end: 147,680 raw → 145,088 clean messages.
- Sentiment validation is at **silver** (LLM pre-annotation, human review pending):
  acc 0.605 / macro-F1 0.462 — every report carries this caveat until the gold pass.
- The report isolates the match's refereeing controversy from the chat alone
  (video min 322–333, top n-grams `juiz`/`ladrão`/`roubo`, culpado: **Arbitragem**).

## Setup

Dependencies are managed with [uv](https://docs.astral.sh/uv/).

```sh
# Core deps only (collection, events builder, temporal, report):
uv sync

# Add the NLP stack (sentiment, emotions, topics; pulls torch/transformers/spacy — large):
# On Windows this installs the CUDA 12.6 GPU build of torch automatically.
uv sync --group nlp

# Track B NER prerequisite: download the Portuguese spaCy model after syncing the nlp group.
uv run python -m spacy download pt_core_news_lg

# Stage 0 needs the Deno JS runtime on PATH (yt-dlp uses it to solve YouTube's JS challenges):
winget install denoland.deno
```

For the event ground truth via API-Football you also need an API key (free tier works for
testing; season coverage may require a paid plan):

```powershell
$env:API_FOOTBALL_KEY = "your-key"   # PowerShell; only needed on a cache miss
```

**Hardware target:** Windows 11 + NVIDIA RTX 3050 6 GB. `torch` is pinned to the CUDA 12.6 build
on Windows; the 6 GB VRAM ceiling means modest inference batches and fp16 — see `AGENTS.md`.

## End-to-end walkthrough

Run everything from the repo root. Match ids come from the registry in
`src/config/config.yaml` (`--all` processes every configured match). The reference id below is
`BRA_vs_NOR_2026`.

### 0. Register the match

Add an entry under `matches:` in `src/config/config.yaml`: `match_id`, `video_id`/`url`, and —
for the event alignment — `fixture_id` (API-Football) plus the two **stream-video anchors**
`kickoff_video_s` and `second_half_video_s` (seconds or `"H:MM:SS"`, read off the VOD where the
match and the second half kick off).

### 1. Collect the chat replay (network; `src/data/raw/` is immutable and cached)

```sh
uv run python src/collect.py --match BRA_vs_NOR_2026
```

Long watchalong streams (>~5h) need the `innertube-seek` backend (per-match `downloader:` key);
it is resumable — re-run the same command after an interruption.

### 2. Build the event ground truth from API-Football

```sh
uv run python src/events_api.py --match BRA_vs_NOR_2026 --lineups
```

Writes `src/data/events/BRA_vs_NOR_2026.csv` with `ts_video_ms_est` **anchored per half** (this
is what aligns chat time to match time across the halftime break) and, with `--lineups`, merges
both squads + coaches into the entity lexicon (`src/resources/entities/entities.json`).
Nicknames ("vini", "ney") are curated manually in the same file. Raw API responses are cached;
a hand-edited CSV is never overwritten without `--force`. No key / no coverage? Fill the CSV
manually — see `src/data/events/README.md`.

### 3. Clean & normalize

```sh
uv run python src/clean.py --match BRA_vs_NOR_2026
```

### 4. Sentiment (GPU, nlp group)

```sh
uv run --group nlp python src/sentiment.py --match BRA_vs_NOR_2026
# Optional Stage 2b — emotion sidecar (joy/anger/... per message; report joins it if present):
uv run --group nlp python src/emotion.py --match BRA_vs_NOR_2026
```

### 5. Topics & entities

```sh
uv run --group nlp python src/topics.py   --match BRA_vs_NOR_2026   # Track A: moments/n-grams
uv run --group nlp python src/topics_b.py --match BRA_vs_NOR_2026   # Track B: topics + entities
```

Track B embeds each unique message once and caches embeddings (`.embeddings.npy`), so re-runs
after a lexicon update only redo NER/assignment.

### 6. Temporal aggregation (core deps)

```sh
uv run python src/temporal.py --match BRA_vs_NOR_2026 --plot
```

Check `src/data/processed/BRA_vs_NOR_2026.temporal_meta.json`: with the events CSV from step 2
you should see `delay_source: "anchored"` and a high `delay_score` (goal spikes landing on the
anchored minutes — the built-in sanity check).

### 7. Report — the five visualizations

```sh
uv run python src/report.py --match BRA_vs_NOR_2026
```

Outputs under `src/data/processed/`: `BRA_vs_NOR_2026_report_*.png` (words/min, mentions/min,
sentiment/min + mood band, event timeline, blame per event, and emotions if the sidecar exists)
plus `BRA_vs_NOR_2026.report.md` with the event cards and culpado/herói tables.

### 8. Validate before quoting numbers (§9)

```sh
uv run python src/sample_annotations.py --match BRA_vs_NOR_2026        # stratified 600-row sample
# review/fill gold_label in src/annotation/<match>.sample.csv (see guidelines.md), then:
uv run --group nlp python src/eval_sentiment.py --match BRA_vs_NOR_2026
```

A sentiment number without a measured macro-F1 is a chart, not a finding. Current reference
numbers (silver): acc 0.605 / macro-F1 0.462.

### Re-running after a change

Each stage only depends on the previous one's artifact: lexicon changed → re-run
`topics_b.py → temporal.py → report.py`; events CSV changed → `temporal.py → report.py`;
anything in `src/data/raw/` is never re-downloaded.

```sh
uv run python -m pytest src/tests   # 98 tests, no GPU/network needed
```

> **Windows/uv note:** alternating `uv run` and `uv run --group nlp` re-syncs the venv each
> time. If pandas ever crashes on import with `0xc0000374` after such a flip, run
> `uv sync --reinstall-package pandas --reinstall-package numpy --reinstall-package pyarrow
> --reinstall-package matplotlib`.

## Conventions

**Documentation, docstrings, and code comments are in English.** The analysis domain and the
chat data are pt-BR, so identifiers and user-facing runtime output (`print`, plot labels) may
stay in Portuguese.
