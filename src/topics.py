"""Stage 3 — Track A: moment detection via n-grams + keyword frequency
(docs/PROJECT_REFERENCE.md §7 Stage 3 / §8.5).

Reads the Stage-2 classified chat (``src/data/processed/<match_id>.messages.sentiment.jsonl``) and
writes a windowed n-gram aggregate (``src/data/processed/<match_id>.ngrams_per_window.parquet``)
answering *"which expressions spike in each time window"* — Gamesight's standout-moment tool. This
is the main feed for the Stage-4 event-aligned timeline.

Track A only (D11); Track B — BERTopic semantic grouping + spaCy NER + a nickname lexicon for
aspect-based "who gets blamed?" sentiment (D12) — is deferred. n-grams cannot bind sentiment to an
entity nor collapse "juiz ladrão"/"VAR é vergonha" into one topic; that is Track B's job.

Method:
- Tokenizes ``text_clean`` with the Stage-1 bracket tokens preserved (``[LAUGH]`` kept as a mood
  signal; ``[EMOJI_*]``/``[EMOTE_*]`` excluded by default so words don't drown), pt-BR stopwords
  removed (``src/resources/lexicons/stopwords_pt.txt``), short tokens dropped.
- Buckets messages into fixed video-relative windows (``ts_video_ms // window_ms``; NOT wall-clock)
  and builds a (window × n-gram) count matrix via scikit-learn ``CountVectorizer`` with
  ``ngram_range``. Each message is one document, so n-grams never span message boundaries.
- **Keeps repeats (D8 intensity view):** copypasta spiking ("GOOOOL", "VAR") *is* the moment-
  detection signal, so every row is counted (no dedup on ``dedup_group_id``).
- Ranks each window's n-grams by raw ``count`` (transparent "most spoken") and additionally carries
  a per-window ``tfidf`` **salience** (each window = one document) that flags terms *distinctive* to
  that window vs. the whole match — the signal Stage 4 can threshold for spikes.

CLI (run from the repo root): ``uv run python src/topics.py --match <match_id>`` or ``--all``.
Requires the NLP stack (scikit-learn): ``uv sync --group nlp``.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

# Allow ``uv run python src/topics.py`` (script run, no package) to import sibling modules.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from collect import DEFAULT_CONFIG, REPO_ROOT, load_config  # noqa: E402

RESOURCES_DIR = Path(__file__).resolve().parent / "resources" / "lexicons"

# Track A defaults; the `topics:` block in config.yaml overrides these. ngram_range is a list in
# YAML and coerced to a tuple before use.
_DEFAULT_TOPICS_CFG = {
    "window_s": 60,
    "ngram_range": [1, 3],
    "top_k": 15,
    "min_count": 3,
    "min_df": 5,
    "include_laugh": True,
    "include_emoji_emote": False,
}

# Minimum length of a plain word token (after punctuation strip) to be counted. Drops single-char
# vertical-spam residue ("g"/"o"/"l") and most noise; bracket tokens bypass this.
_MIN_WORD_LEN = 3

# Bracket tokens injected by Stage 1: [LAUGH], [EMOJI_*], [EMOTE_*]. Matched before lowercasing.
_TOKEN_RE = re.compile(r"^\[(LAUGH|EMOJI_.+|EMOTE_.+)\]$")
_STRIP_CHARS = ".,!?;:()\"'-…"


# --------------------------------------------------------------------------------------
# Resources
# --------------------------------------------------------------------------------------
def load_stopwords(path: Path | None = None) -> frozenset[str]:
    """Load the pt-BR stopword list (one token per line; '#'/blank lines ignored)."""
    path = path or (RESOURCES_DIR / "stopwords_pt.txt")
    words: set[str] = set()
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            tok = line.strip()
            if tok and not tok.startswith("#"):
                words.add(tok.lower())
    return frozenset(words)


# --------------------------------------------------------------------------------------
# Tokenization
# --------------------------------------------------------------------------------------
def make_tokenizer(
    stopwords: frozenset[str],
    include_laugh: bool = True,
    include_emoji_emote: bool = False,
    min_word_len: int = _MIN_WORD_LEN,
):
    """Build a ``text -> list[str]`` tokenizer for ``CountVectorizer(tokenizer=..., lowercase=False)``.

    Bracket tokens are preserved intact and gated by the toggles; other tokens are lowercased,
    stripped of edge punctuation, and dropped when too short or a stopword. Returned as a closure so
    the config (stopwords + toggles) is captured without module-level globals.
    """

    def tokenizer(text: str) -> list[str]:
        out: list[str] = []
        for tok in text.split():
            m = _TOKEN_RE.match(tok)
            if m:
                kind = m.group(1)
                if kind == "LAUGH":
                    if include_laugh:
                        out.append(tok)
                elif include_emoji_emote:
                    out.append(tok)
                continue
            core = tok.strip(_STRIP_CHARS).lower()
            if len(core) >= min_word_len and core not in stopwords:
                out.append(core)
        return out

    return tokenizer


def window_index(ts_video_ms: int, window_ms: int) -> int:
    """Video-relative window bucket for a timestamp (``ts // window_ms``; NOT wall-clock)."""
    return int(ts_video_ms) // window_ms


def select_top_k(
    terms: list[tuple[str, int, float]], top_k: int, min_count: int
) -> list[tuple[str, int, float]]:
    """Pick a window's top-K n-grams: drop those below ``min_count``, rank by count then salience.

    ``terms`` are ``(ngram, count, tfidf)``. Sort is descending count, then descending tfidf, then
    the n-gram string (a stable, deterministic tie-break). Pure — unit-tested without sklearn.
    """
    filtered = [t for t in terms if t[1] >= min_count]
    filtered.sort(key=lambda t: (-t[1], -t[2], t[0]))
    return filtered[:top_k]


def _text_of(record: dict) -> str:
    """The text a message contributes: ``text_clean``, falling back to ``text_raw``."""
    text = (record.get("text_clean") or "").strip()
    if not text:
        text = (record.get("text_raw") or "").strip()
    return text


# --------------------------------------------------------------------------------------
# Windowed n-gram extraction
# --------------------------------------------------------------------------------------
def run_match(
    match_id: str, processed_dir: Path, tcfg: dict
) -> tuple[Path, Path]:
    """Run Stage-3 Track A for one match; write the Parquet aggregate + top-1 CSV, print a summary.

    Returns ``(parquet_path, csv_path)``. Imports scikit-learn lazily so the module loads (and the
    pure helpers stay testable) without the ``nlp`` dependency group.
    """
    import numpy as np
    import pandas as pd
    from scipy.sparse import csr_matrix
    from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer

    in_path = processed_dir / f"{match_id}.messages.sentiment.jsonl"
    if not in_path.exists():
        raise FileNotFoundError(
            f"classified input não encontrado: {in_path} (rode src/sentiment.py primeiro)"
        )
    out_parquet = processed_dir / f"{match_id}.ngrams_per_window.parquet"
    out_csv = processed_dir / f"{match_id}.top_ngram_per_window.csv"

    window_ms = int(tcfg["window_s"]) * 1000
    ngram_range = tuple(tcfg["ngram_range"])
    top_k = int(tcfg["top_k"])
    min_count = int(tcfg["min_count"])
    min_df = int(tcfg["min_df"])

    # Read messages: full per-window volume (all messages) vs. the texts fed to the vectorizer.
    volume: Counter = Counter()      # window -> message count (chat volume, D8 keep-repeats)
    texts: list[str] = []            # one document per message (prevents cross-message n-grams)
    text_windows: list[int] = []     # window id aligned to `texts`
    n_read = 0
    with open(in_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            ts = r.get("ts_video_ms")
            if ts is None:
                continue
            n_read += 1
            w = window_index(ts, window_ms)
            volume[w] += 1
            text = _text_of(r)
            if text:
                texts.append(text)
                text_windows.append(w)

    if not texts:
        raise SystemExit(f"nenhum texto contável em {in_path.name} — verifique o Stage 1/2.")

    tokenizer = make_tokenizer(
        load_stopwords(),
        include_laugh=bool(tcfg["include_laugh"]),
        include_emoji_emote=bool(tcfg["include_emoji_emote"]),
    )
    # lowercase=False: our tokenizer lowercases words itself and must see the UPPERCASE bracket
    # tokens ([LAUGH]) intact; token_pattern=None silences the unused-pattern warning.
    vectorizer = CountVectorizer(
        tokenizer=tokenizer,
        token_pattern=None,
        lowercase=False,
        ngram_range=ngram_range,
        min_df=min_df,
    )
    X = vectorizer.fit_transform(texts)  # (n_messages x n_terms) counts
    features = vectorizer.get_feature_names_out()

    # Aggregate messages -> windows: W (n_windows x n_messages) of ones, WX = window x term counts.
    windows_sorted = sorted(set(text_windows))
    win_to_row = {w: i for i, w in enumerate(windows_sorted)}
    rows = np.fromiter((win_to_row[w] for w in text_windows), dtype=np.int64, count=len(text_windows))
    cols = np.arange(len(text_windows), dtype=np.int64)
    W = csr_matrix(
        (np.ones(len(text_windows), dtype=np.int64), (rows, cols)),
        shape=(len(windows_sorted), len(text_windows)),
    )
    WX = (W @ X).tocsr()  # window x term counts

    # Per-window salience: tf-idf over the window-count matrix (each window = one document).
    tfidf = TfidfTransformer().fit_transform(WX).tocsr()

    out_rows: list[dict] = []
    for i, w in enumerate(windows_sorted):
        s, e = WX.indptr[i], WX.indptr[i + 1]
        term_cols = WX.indices[s:e]
        counts = WX.data[s:e]
        ts_, te_ = tfidf.indptr[i], tfidf.indptr[i + 1]
        tf_map = dict(zip(tfidf.indices[ts_:te_], tfidf.data[ts_:te_]))
        terms = [
            (features[c], int(cnt), float(tf_map.get(c, 0.0)))
            for c, cnt in zip(term_cols, counts)
        ]
        for rank, (ngram, count, tf) in enumerate(select_top_k(terms, top_k, min_count), start=1):
            out_rows.append(
                {
                    "match_id": match_id,
                    "window_index": int(w),
                    "ts_video_ms_start": int(w) * window_ms,
                    "window_s": window_ms // 1000,
                    "ngram": ngram,
                    "n": ngram.count(" ") + 1,
                    "count": count,
                    "tfidf": tf,
                    "rank": rank,
                    "n_messages_window": int(volume[w]),
                }
            )

    df = pd.DataFrame(out_rows, columns=_OUTPUT_COLUMNS)
    df.to_parquet(out_parquet, index=False)

    # Companion CSV: the single top n-gram per window (quick event-sync scan).
    top1 = df[df["rank"] == 1].drop(columns=["rank"]).reset_index(drop=True)
    top1.to_csv(out_csv, index=False, encoding="utf-8")

    global_counts = np.asarray(WX.sum(axis=0)).ravel()
    _print_summary(match_id, out_parquet, out_csv, n_read, windows_sorted, features, global_counts)
    return out_parquet, out_csv


_OUTPUT_COLUMNS = [
    "match_id",
    "window_index",
    "ts_video_ms_start",
    "window_s",
    "ngram",
    "n",
    "count",
    "tfidf",
    "rank",
    "n_messages_window",
]


def _print_summary(match_id, out_parquet, out_csv, n_read, windows_sorted, features, global_counts):
    import numpy as np

    top_idx = np.argsort(global_counts)[::-1][:15]
    top_global = [(features[i], int(global_counts[i])) for i in top_idx if global_counts[i] > 0]
    print(f"\n=== Track A / n-grams {match_id} ===")
    print(f"[read]   {n_read} mensagens classificadas")
    print(
        f"[window] {len(windows_sorted)} janelas | vocabulário: {len(features)} n-grams "
        f"(pós min_df)"
    )
    print(f"[write]  {out_parquet.name} + {out_csv.name}")
    print(f"         top n-grams (jogo todo): {top_global}")


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Stage 3 Track A — windowed n-grams / moment detection (PT)."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--match", help="match_id to process (from config.yaml)")
    group.add_argument("--all", action="store_true", help="process every match in config.yaml")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="path to config.yaml")
    parser.add_argument("--window-s", type=int, default=None, help="override topics.window_s")
    parser.add_argument("--top-k", type=int, default=None, help="override topics.top_k")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    processed_dir = REPO_ROOT / cfg["paths"]["processed_dir"]
    processed_dir.mkdir(parents=True, exist_ok=True)

    tcfg = {**_DEFAULT_TOPICS_CFG, **(cfg.get("topics") or {})}
    if args.window_s is not None:
        tcfg["window_s"] = args.window_s
    if args.top_k is not None:
        tcfg["top_k"] = args.top_k

    matches = cfg.get("matches", [])
    if args.all:
        selected = [m["match_id"] for m in matches]
    else:
        known = [m["match_id"] for m in matches]
        if args.match not in known:
            parser.error(f"match_id {args.match!r} not in config. Known: {', '.join(known)}")
        selected = [args.match]

    for match_id in selected:
        run_match(match_id, processed_dir, tcfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
