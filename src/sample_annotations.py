"""Stage 2 validation — build a stratified gold-standard annotation sample (§9).

PT-domain validation is the pipeline's weakest link: no sentiment number ships without a measured
macro-F1 against manually labelled data. This script draws a **model-independent** sample from the
cleaned chat and writes an annotation template (``src/annotation/<match_id>.sample.csv``) with a
blank ``gold_label`` column for a human to fill following ``src/annotation/guidelines.md``.

Stratification (§9 wants coverage across match phases — calm play, goals, VAR, blowouts):
- The timeline is split into equal time buckets; half the budget is spread evenly across buckets
  so calm phases are not drowned out by high-volume ones.
- The other half is drawn from **high-signal** rows (shouting / elongation / laughter), which
  concentrate at the emotional spikes (goals, VAR) that are short in wall-clock time.
Spam and single-char low-content rows are excluded, and identical ``text_clean`` is de-duplicated
so annotation effort is not wasted on copypasta.

CLI (run from the repo root):
    uv run python src/sample_annotations.py --match <match_id> [--n 600] [--buckets 20] [--seed 7]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from collect import DEFAULT_CONFIG, REPO_ROOT, load_config  # noqa: E402

ANNOTATION_DIR = REPO_ROOT / "src" / "annotation"

# Columns written to the template. ``gold_label`` and ``notes`` are left blank for the annotator.
_OUTPUT_COLUMNS = [
    "match_id",
    "message_id",
    "ts_video_ms",
    "author_type",
    "text_raw",
    "text_clean",
    "is_shouting",
    "is_elongated",
    "gold_label",
    "notes",
]


def _stratified_by_bucket(frame: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """Sample ~``n`` rows spread as evenly as possible across the ``bucket`` column."""
    if n <= 0 or frame.empty:
        return frame.iloc[0:0]
    n = min(n, len(frame))
    buckets = frame["bucket"].unique()
    per = max(1, n // len(buckets))
    picks = [
        g.sample(n=min(per, len(g)), random_state=seed) for _, g in frame.groupby("bucket")
    ]
    out = pd.concat(picks) if picks else frame.iloc[0:0]
    if len(out) < n:  # top up from the remainder to hit the target
        rest = frame.drop(index=out.index)
        out = pd.concat([out, rest.sample(n=min(n - len(out), len(rest)), random_state=seed)])
    return out.head(n)


def sample_match(
    match_id: str, interim_dir: Path, n: int, buckets: int, seed: int, force: bool
) -> Path:
    """Draw a stratified sample for one match and write the annotation template CSV."""
    in_path = interim_dir / f"{match_id}.messages.clean.jsonl"
    if not in_path.exists():
        raise FileNotFoundError(
            f"cleaned input não encontrado: {in_path} (rode src/clean.py primeiro)"
        )
    ANNOTATION_DIR.mkdir(parents=True, exist_ok=True)
    out_path = ANNOTATION_DIR / f"{match_id}.sample.csv"
    if out_path.exists() and not force:
        raise FileExistsError(
            f"{out_path.name} já existe (pode conter anotações). Use --force para sobrescrever."
        )

    df = pd.read_json(in_path, lines=True)
    frame = df[~df["is_spam"] & ~df["is_low_content"]].copy()
    frame["text_clean"] = frame["text_clean"].fillna("").astype(str)
    frame = frame[frame["text_clean"].str.strip() != ""]
    frame = frame.drop_duplicates(subset="text_clean")
    frame["bucket"] = pd.cut(frame["ts_video_ms"], bins=buckets, labels=False)

    high = frame[
        frame["is_shouting"]
        | frame["is_elongated"]
        | frame["text_clean"].str.contains("[LAUGH]", regex=False)
    ]
    signal = _stratified_by_bucket(high, n // 2, seed)
    base = _stratified_by_bucket(frame.drop(index=signal.index), n - len(signal), seed)

    sample = pd.concat([signal, base]).drop_duplicates(subset="message_id")
    sample = sample.sort_values("ts_video_ms")
    sample["gold_label"] = ""
    sample["notes"] = ""
    sample[_OUTPUT_COLUMNS].to_csv(out_path, index=False, encoding="utf-8")

    print(f"\n=== Amostra de anotação {match_id} ===")
    print(f"[frame]  {len(frame)} candidatos (após remover spam/low-content e deduplicar)")
    print(f"[sample] {len(sample)} mensagens ({len(signal)} de alto sinal + {len(base)} base)")
    print(f"[write]  -> {out_path}")
    print("          preencha a coluna gold_label seguindo src/annotation/guidelines.md")
    return out_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage 2 — sample messages for gold annotation.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--match", help="match_id to sample (from config.yaml)")
    group.add_argument("--all", action="store_true", help="sample every match in config.yaml")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="path to config.yaml")
    parser.add_argument("--n", type=int, default=600, help="target sample size (default 600)")
    parser.add_argument("--buckets", type=int, default=20, help="timeline buckets (default 20)")
    parser.add_argument("--seed", type=int, default=7, help="RNG seed (default 7)")
    parser.add_argument("--force", action="store_true", help="overwrite an existing sample CSV")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    interim_dir = REPO_ROOT / cfg["paths"]["interim_dir"]
    matches = cfg.get("matches", [])

    if args.all:
        selected = [m["match_id"] for m in matches]
    else:
        known = [m["match_id"] for m in matches]
        if args.match not in known:
            parser.error(f"match_id {args.match!r} not in config. Known: {', '.join(known)}")
        selected = [args.match]

    for match_id in selected:
        sample_match(match_id, interim_dir, args.n, args.buckets, args.seed, args.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
