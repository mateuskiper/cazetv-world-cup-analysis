"""Stage 2 validation — score the classifier against the gold-standard sample (§9).

Reads the manually-labelled annotation CSV (``src/annotation/<match_id>.sample.csv`` with
``gold_label`` filled) and the Stage-2 output (``src/data/processed/<match_id>.messages.sentiment
.jsonl``), joins them by ``message_id``, and reports accuracy, **macro-F1 per class**, and a
confusion matrix. Per §9 / D15, this is the gate: a sentiment number is not a finding until it has
a measured F1 here.

Because the first pass emits only 3 classes, gold ``mixed`` rows can never be matched — the report
breaks out where those sarcasm cases actually land (usually positive/negative), which quantifies
the cost of the deferred Mixed class and motivates the follow-up.

CLI (run from the repo root):
    uv run python src/eval_sentiment.py --match <match_id>
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from collect import DEFAULT_CONFIG, REPO_ROOT, load_config  # noqa: E402

ANNOTATION_DIR = REPO_ROOT / "src" / "annotation"
_LABELS = ["positive", "negative", "neutral", "mixed"]


def _load_predictions(processed_path: Path) -> dict[str, str]:
    """Stream the processed JSONL into a ``message_id -> sentiment_label`` map."""
    preds: dict[str, str] = {}
    with open(processed_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            preds[r["message_id"]] = r.get("sentiment_label")
    return preds


def _load_gold(gold_path: Path) -> pd.DataFrame:
    """Read the annotation CSV and keep only rows with a valid ``gold_label``."""
    df = pd.read_csv(gold_path, dtype={"message_id": str})
    df["gold_label"] = df["gold_label"].fillna("").astype(str).str.strip().str.lower()
    labelled = df[df["gold_label"] != ""].copy()
    unknown = set(labelled["gold_label"]) - set(_LABELS)
    if unknown:
        raise ValueError(f"gold_label(s) inválido(s) {sorted(unknown)}; use um de {_LABELS}")
    return labelled


def _confusion_matrix(pairs: list[tuple[str, str]]) -> None:
    """Print a gold (rows) x predicted (cols) confusion matrix without extra deps."""
    counts: Counter = Counter(pairs)
    header = "gold\\pred".ljust(10) + "".join(lab[:8].rjust(9) for lab in _LABELS)
    print(header)
    for g in _LABELS:
        row = g.ljust(10) + "".join(str(counts[(g, p)]).rjust(9) for p in _LABELS)
        print(row)


def eval_match(match_id: str, gold_path: Path, processed_path: Path) -> None:
    """Compute and print accuracy, macro-F1 per class, and the confusion matrix for one match."""
    if not gold_path.exists():
        raise FileNotFoundError(
            f"amostra de anotação não encontrada: {gold_path} "
            f"(rode src/sample_annotations.py e preencha gold_label)"
        )
    if not processed_path.exists():
        raise FileNotFoundError(
            f"saída do Stage 2 não encontrada: {processed_path} (rode src/sentiment.py primeiro)"
        )

    gold = _load_gold(gold_path)
    preds = _load_predictions(processed_path)
    gold["pred_label"] = gold["message_id"].map(preds)
    missing = int(gold["pred_label"].isna().sum())
    matched = gold.dropna(subset=["pred_label"])
    if matched.empty:
        raise ValueError("nenhuma linha anotada casou com a saída do Stage 2 (message_id).")

    from sklearn.metrics import classification_report

    y_true = matched["gold_label"].tolist()
    y_pred = matched["pred_label"].tolist()

    print(f"\n=== Validação de sentimento {match_id} ===")
    print(f"[gold]   {len(gold)} linhas anotadas | {len(matched)} casadas | {missing} sem par")
    acc = sum(t == p for t, p in zip(y_true, y_pred)) / len(matched)
    print(f"[acc]    acurácia: {acc:.3f}")
    print("[report] (macro-F1 é a linha 'macro avg')\n")
    print(
        classification_report(
            y_true, y_pred, labels=_LABELS, zero_division=0, digits=3
        )
    )
    print("[confusion] gold (linhas) x predito (colunas):")
    _confusion_matrix(list(zip(y_true, y_pred)))

    mixed = matched[matched["gold_label"] == "mixed"]
    if not mixed.empty:
        landing = Counter(mixed["pred_label"])
        print(
            f"\n[mixed]  {len(mixed)} sarcasmos anotados (classe Mixed adiada) caíram em: "
            f"{dict(landing)}"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage 2 — validate sentiment against gold labels.")
    parser.add_argument("--match", required=True, help="match_id to evaluate (from config.yaml)")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="path to config.yaml")
    parser.add_argument("--gold", type=Path, default=None, help="override annotation CSV path")
    parser.add_argument("--processed", type=Path, default=None, help="override processed JSONL path")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    processed_dir = REPO_ROOT / cfg["paths"]["processed_dir"]
    gold_path = args.gold or ANNOTATION_DIR / f"{args.match}.sample.csv"
    processed_path = args.processed or processed_dir / f"{args.match}.messages.sentiment.jsonl"

    eval_match(args.match, gold_path, processed_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
