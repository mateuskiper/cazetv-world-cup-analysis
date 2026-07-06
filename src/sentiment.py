"""Stage 2 — sentiment classification (docs/PROJECT_REFERENCE.md §7 Stage 2).

Reads the cleaned interim chat (``src/data/interim/<match_id>.messages.clean.jsonl``) and writes a
per-message classified stream (``src/data/processed/<match_id>.messages.sentiment.jsonl``), adding
the §6.3 fields ``sentiment_label``, ``sentiment_score`` and ``is_sarcasm``.

Model (D9): **pysentimiento**, whose Portuguese sentiment model is BERTimbau-based. It outputs 3
classes (POS/NEG/NEU); this first pass maps them straight to ``positive``/``negative``/``neutral``
and derives a continuous polarity ``sentiment_score = P(pos) - P(neg) ∈ [-1, 1]``. The 4th class
**Mixed = sentiment incongruence = sarcasm (D10)** is a deferred follow-up, so ``is_sarcasm`` is
always ``False`` here; the label field already permits ``"mixed"`` so no re-migration is needed.

Design notes:
- Classifies ``text_clean`` (Stage-1 normalized text; falls back to ``text_raw`` when empty).
  Emote/emoji tokens (``[EMOTE_*]``/``[EMOJI_*]``) flow through as text — the embedding-based
  emote-polarity fallback is deferred.
- **Dedup-aware inference (respects D8):** each *unique* ``text_clean`` is classified once and the
  result broadcast to every row sharing it (≈91k unique of ≈145k rows in the reference match). All
  rows are still written — repeats are kept, only recomputation is avoided.
- GPU: pysentimiento auto-places the model on CUDA; inference runs under ``torch.inference_mode()``
  with optional fp16, and VRAM is freed afterwards so Stage 3 can load its own model.

CLI (run from the repo root): ``uv run python src/sentiment.py --match <match_id>`` or ``--all``.
Requires the NLP stack: ``uv sync --group nlp``.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

# Allow ``uv run python src/sentiment.py`` (script run, no package) to import sibling modules.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from collect import DEFAULT_CONFIG, REPO_ROOT, load_config  # noqa: E402
from schemas import AuthorType, ChatMessage  # noqa: E402

# pysentimiento POS/NEG/NEU -> §6.3 4-class labels (Mixed deferred; see the module docstring).
_LABEL_MAP = {"POS": "positive", "NEG": "negative", "NEU": "neutral"}

# Sentiment defaults; the `sentiment:` block in config.yaml overrides these.
_DEFAULT_SENTIMENT_CFG = {"task": "sentiment", "lang": "pt", "batch_size": 32, "fp16": True}

# Texts are classified in chunks of this many unique messages to bound peak memory and show
# progress; pysentimiento batches each chunk internally at ``analyzer.batch_size``.
_CHUNK_SIZE = 4096

# Fields the ChatMessage dataclass accepts (so extra/unknown keys in a record are ignored).
_CHATMESSAGE_FIELDS = set(ChatMessage.__dataclass_fields__)


def label_and_score(output: object, probas: dict[str, float]) -> tuple[str, float]:
    """Map a pysentimiento POS/NEG/NEU prediction to a ``(label, score)`` pair.

    ``label`` is the §6.3 class; ``score`` is the continuous polarity ``P(pos) - P(neg)`` clamped
    to ``[-1, 1]``. Pure (no model/torch) so it is unit-testable on its own.
    """
    label = _LABEL_MAP.get(str(output), "neutral")
    score = float(probas.get("POS", 0.0)) - float(probas.get("NEG", 0.0))
    return label, max(-1.0, min(1.0, score))


def _text_for_model(record: dict) -> str:
    """The text a message is classified on: ``text_clean``, falling back to ``text_raw``."""
    text = (record.get("text_clean") or "").strip()
    if not text:
        text = (record.get("text_raw") or "").strip()
    return text


def _coerce(record: dict) -> dict:
    """Keep only known ChatMessage fields and re-type ``author_type`` back to the enum."""
    d = {k: v for k, v in record.items() if k in _CHATMESSAGE_FIELDS}
    d["author_type"] = AuthorType(d["author_type"])
    return d


def load_analyzer(scfg: dict):
    """Create the pysentimiento analyzer, place it on GPU (if available) and set batch size."""
    import torch
    from pysentimiento import create_analyzer

    analyzer = create_analyzer(task=scfg["task"], lang=scfg["lang"])
    analyzer.batch_size = int(scfg.get("batch_size", 32))
    on_gpu = torch.cuda.is_available()
    fp16 = bool(scfg.get("fp16")) and on_gpu
    if fp16:
        try:
            analyzer.model.half()
        except Exception as e:  # pragma: no cover - hardware-dependent
            print(f"[warn] fp16 indisponível ({type(e).__name__}); usando fp32")
            fp16 = False
    device = "cuda" if on_gpu else "cpu"
    print(
        f"[model] pysentimiento {scfg['task']}/{scfg['lang']} em {device} "
        f"(batch={analyzer.batch_size}, fp16={fp16})"
    )
    return analyzer


def classify_texts(analyzer, texts: list[str]) -> list[tuple[str, float]]:
    """Classify a list of texts, returning one ``(label, score)`` per input, in order."""
    import torch

    results: list[tuple[str, float]] = []
    with torch.inference_mode():
        for i in range(0, len(texts), _CHUNK_SIZE):
            chunk = texts[i : i + _CHUNK_SIZE]
            out = analyzer.predict(chunk)
            out = out if isinstance(out, list) else [out]
            results.extend(label_and_score(o.output, o.probas) for o in out)
    return results


def _free_vram() -> None:
    """Release cached CUDA memory so the next stage's model can load (never two in VRAM)."""
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:  # pragma: no cover - torch optional at import time
        pass


def classify_match(match_id: str, interim_dir: Path, processed_dir: Path, analyzer) -> Path:
    """Run Stage-2 sentiment for one match; write the processed JSONL and print a summary."""
    in_path = interim_dir / f"{match_id}.messages.clean.jsonl"
    if not in_path.exists():
        raise FileNotFoundError(
            f"cleaned input não encontrado: {in_path} (rode src/clean.py primeiro)"
        )
    out_path = processed_dir / f"{match_id}.messages.sentiment.jsonl"

    counts: Counter = Counter()
    records: list[dict] = []
    unique_texts: dict[str, None] = {}  # ordered set: dedup while preserving first-seen order
    with open(in_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            counts["read"] += 1
            text = _text_for_model(r)
            r["_model_text"] = text  # transient; dropped by _coerce on write
            if text:
                unique_texts.setdefault(text, None)
            records.append(r)

    texts = list(unique_texts)
    counts["unique_texts"] = len(texts)
    text2pred = dict(zip(texts, classify_texts(analyzer, texts)))

    with open(out_path, "w", encoding="utf-8") as f:
        for r in records:
            text = r.pop("_model_text")
            if text:
                label, score = text2pred[text]
            else:  # pure-emote / stripped-empty message: no textual signal
                label, score = "neutral", 0.0
                counts["empty_text"] += 1
            r["sentiment_label"] = label
            r["sentiment_score"] = score
            r["is_sarcasm"] = False  # Mixed/sarcasm deferred (see module docstring)
            f.write(json.dumps(ChatMessage(**_coerce(r)).to_dict(), ensure_ascii=False) + "\n")
            counts["written"] += 1
            counts[f"label:{label}"] += 1
            counts["score_sum"] += score

    _free_vram()
    _print_summary(match_id, out_path, counts)
    return out_path


def _print_summary(match_id: str, out_path: Path, counts: Counter) -> None:
    written = counts["written"] or 1
    dist = {lab: counts[f"label:{lab}"] for lab in ("positive", "negative", "neutral")}
    total = sum(dist.values()) or 1
    pct = {k: 100 * v / total for k, v in dist.items()}
    mean_polarity = counts["score_sum"] / written
    print(f"\n=== Sentimento {match_id} ===")
    print(f"[read]     {counts['read']} mensagens limpas")
    print(
        f"[classify] {counts['unique_texts']} textos únicos (dedup D8) | "
        f"{counts['empty_text']} vazios -> neutral"
    )
    print(f"[write]    {counts['written']} mensagens -> {out_path.name}")
    print(
        f"           distribuição: pos {dist['positive']} ({pct['positive']:.1f}%) | "
        f"neg {dist['negative']} ({pct['negative']:.1f}%) | "
        f"neu {dist['neutral']} ({pct['neutral']:.1f}%)"
    )
    print(f"           polaridade média: {mean_polarity:+.3f}  (score = P(pos) - P(neg))")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage 2 — classify chat message sentiment (PT).")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--match", help="match_id to classify (from config.yaml)")
    group.add_argument("--all", action="store_true", help="classify every match in config.yaml")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="path to config.yaml")
    parser.add_argument(
        "--batch-size", type=int, default=None, help="override sentiment.batch_size"
    )
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    interim_dir = REPO_ROOT / cfg["paths"]["interim_dir"]
    processed_dir = REPO_ROOT / cfg["paths"]["processed_dir"]
    processed_dir.mkdir(parents=True, exist_ok=True)

    scfg = {**_DEFAULT_SENTIMENT_CFG, **(cfg.get("sentiment") or {})}
    if args.batch_size is not None:
        scfg["batch_size"] = args.batch_size

    matches = cfg.get("matches", [])
    if args.all:
        selected = [m["match_id"] for m in matches]
    else:
        known = [m["match_id"] for m in matches]
        if args.match not in known:
            parser.error(f"match_id {args.match!r} not in config. Known: {', '.join(known)}")
        selected = [args.match]

    analyzer = load_analyzer(scfg)
    for match_id in selected:
        classify_match(match_id, interim_dir, processed_dir, analyzer)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
