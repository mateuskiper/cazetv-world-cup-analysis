"""Stage 2b (optional) — per-message emotion classification, as a SIDECAR artifact.

Refines the report's mood question ("euforia? revolta?") with a trained emotion model instead
of only the window heuristic: pysentimiento ``task="emotion"`` for Portuguese (joy / anger /
sadness / surprise / fear / disgust / others).

Reads the Stage-1 ``src/data/interim/<match_id>.messages.clean.jsonl`` and writes
``src/data/processed/<match_id>.messages.emotion.jsonl`` with only
``match_id / message_id / ts_video_ms / emotion_label / emotion_score`` — a sidecar keyed by
``message_id``, so the Stage-2/3 artifacts (and every downstream stage) are NOT invalidated:
``report.py`` joins it when present and simply skips it when absent.

Caveats (recorded in docs/pipeline/stage-2-sentiment.md):
- No gold-standard validation of the emotion labels yet (unlike sentiment's §9 harness) —
  treat the emotion panel as qualitative.
- Reuses sentiment.py's GPU/dedup machinery: dedup-broadcast per unique ``text_clean`` (D8),
  ``torch.inference_mode()`` + optional fp16, VRAM freed at the end.

CLI (repo root): ``uv run python src/emotion.py --match <match_id>`` or ``--all``.
Requires the NLP stack: ``uv sync --group nlp``.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

# Allow ``uv run python src/emotion.py`` (script run, no package) to import sibling modules.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from collect import DEFAULT_CONFIG, REPO_ROOT, load_config  # noqa: E402
from sentiment import _free_vram, _text_for_model, load_analyzer  # noqa: E402 (same machinery)

# Emotion defaults; the `emotion:` block in config.yaml overrides these.
_DEFAULT_EMOTION_CFG = {"task": "emotion", "lang": "pt", "batch_size": 32, "fp16": True}

_CHUNK_SIZE = 4096  # same bounded-chunk strategy as sentiment.py

# The PT emotion model is GoEmotions-style and MULTI-LABEL: ``.output`` is a *list* of
# fine-grained labels (27 + neutral). The report wants a coarse Ekman-style axis, so the
# primary fine label is grouped via the GoEmotions paper's Ekman mapping; both are persisted
# (``emotion_label`` = group, ``emotion_raw`` = fine label).
_EKMAN_GROUP = {
    "joy": "joy", "amusement": "joy", "excitement": "joy", "love": "joy",
    "admiration": "joy", "approval": "joy", "gratitude": "joy", "optimism": "joy",
    "pride": "joy", "relief": "joy", "caring": "joy", "desire": "joy",
    "anger": "anger", "annoyance": "anger", "disapproval": "anger",
    "sadness": "sadness", "disappointment": "sadness", "grief": "sadness",
    "remorse": "sadness", "embarrassment": "sadness",
    "fear": "fear", "nervousness": "fear",
    "surprise": "surprise", "realization": "surprise", "curiosity": "surprise",
    "confusion": "surprise",
    "disgust": "disgust",
}


def top_emotion(output: object, probas: dict[str, float]) -> tuple[str, float]:
    """Reduce a (possibly multi-label) emotion prediction to ``(primary_label, confidence)``.

    ``output`` may be a single class or a list of classes; the primary is the predicted label
    with the highest probability (falling back to the overall argmax of ``probas``, then
    ``"others"``). Pure — unit-testable without torch.
    """
    labels = output if isinstance(output, (list, tuple)) else [output]
    labels = [str(lb).strip().lower() for lb in labels if str(lb).strip()]
    probas_l = {str(k).strip().lower(): float(v) for k, v in (probas or {}).items()}
    if not labels:
        if not probas_l:
            return "others", 0.0
        labels = [max(probas_l, key=probas_l.get)]
    primary = max(labels, key=lambda lb: probas_l.get(lb, 0.0))
    return primary, probas_l.get(primary, 0.0)


def ekman_group(label: str) -> str:
    """Coarse Ekman-style group for a fine GoEmotions label (``neutral``/unknown → ``others``)."""
    return _EKMAN_GROUP.get(str(label).strip().lower(), "others")


def classify_texts(analyzer, texts: list[str]) -> list[tuple[str, float]]:
    """Classify a list of texts, returning one ``(emotion_label, confidence)`` per input."""
    import torch

    results: list[tuple[str, float]] = []
    with torch.inference_mode():
        for i in range(0, len(texts), _CHUNK_SIZE):
            chunk = texts[i : i + _CHUNK_SIZE]
            out = analyzer.predict(chunk)
            out = out if isinstance(out, list) else [out]
            results.extend(top_emotion(o.output, o.probas) for o in out)
    return results


def classify_match(match_id: str, interim_dir: Path, processed_dir: Path, analyzer) -> Path:
    """Run Stage-2b emotion for one match; write the sidecar JSONL and print a summary."""
    in_path = interim_dir / f"{match_id}.messages.clean.jsonl"
    if not in_path.exists():
        raise FileNotFoundError(
            f"cleaned input não encontrado: {in_path} (rode src/clean.py primeiro)"
        )
    out_path = processed_dir / f"{match_id}.messages.emotion.jsonl"

    counts: Counter = Counter()
    records: list[tuple[str, int | None, str]] = []  # (message_id, ts_video_ms, model_text)
    unique_texts: dict[str, None] = {}  # ordered set (dedup-broadcast, D8)
    with open(in_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            counts["read"] += 1
            text = _text_for_model(r)
            if text:
                unique_texts.setdefault(text, None)
            records.append((r.get("message_id"), r.get("ts_video_ms"), text))

    texts = list(unique_texts)
    counts["unique_texts"] = len(texts)
    text2pred = dict(zip(texts, classify_texts(analyzer, texts)))

    with open(out_path, "w", encoding="utf-8") as f:
        for message_id, ts, text in records:
            if text:
                raw, score = text2pred[text]
            else:  # pure-emote / stripped-empty message: no textual signal
                raw, score = "others", 0.0
                counts["empty_text"] += 1
            group = ekman_group(raw)
            f.write(
                json.dumps(
                    {
                        "match_id": match_id,
                        "message_id": message_id,
                        "ts_video_ms": ts,
                        "emotion_label": group,
                        "emotion_raw": raw,
                        "emotion_score": score,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            counts["written"] += 1
            counts[f"label:{group}"] += 1

    _free_vram()
    _print_summary(match_id, out_path, counts)
    return out_path


def _print_summary(match_id: str, out_path: Path, counts: Counter) -> None:
    dist = sorted(
        ((k.split(":", 1)[1], v) for k, v in counts.items() if k.startswith("label:")),
        key=lambda kv: -kv[1],
    )
    print(f"\n=== Emoções {match_id} (Stage 2b, sidecar) ===")
    print(f"[read]     {counts['read']} mensagens limpas")
    print(
        f"[classify] {counts['unique_texts']} textos únicos (dedup D8) | "
        f"{counts['empty_text']} vazios -> others"
    )
    print(f"[write]    {counts['written']} linhas -> {out_path.name}")
    print("           distribuição: " + " | ".join(f"{k} {v}" for k, v in dist))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Stage 2b — per-message emotion sidecar (pysentimiento PT)."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--match", help="match_id to classify (from config.yaml)")
    group.add_argument("--all", action="store_true", help="classify every match in config.yaml")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="path to config.yaml")
    parser.add_argument("--batch-size", type=int, default=None, help="override emotion.batch_size")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    interim_dir = REPO_ROOT / cfg["paths"]["interim_dir"]
    processed_dir = REPO_ROOT / cfg["paths"]["processed_dir"]
    processed_dir.mkdir(parents=True, exist_ok=True)

    ecfg = {**_DEFAULT_EMOTION_CFG, **(cfg.get("emotion") or {})}
    if args.batch_size is not None:
        ecfg["batch_size"] = args.batch_size

    matches = cfg.get("matches", [])
    known = [m["match_id"] for m in matches]
    if args.all:
        selected = known
    else:
        if args.match not in known:
            parser.error(f"match_id {args.match!r} not in config. Known: {', '.join(known)}")
        selected = [args.match]

    try:
        analyzer = load_analyzer(ecfg)
    except Exception as e:
        raise SystemExit(
            f"não foi possível carregar o modelo de emoções pt do pysentimiento "
            f"({type(e).__name__}: {e}) — confira `uv sync --group nlp` e o suporte a "
            f"task='emotion'/lang='pt' na sua versão do pysentimiento."
        ) from e
    for match_id in selected:
        classify_match(match_id, interim_dir, processed_dir, analyzer)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
