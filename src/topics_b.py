"""Stage 3 — Track B: grouped topics + entity assignment (docs/PROJECT_REFERENCE.md §7 Stage 3,
§8.3; decision D12).

Reads the Stage-2 classified chat (``src/data/processed/<match_id>.messages.sentiment.jsonl``) and
answers the two questions Track A (n-grams) **cannot**:

1. **Semantic grouping** — BERTopic over Portuguese sentence embeddings collapses "juiz ladrão" /
   "o VAR é uma vergonha" / "roubo escancarado" into one *referee-complaints* topic (a ``topic_id``
   per message; ``-1`` = outlier).
2. **Aspect-based (target-directed) sentiment** — spaCy PT NER + a nickname lexicon
   (``src/resources/entities/entities.json``) bind each message's mood to a specific entity
   (``target_entity``), powering the §8.3 "who gets blamed?" metric (polarity + share-of-voice per
   entity — usually the referee). n-grams can show "vini" and "péssimo" are both frequent but not
   that they referred to each other.

Plus a lightweight **on-topic / off-topic** flag (``on_topic``) feeding the §8.5 ratio. Together
these fill the three §6.3 fields reserved but never populated by earlier stages.

Outputs (all under ``processed_dir``; re-runnable, gitignored):
- ``<match_id>.messages.topics.jsonl`` — the §6.3 per-message record extended with
  ``target_entity``/``topic_id``/``on_topic``.
- ``<match_id>.topics.parquet`` — the BERTopic topic table (id, size, name, keywords) so the
  integer ``topic_id`` is interpretable.
- ``<match_id>.entity_sentiment.parquet`` — the §8.3 per-entity aggregate (polarity + share of
  voice + label counts).
- ``<match_id>.embeddings.npy`` — persisted unique-text embeddings (recompute-skip cache).

Design notes:
- **Dedup-aware (respects D8):** each *unique* ``text_clean`` is embedded / NER'd once and the
  topic + entity broadcast to every row sharing it (like ``sentiment.py``). All rows are still
  written; the per-entity aggregate counts every row (keep-repeats = the §8.3 share-of-voice /
  intensity view).
- **6 GB VRAM ceiling:** models load *inside* the heavy functions and run **sequentially** — the
  embedder/BERTopic, then ``_free_vram()``, then spaCy NER — so two large models are never resident
  at once (this is why models are not hoisted to ``main`` the way ``sentiment.py`` does). Embeddings
  use a bounded ``batch_size``, ``convert_to_numpy=True``, and are persisted.

CLI (run from the repo root): ``uv run python src/topics_b.py --match <match_id>`` or ``--all``.
Requires the NLP stack (``uv sync --group nlp``) **and** the spaCy PT model
(``uv run python -m spacy download pt_core_news_lg``).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

# Allow ``uv run python src/topics_b.py`` (script run, no package) to import sibling modules.
sys.path.insert(0, str(Path(__file__).resolve().parent))
import topics  # noqa: E402  # reuse the pt-BR stopword loader (pure; no sklearn at import)
from collect import DEFAULT_CONFIG, REPO_ROOT, load_config  # noqa: E402
from schemas import AuthorType, ChatMessage  # noqa: E402

RESOURCES_DIR = Path(__file__).resolve().parent / "resources" / "entities"

# Track B defaults; the `topics_b:` block in config.yaml overrides these.
_DEFAULT_TOPICS_B_CFG = {
    "embedding_model": "paraphrase-multilingual-MiniLM-L12-v2",
    "batch_size": 64,
    "min_topic_size": 50,
    "persist_embeddings": True,
    "entity_lexicon": "entities.json",
    "ner_batch_size": 256,
    "min_entity_report": 50,  # min message count for an entity to appear in the printed summary
    "fp16": True,
}

# NER labels that name a sentiment target (persons, orgs, places = teams/clubs/nations).
_NER_ENTITY_LABELS = {"PER", "ORG", "LOC"}
# Real football names/teams are 1–2 tokens; longer spaCy spans on informal chat are almost always
# mis-tagged phrases ("canal de bosta"), so cap NER-fallback entities at this many tokens.
_MAX_NER_TOKENS = 2
# Stage-1 bracket tokens ([LAUGH]/[EMOJI_*]/[EMOTE_*]) live in text_clean and NER mis-tags them as
# entities. Real names never contain brackets/underscores, so reject those surfaces.
_NER_JUNK_RE = re.compile(r"[\[\]_]|^(?:LAUGH|EMOJI|EMOTE)", re.IGNORECASE)


def _is_ner_surface(surface: str) -> bool:
    """True if an NER span is a plausible entity name (not a Stage-1 bracket token / junk).

    Rejects empty spans, anything with brackets/underscores, and the laughter/emoji/emote tokens.
    Pure — unit-tested without spaCy.
    """
    surface = surface.strip()
    if not surface:
        return False
    return _NER_JUNK_RE.search(surface) is None

# When a message co-mentions several lexicon entities, the target is the highest-priority type
# (ties broken by first occurrence). Referee first: the §8.3 "who gets blamed?" headline metric.
_ENTITY_TYPE_PRIORITY = ["referee", "player", "coach", "team", "caster"]
_PRIORITY_INDEX = {t: i for i, t in enumerate(_ENTITY_TYPE_PRIORITY)}

# Longest alias (in whitespace tokens) to scan for; keep in sync with entities.json.
_MAX_ALIAS_TOKENS = 3
_STRIP_CHARS = ".,!?;:()\"'-…"

# Fields the ChatMessage dataclass accepts (so extra/unknown keys in a record are ignored).
_CHATMESSAGE_FIELDS = set(ChatMessage.__dataclass_fields__)

_TOPIC_COLUMNS = ["topic_id", "count", "name", "keywords"]
_ENTITY_COLUMNS = [
    "target_entity",
    "entity_type",
    "n_messages",
    "share_pct",
    "mean_sentiment_score",
    "n_positive",
    "n_negative",
    "n_neutral",
]


# --------------------------------------------------------------------------------------
# Resources / pure helpers (no torch / spaCy — unit-tested without the nlp group)
# --------------------------------------------------------------------------------------
def _norm_tokens(text: str) -> list[str]:
    """Lowercase, split on whitespace, and strip edge punctuation (drops empties).

    Matches the normalization the lexicon aliases are indexed with, so ``match_lexicon_entities``
    compares like with like.
    """
    out: list[str] = []
    for tok in text.split():
        core = tok.strip(_STRIP_CHARS).lower()
        if core:
            out.append(core)
    return out


def load_entity_lexicon(
    path: Path | None = None,
) -> tuple[list[dict], dict[str, dict]]:
    """Load the nickname/entity lexicon; return ``(entities, alias_index)``.

    ``entities`` is the list of entity records (``canonical``/``type``/``team``/``aliases``);
    ``alias_index`` maps a normalized alias string (lowercased, punctuation-stripped, single-spaced)
    to its entity record, for fast n-gram lookup. Optional-path-with-default signature so tests can
    inject a fixture (mirrors ``topics.load_stopwords``).
    """
    path = path or (RESOURCES_DIR / "entities.json")
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    entities = data.get("entities", [])
    alias_index: dict[str, dict] = {}
    for ent in entities:
        for alias in ent.get("aliases", []):
            key = " ".join(_norm_tokens(alias))
            if key:
                alias_index.setdefault(key, ent)
    return entities, alias_index


def match_lexicon_entities(text: str, alias_index: dict[str, dict]) -> list[dict]:
    """Return the lexicon entities mentioned in ``text``, in first-occurrence order (deduped).

    Scans token n-grams up to ``_MAX_ALIAS_TOKENS`` so multiword nicknames ("vini jr",
    "verde e amarela") match. Pure — no spaCy — so it is unit-testable on its own.
    """
    tokens = _norm_tokens(text)
    hits: list[dict] = []
    seen: set[int] = set()  # id() of already-added entity records
    for i in range(len(tokens)):
        for n in range(_MAX_ALIAS_TOKENS, 0, -1):  # prefer the longest alias at this position
            if i + n > len(tokens):
                continue
            key = " ".join(tokens[i : i + n])
            ent = alias_index.get(key)
            if ent is not None and id(ent) not in seen:
                hits.append(ent)
                seen.add(id(ent))
                break  # don't also match the shorter sub-grams at this position
    return hits


def select_target_entity(
    lexicon_hits: list[dict], ner_hits: list[str]
) -> str | None:
    """Pick the single ``target_entity`` for a message (heuristic).

    Prefers a lexicon canonical (highest ``_ENTITY_TYPE_PRIORITY`` type; ties → first occurrence),
    since those are curated and disambiguated. Falls back to the first NER surface form (a player
    the lexicon doesn't list), else ``None``. Pure — unit-tested without models.
    """
    if lexicon_hits:
        best = min(
            enumerate(lexicon_hits),
            key=lambda iv: (_PRIORITY_INDEX.get(iv[1].get("type", ""), len(_PRIORITY_INDEX)), iv[0]),
        )[1]
        return best.get("canonical")
    for surface in ner_hits:
        surface = surface.strip()
        if surface:
            return surface
    return None


def is_on_topic(topic_id: int | None, target_entity: str | None) -> bool:
    """Lightweight on-/off-topic proxy (§8.5): a message is on-topic if BERTopic gave it a real
    cluster (not the ``-1`` outlier / no cluster) **or** it names a known entity. Coarse by design —
    a heuristic layer, not a trained classifier.
    """
    if topic_id is not None and topic_id != -1:
        return True
    return target_entity is not None


def aggregate_entity_sentiment(
    rows: list[dict], type_by_entity: dict[str, str] | None = None
) -> list[dict]:
    """Aggregate per-entity sentiment for the §8.3 metric (keep-repeats / D8 intensity view).

    ``rows`` are ``{"target_entity", "sentiment_score", "sentiment_label"}`` dicts (one per message
    row, repeats included). Returns one record per entity: message count (share of voice),
    ``share_pct`` over all *assigned* rows, mean polarity, and per-class counts. Sorted by count
    desc then entity name. Pure — unit-testable without pandas.
    """
    type_by_entity = type_by_entity or {}
    n_by: Counter = Counter()
    score_by: defaultdict = defaultdict(float)
    label_by: defaultdict = defaultdict(Counter)
    for r in rows:
        ent = r.get("target_entity")
        if not ent:
            continue
        n_by[ent] += 1
        score_by[ent] += float(r.get("sentiment_score") or 0.0)
        label_by[ent][r.get("sentiment_label")] += 1
    total_assigned = sum(n_by.values()) or 1
    out: list[dict] = []
    for ent, n in n_by.items():
        labels = label_by[ent]
        out.append(
            {
                "target_entity": ent,
                "entity_type": type_by_entity.get(ent, "other"),
                "n_messages": n,
                "share_pct": 100.0 * n / total_assigned,
                "mean_sentiment_score": score_by[ent] / n,
                "n_positive": labels.get("positive", 0),
                "n_negative": labels.get("negative", 0),
                "n_neutral": labels.get("neutral", 0),
            }
        )
    out.sort(key=lambda d: (-d["n_messages"], d["target_entity"]))
    return out


def _text_for_model(record: dict) -> str:
    """The text a message is analyzed on: ``text_clean``, falling back to ``text_raw``."""
    text = (record.get("text_clean") or "").strip()
    if not text:
        text = (record.get("text_raw") or "").strip()
    return text


def _coerce(record: dict) -> dict:
    """Keep only known ChatMessage fields and re-type ``author_type`` back to the enum."""
    d = {k: v for k, v in record.items() if k in _CHATMESSAGE_FIELDS}
    d["author_type"] = AuthorType(d["author_type"])
    return d


def _free_vram() -> None:
    """Release cached CUDA memory so the next model can load (never two large models in VRAM)."""
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:  # pragma: no cover - torch optional at import time
        pass


# --------------------------------------------------------------------------------------
# Heavy stages (lazy imports inside; each loads + frees its own model)
# --------------------------------------------------------------------------------------
def _load_or_compute_embeddings(embedder, texts: list[str], emb_path: Path, tbcfg: dict):
    """Return unique-text embeddings, reusing the persisted ``.npy`` when its row count matches.

    Raw data is immutable and Stages 0–2 are deterministic, so the unique-text set (and its order)
    is stable across runs — a row-count match is a safe cache hit. Recomputes otherwise.
    """
    import numpy as np
    import torch

    persist = bool(tbcfg.get("persist_embeddings", True))
    if persist and emb_path.exists():
        cached = np.load(emb_path)
        if cached.shape[0] == len(texts):
            print(f"[topics]  embeddings em cache reutilizadas ({cached.shape}) <- {emb_path.name}")
            return cached
        print(f"[topics]  cache {emb_path.name} desatualizado ({cached.shape[0]} != {len(texts)}); recomputando")

    with torch.inference_mode():
        embeddings = embedder.encode(
            texts,
            batch_size=int(tbcfg.get("batch_size", 64)),
            convert_to_numpy=True,
            show_progress_bar=True,
        )
    embeddings = embeddings.astype(np.float32)
    if persist:
        np.save(emb_path, embeddings)
        print(f"[topics]  embeddings persistidas ({embeddings.shape}) -> {emb_path.name}")
    return embeddings


def assign_topics(
    texts: list[str], tbcfg: dict, emb_path: Path, stopwords: list[str]
) -> tuple[dict[str, int], "object"]:
    """Embed the unique texts and cluster them with BERTopic.

    Returns ``(text -> topic_id, topic_info_df)``. The embedder is freed before returning so its
    VRAM is available to the NER stage.
    """
    import torch
    from bertopic import BERTopic
    from sentence_transformers import SentenceTransformer
    from sklearn.feature_extraction.text import CountVectorizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    fp16 = bool(tbcfg.get("fp16")) and device == "cuda"
    model_name = tbcfg["embedding_model"]
    print(f"[topics]  SentenceTransformer {model_name} em {device} (fp16={fp16})")
    embedder = SentenceTransformer(model_name, device=device)
    if fp16:
        try:
            embedder = embedder.half()
        except Exception as e:  # pragma: no cover - hardware-dependent
            print(f"[warn] fp16 indisponível ({type(e).__name__}); usando fp32")

    embeddings = _load_or_compute_embeddings(embedder, texts, emb_path, tbcfg)

    # c-TF-IDF topic representation over pt-BR words (stopwords removed so labels are meaningful).
    vectorizer = CountVectorizer(stop_words=stopwords)
    topic_model = BERTopic(
        embedding_model=embedder,
        vectorizer_model=vectorizer,
        min_topic_size=int(tbcfg.get("min_topic_size", 50)),
        calculate_probabilities=False,
        verbose=False,
    )
    topic_ids, _ = topic_model.fit_transform(texts, embeddings)
    text2topic = {t: int(tid) for t, tid in zip(texts, topic_ids)}
    topic_info = topic_model.get_topic_info()

    del embedder, topic_model, embeddings
    _free_vram()
    return text2topic, topic_info


def extract_entities(
    texts: list[str], alias_index: dict[str, dict], tbcfg: dict
) -> dict[str, str | None]:
    """Resolve each unique text's ``target_entity`` via spaCy PT NER + the nickname lexicon.

    Returns ``text -> canonical entity | None``. spaCy is run with only the tok2vec+NER pipes to
    keep it fast; the model is freed on return.
    """
    import spacy

    try:
        spacy.prefer_gpu()  # no-op / returns False on CPU-only hosts
    except Exception:  # pragma: no cover - GPU optional
        pass
    try:
        nlp = spacy.load("pt_core_news_lg")
    except OSError as e:
        raise SystemExit(
            "modelo spaCy pt_core_news_lg não encontrado — rode: "
            "uv run python -m spacy download pt_core_news_lg"
        ) from e
    # Keep only the pipes NER needs (tok2vec feeds ner); drop parser/lemmatizer/etc. for speed.
    keep = [name for name in ("tok2vec", "transformer", "ner") if nlp.has_pipe(name)]
    try:
        nlp.select_pipes(enable=keep)
    except Exception:  # pragma: no cover - pipeline-name dependent
        pass

    batch_size = int(tbcfg.get("ner_batch_size", 256))
    text2entity: dict[str, str | None] = {}
    for text, doc in zip(texts, nlp.pipe(texts, batch_size=batch_size)):
        ner_hits = [
            ent.text.strip()
            for ent in doc.ents
            if ent.label_ in _NER_ENTITY_LABELS
            and 1 <= len(ent.text.split()) <= _MAX_NER_TOKENS
            and _is_ner_surface(ent.text)
        ]
        lex_hits = match_lexicon_entities(text, alias_index)
        text2entity[text] = select_target_entity(lex_hits, ner_hits)

    del nlp
    _free_vram()
    return text2entity


# --------------------------------------------------------------------------------------
# Per-match run
# --------------------------------------------------------------------------------------
def run_match(match_id: str, processed_dir: Path, tbcfg: dict) -> tuple[Path, Path, Path]:
    """Run Stage-3 Track B for one match; write the 3 artifacts + embedding cache, print a summary.

    Returns ``(messages_jsonl, topics_parquet, entity_parquet)``.
    """
    import pandas as pd

    in_path = processed_dir / f"{match_id}.messages.sentiment.jsonl"
    if not in_path.exists():
        raise FileNotFoundError(
            f"classified input não encontrado: {in_path} (rode src/sentiment.py primeiro)"
        )
    out_jsonl = processed_dir / f"{match_id}.messages.topics.jsonl"
    out_topics = processed_dir / f"{match_id}.topics.parquet"
    out_entities = processed_dir / f"{match_id}.entity_sentiment.parquet"
    emb_path = processed_dir / f"{match_id}.embeddings.npy"

    counts: Counter = Counter()
    records: list[dict] = []
    unique_texts: dict[str, None] = {}  # ordered set: dedup preserving first-seen order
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
    if not texts:
        raise SystemExit(f"nenhum texto analisável em {in_path.name} — verifique o Stage 1/2.")

    entities, alias_index = load_entity_lexicon(
        RESOURCES_DIR / tbcfg.get("entity_lexicon", "entities.json")
    )
    type_by_entity = {e["canonical"]: e["type"] for e in entities}

    # Heavy stages run sequentially so only one large model is in VRAM at a time (see module doc).
    stopwords = sorted(topics.load_stopwords())
    text2topic, topic_info = assign_topics(texts, tbcfg, emb_path, stopwords)
    text2entity = extract_entities(texts, alias_index, tbcfg)

    agg_rows: list[dict] = []  # per-message (target, score, label) for the §8.3 aggregate
    with open(out_jsonl, "w", encoding="utf-8") as f:
        for r in records:
            text = r.pop("_model_text")
            topic_id = text2topic.get(text) if text else None
            target = text2entity.get(text) if text else None
            r["topic_id"] = topic_id
            r["target_entity"] = target
            r["on_topic"] = is_on_topic(topic_id, target)
            f.write(json.dumps(ChatMessage(**_coerce(r)).to_dict(), ensure_ascii=False) + "\n")
            counts["written"] += 1
            if r["on_topic"]:
                counts["on_topic"] += 1
            if target:
                counts["has_entity"] += 1
                agg_rows.append(
                    {
                        "target_entity": target,
                        "sentiment_score": r.get("sentiment_score"),
                        "sentiment_label": r.get("sentiment_label"),
                    }
                )

    # Topic table: make the integer topic_id interpretable (size + name + keywords).
    topic_df = _topic_info_to_df(topic_info)
    topic_df.to_parquet(out_topics, index=False)

    # The full aggregate (every entity, incl. rare NER hits) is written; downstream thresholds on
    # n_messages. The printed highlight uses a count floor so it names real blame targets, not noise.
    entity_records = aggregate_entity_sentiment(agg_rows, type_by_entity)
    pd.DataFrame(entity_records, columns=_ENTITY_COLUMNS).to_parquet(out_entities, index=False)

    _print_summary(
        match_id, out_jsonl, out_topics, out_entities, counts, topic_df, entity_records,
        min_report=int(tbcfg.get("min_entity_report", 50)),
    )
    return out_jsonl, out_topics, out_entities


def _topic_info_to_df(topic_info) -> "object":
    """Normalize BERTopic ``get_topic_info()`` to the ``_TOPIC_COLUMNS`` schema."""
    import pandas as pd

    df = topic_info.rename(columns={"Topic": "topic_id", "Count": "count", "Name": "name"})
    if "Representation" in df.columns:
        df["keywords"] = df["Representation"].apply(
            lambda kws: ", ".join(kws) if isinstance(kws, (list, tuple)) else str(kws)
        )
    else:  # older/newer BERTopic without Representation
        df["keywords"] = ""
    return df[_TOPIC_COLUMNS].copy()


def _print_summary(
    match_id, out_jsonl, out_topics, out_entities, counts, topic_df, entity_records, min_report=50
) -> None:
    written = counts["written"] or 1
    n_topics = int((topic_df["topic_id"] != -1).sum())
    outlier = topic_df.loc[topic_df["topic_id"] == -1, "count"]
    n_outlier = int(outlier.iloc[0]) if len(outlier) else 0
    # Count floor so the "most criticized" highlight names real blame targets, not rare NER noise.
    reportable = [d for d in entity_records if d["n_messages"] >= min_report]
    top_blamed = sorted(
        reportable, key=lambda d: (d["mean_sentiment_score"], -d["n_messages"])
    )[:3]
    print(f"\n=== Track B / tópicos+entidades {match_id} ===")
    print(f"[read]     {counts['read']} mensagens classificadas ({counts['unique_texts']} únicas)")
    print(f"[topics]   {n_topics} tópicos (+ {n_outlier} outliers/-1) -> {out_topics.name}")
    print(
        f"[entities] {counts['has_entity']} msgs com entidade "
        f"({100 * counts['has_entity'] / written:.1f}%) em {len(entity_records)} entidades"
    )
    if top_blamed:
        blamed = ", ".join(
            f"{d['target_entity']} ({d['mean_sentiment_score']:+.2f}, n={d['n_messages']})"
            for d in top_blamed
        )
        print(f"           mais criticadas (n>={min_report}): {blamed}")
    print(
        f"[on-topic] {counts['on_topic']}/{written} on-topic "
        f"({100 * counts['on_topic'] / written:.1f}%)"
    )
    print(f"[write]    {out_jsonl.name} + {out_topics.name} + {out_entities.name}")


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Stage 3 Track B — grouped topics (BERTopic) + entity sentiment (NER) (PT)."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--match", help="match_id to process (from config.yaml)")
    group.add_argument("--all", action="store_true", help="process every match in config.yaml")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="path to config.yaml")
    parser.add_argument(
        "--min-topic-size", type=int, default=None, help="override topics_b.min_topic_size"
    )
    parser.add_argument("--batch-size", type=int, default=None, help="override topics_b.batch_size")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    processed_dir = REPO_ROOT / cfg["paths"]["processed_dir"]
    processed_dir.mkdir(parents=True, exist_ok=True)

    tbcfg = {**_DEFAULT_TOPICS_B_CFG, **(cfg.get("topics_b") or {})}
    if args.min_topic_size is not None:
        tbcfg["min_topic_size"] = args.min_topic_size
    if args.batch_size is not None:
        tbcfg["batch_size"] = args.batch_size

    matches = cfg.get("matches", [])
    if args.all:
        selected = [m["match_id"] for m in matches]
    else:
        known = [m["match_id"] for m in matches]
        if args.match not in known:
            parser.error(f"match_id {args.match!r} not in config. Known: {', '.join(known)}")
        selected = [args.match]

    for match_id in selected:
        run_match(match_id, processed_dir, tbcfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
