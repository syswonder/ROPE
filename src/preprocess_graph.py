"""Build the sentence-level implicit relation index used by ROPE.

Paper correspondence: subsection "Offline Corpus-Side Relation Organization",
paragraph "Sentence as Relation Carrier: Sentence-Level Implicit Relation
Graph", Eq. `eq:implicit-relation-index`; and subsection "Question-Side
Relation Organization", paragraph "Question as Relation: Question Relations
and Virtual Connections", Eq. `eq:question-entity-interface`.
"""

import argparse
import hashlib
import json
import re
import sys
import warnings
from collections import Counter, defaultdict
from pathlib import Path

from tqdm import tqdm


warnings.filterwarnings(
    "ignore",
    message=r"`torch\.cuda\.amp\.autocast\(args\.\.\.\)` is deprecated.*",
    category=FutureWarning,
    module=r"thinc\.shims\.pytorch",
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.corpus_transform import CORPUS_TRANSFORM_MODES, load_or_transform_corpus
from src.datasets import get_dataset_adapter
from src.passage_rewriter import read_json


DEFAULT_SPACY_MODEL = "en_core_web_trf"
SKIP_ENTITY_LABELS = {"ORDINAL", "CARDINAL"}


def load_corpus(dataset_name, dataset_dir="dataset", corpus_path=None):
    corpus_path = Path(corpus_path) if corpus_path else Path(dataset_dir) / f"{dataset_name}_corpus.json"
    if not corpus_path.exists():
        raise FileNotFoundError(f"Corpus file not found: {corpus_path}")

    with corpus_path.open("r", encoding="utf-8") as f:
        corpus = json.load(f)

    passages = []
    for passage_idx, item in enumerate(corpus):
        if isinstance(item, str):
            text = re.sub(r"^\s*\d+\s*:\s*", "", item).strip()
            passages.append(
                {
                    "passage_id": str(passage_idx),
                    "title": f"Medical passage {passage_idx}",
                    "text": text,
                    "title_is_synthetic": True,
                }
            )
            continue
        if not isinstance(item, dict) or "title" not in item or "text" not in item:
            raise ValueError(
                f"{corpus_path} must be a list of objects with title and text "
                "fields or a list of text strings"
            )
        passages.append(
            {
                "passage_id": str(item.get("passage_id", passage_idx)),
                "title": item["title"],
                "text": item["text"],
                "title_is_synthetic": bool(item.get("title_is_synthetic", False)),
            }
        )
    return passages


def corpus_fingerprint(passages):
    digest = hashlib.sha256()
    for passage in passages:
        digest.update(passage["passage_id"].encode("utf-8"))
        digest.update(b"\0")
        digest.update(passage["title"].encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(bool(passage.get("title_is_synthetic", False))).encode("utf-8"))
        digest.update(b"\0")
        digest.update(passage["text"].encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()


def question_fingerprint(questions):
    digest = hashlib.sha256()
    for question in questions:
        digest.update(str(question.get("sample_index", "")).encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(question.get("id", "")).encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(question.get("question", "")).encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()


def cache_paths(dataset_name, spacy_model=DEFAULT_SPACY_MODEL, cache_dir="cache", corpus_tag="raw"):
    if corpus_tag == "raw":
        root = Path(cache_dir) / dataset_name / spacy_model
    else:
        root = Path(cache_dir) / dataset_name / corpus_tag / spacy_model
    return {
        "root": root,
        "metadata": root / "metadata.json",
        "sentences": root / "sentence_records.json",
        "entities": root / "passage_entities.json",
        "entity_frequencies": root / "entity_frequencies.json",
        "question_entities": root / "question_entities.json",
    }


def safe_cache_key(value):
    return str(value).replace("/", "__").replace("\\", "__").replace(":", "_")


def load_cached_preprocessing(
    dataset_name,
    fingerprint,
    spacy_model=DEFAULT_SPACY_MODEL,
    cache_dir="cache",
    corpus_tag="raw",
    normalize_spacy_entities=True,
):
    paths = cache_paths(dataset_name, spacy_model, cache_dir, corpus_tag)
    required = ["metadata", "sentences", "entities", "entity_frequencies"]
    if not all(paths[name].exists() for name in required):
        return None

    with paths["metadata"].open("r", encoding="utf-8") as f:
        metadata = json.load(f)
    if metadata.get("corpus_fingerprint") != fingerprint:
        return None
    if metadata.get("normalize_spacy_entities", True) != normalize_spacy_entities:
        return None

    sentence_records = read_json(paths["sentences"])
    if any("title_entities" not in record for record in sentence_records):
        nlp = load_spacy_model(spacy_model)
        title_entities_by_title = extract_title_entities(
            sorted(
                {
                    record["passage_title"]
                    for record in sentence_records
                    if not record.get("title_is_synthetic")
                }
            ),
            nlp,
            batch_size=32,
            normalize_spacy_entities=normalize_spacy_entities,
        )
        for record in sentence_records:
            record["title_entities"] = title_entities_by_title.get(
                record["passage_title"],
                [],
            )
        write_json(paths["sentences"], sentence_records)
    entity_frequencies = ensure_entity_frequencies_cache(paths, sentence_records)

    return {
        "metadata": metadata,
        "sentence_records": sentence_records,
        "passage_entities": read_json(paths["entities"]),
        "entity_frequencies": entity_frequencies,
        "cache_root": str(paths["root"]),
    }


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def ensure_entity_frequencies_cache(paths, sentence_records):
    if paths["entity_frequencies"].exists():
        return read_json(paths["entity_frequencies"])
    entity_frequencies = build_entity_frequencies(sentence_records)
    write_json(paths["entity_frequencies"], entity_frequencies)
    return entity_frequencies


def load_cached_question_entities(
    dataset_name,
    questions,
    spacy_model=DEFAULT_SPACY_MODEL,
    cache_dir="cache",
    corpus_tag="raw",
    normalize_spacy_entities=True,
):
    paths = cache_paths(dataset_name, spacy_model, cache_dir, corpus_tag)
    if not paths["question_entities"].exists():
        return None
    payload = read_json(paths["question_entities"])
    metadata = payload.get("metadata", {})
    if metadata.get("question_fingerprint") != question_fingerprint(questions):
        return None
    if metadata.get("normalize_spacy_entities", True) != normalize_spacy_entities:
        return None
    return payload.get("question_entities", {})


def save_question_entities(
    dataset_name,
    questions,
    spacy_model,
    cache_dir,
    question_entities,
    corpus_tag="raw",
    normalize_spacy_entities=True,
):
    paths = cache_paths(dataset_name, spacy_model, cache_dir, corpus_tag)
    metadata = {
        "dataset_name": dataset_name,
        "spacy_model": spacy_model,
        "corpus_tag": corpus_tag,
        "question_fingerprint": question_fingerprint(questions),
        "question_count": len(questions),
        "normalize_spacy_entities": normalize_spacy_entities,
    }
    write_json(
        paths["question_entities"],
        {
            "metadata": metadata,
            "question_entities": question_entities,
        },
    )
    return metadata


def load_or_build_question_entities(
    dataset_name,
    questions,
    spacy_model=DEFAULT_SPACY_MODEL,
    cache_dir="cache",
    corpus_tag="raw",
    batch_size=32,
    force=False,
    normalize_spacy_entities=True,
):
    if not force:
        cached = load_cached_question_entities(
            dataset_name,
            questions,
            spacy_model=spacy_model,
            cache_dir=cache_dir,
            corpus_tag=corpus_tag,
            normalize_spacy_entities=normalize_spacy_entities,
        )
        if cached is not None:
            return cached

    nlp = load_spacy_model(spacy_model)
    question_entities = extract_question_entities(
        questions,
        nlp,
        batch_size=batch_size,
        normalize_spacy_entities=normalize_spacy_entities,
    )
    save_question_entities(
        dataset_name,
        questions,
        spacy_model,
        cache_dir,
        question_entities,
        corpus_tag=corpus_tag,
        normalize_spacy_entities=normalize_spacy_entities,
    )
    return question_entities


def load_spacy_model(spacy_model=DEFAULT_SPACY_MODEL):
    import spacy

    try:
        return spacy.load(spacy_model)
    except OSError as exc:
        raise RuntimeError(
            f"spaCy model '{spacy_model}' is not installed in this environment. "
            f"Install it in the LinearRAG environment, then rerun with that Python."
        ) from exc


def normalize_entity(entity_text, normalize=True):
    """Apply the paper's deterministic name normalization nu(.) to a mention.

    Paper correspondence: paragraph "Sentence as Relation Carrier:
    Sentence-Level Implicit Relation Graph", immediately after
    Eq. `eq:implicit-relation-index`.
    """
    entity_text = " ".join(entity_text.split())
    if not normalize:
        return entity_text
    entity_text = re.sub(r"^(?:the|a|an)\s+", "", entity_text, flags=re.IGNORECASE)
    return re.sub(r"(?:'s|’s)\b", "", entity_text)


def unique_in_order(values):
    seen = set()
    result = []
    for value in values:
        if value not in seen:
            seen.add(value)
            result.append(value)
    return result


def extract_sentence_records(passages, nlp, batch_size=32, normalize_spacy_entities=True):
    """Materialize one implicit-relation record per sentence.

    Each record preserves the full sentence relation carrier, passage title,
    sentence entities, and title NER entities. ORDINAL and CARDINAL mentions
    are excluded before nu(.) normalization and stable de-duplication.

    Paper correspondence: paragraph "Sentence as Relation Carrier:
    Sentence-Level Implicit Relation Graph", Eq.
    `eq:implicit-relation-index`.
    """
    texts = [passage["text"] for passage in passages]
    records = []
    passage_entities = {}
    title_entities_by_title = extract_title_entities(
        [
            passage["title"]
            for passage in passages
            if not passage.get("title_is_synthetic")
        ],
        nlp,
        batch_size=batch_size,
        normalize_spacy_entities=normalize_spacy_entities,
    )

    docs = nlp.pipe(texts, batch_size=batch_size)
    for passage, doc in tqdm(
        zip(passages, docs), total=len(passages), desc="spaCy preprocessing"
    ):
        sentence_entities = defaultdict(list)
        sentence_offsets = {}

        for sent_idx, sent in enumerate(doc.sents):
            sentence_offsets[(sent.start_char, sent.end_char)] = sent_idx

        for ent in doc.ents:
            if ent.label_ in SKIP_ENTITY_LABELS:
                continue
            entity = normalize_entity(ent.text, normalize=normalize_spacy_entities)
            if not entity:
                continue
            sent = ent.sent
            sent_idx = sentence_offsets.get((sent.start_char, sent.end_char))
            if sent_idx is None:
                continue
            sentence_entities[sent_idx].append(entity)

        passage_entity_values = []
        for sent_idx, sent in enumerate(doc.sents):
            entities = unique_in_order(sentence_entities.get(sent_idx, []))
            passage_entity_values.extend(entities)
            records.append(
                {
                    "sentence_id": f"{passage['passage_id']}:{sent_idx}",
                    "passage_id": passage["passage_id"],
                    "passage_title": passage["title"],
                    "title_is_synthetic": bool(
                        passage.get("title_is_synthetic", False)
                    ),
                    "sentence_index": sent_idx,
                    "text": sent.text.strip(),
                    "entities": entities,
                    "title_entities": title_entities_by_title.get(
                        passage["title"],
                        [],
                    ),
                }
            )

        passage_entities[passage["passage_id"]] = unique_in_order(passage_entity_values)

    return records, passage_entities


def extract_title_entities(titles, nlp, batch_size=32, normalize_spacy_entities=True):
    """Extract the title-side entities stored in each relation record.

    Paper correspondence: paragraph "Sentence as Relation Carrier:
    Sentence-Level Implicit Relation Graph", Eq. `eq:implicit-relation-index`,
    term E^title_p.
    """
    title_entities = {}
    unique_titles = unique_in_order(titles)
    docs = nlp.pipe(unique_titles, batch_size=batch_size)
    for title, doc in tqdm(
        zip(unique_titles, docs), total=len(unique_titles), desc="spaCy title entities"
    ):
        entities = []
        for ent in doc.ents:
            if ent.label_ in SKIP_ENTITY_LABELS:
                continue
            entity = normalize_entity(ent.text, normalize=normalize_spacy_entities)
            if entity:
                entities.append(entity)
        title_entities[title] = unique_in_order(entities)
    return title_entities


def extract_question_entities(questions, nlp, batch_size=32, normalize_spacy_entities=True):
    """Build normalized question mention sets M_q with the corpus NER pipeline.

    Canonical aliases are added later by
    `augment_question_entities_with_title_aliases`.

    Paper correspondence: paragraph "Question as Relation: Question Relations
    and Virtual Connections", Eq. `eq:question-entity-interface`.
    """
    texts = [question.get("question", "") for question in questions]
    question_entities = {}

    docs = nlp.pipe(texts, batch_size=batch_size)
    for question, doc in tqdm(
        zip(questions, docs), total=len(questions), desc="spaCy question entities"
    ):
        entities = []
        for ent in doc.ents:
            if ent.label_ in SKIP_ENTITY_LABELS:
                continue
            entity = normalize_entity(ent.text, normalize=normalize_spacy_entities)
            if entity:
                entities.append(entity)
        question_entities[str(question["id"])] = unique_in_order(entities)

    return question_entities


def build_entity_frequencies(sentence_records, entity_field="entities"):
    """Count relation occurrences used as the degree proxy f(e).

    Sentence frequency is the runtime f(e) used by the frequency-aware
    connection budget.

    Paper correspondence: paragraph "Relation as Constraint: Controlled
    Evidence Assembly", Eq. `eq:frequency-aware-binding-budget`.
    """
    sentence_frequency = Counter()
    passage_frequency = Counter()

    for record in sentence_records:
        unique_entities = unique_in_order(record.get(entity_field, record["entities"]))
        sentence_frequency.update(unique_entities)
        passage_frequency.update(
            f"{record['passage_id']}\t{entity}" for entity in unique_entities
        )

    passage_entity_frequency = Counter()
    for key in passage_frequency:
        _, entity = key.split("\t", 1)
        passage_entity_frequency[entity] += 1

    entities = sorted(sentence_frequency)
    return {
        entity: {
            "sentence_frequency": sentence_frequency[entity],
            "passage_frequency": passage_entity_frequency[entity],
        }
        for entity in entities
    }


def save_preprocessing_outputs(
    dataset_name,
    spacy_model,
    cache_dir,
    fingerprint,
    sentence_records,
    passage_entities,
    entity_frequencies,
    corpus_tag="raw",
    normalize_spacy_entities=True,
):
    paths = cache_paths(dataset_name, spacy_model, cache_dir, corpus_tag)
    paths["root"].mkdir(parents=True, exist_ok=True)
    metadata = {
        "dataset_name": dataset_name,
        "spacy_model": spacy_model,
        "corpus_tag": corpus_tag,
        "corpus_fingerprint": fingerprint,
        "passage_count": len(passage_entities),
        "sentence_count": len(sentence_records),
        "entity_count": len(entity_frequencies),
        "normalize_spacy_entities": normalize_spacy_entities,
    }
    write_json(paths["metadata"], metadata)
    write_json(paths["sentences"], sentence_records)
    write_json(paths["entities"], passage_entities)
    write_json(paths["entity_frequencies"], entity_frequencies)
    return metadata


def preprocess_dataset(
    dataset_name,
    dataset_dir="dataset",
    corpus_path=None,
    cache_dir="cache",
    spacy_model=DEFAULT_SPACY_MODEL,
    batch_size=32,
    force=False,
    passages=None,
    questions=None,
    corpus_tag="raw",
    normalize_spacy_entities=True,
):
    if passages is None:
        passages = load_corpus(dataset_name, dataset_dir, corpus_path=corpus_path)
    fingerprint = corpus_fingerprint(passages)

    cached = None
    if not force:
        cached = load_cached_preprocessing(
            dataset_name,
            fingerprint,
            spacy_model,
            cache_dir,
            corpus_tag=corpus_tag,
            normalize_spacy_entities=normalize_spacy_entities,
        )

    nlp = None
    if cached is None:
        nlp = load_spacy_model(spacy_model)
        sentence_records, passage_entities = extract_sentence_records(
            passages,
            nlp,
            batch_size,
            normalize_spacy_entities=normalize_spacy_entities,
        )
        entity_frequencies = build_entity_frequencies(sentence_records)
        metadata = save_preprocessing_outputs(
            dataset_name,
            spacy_model,
            cache_dir,
            fingerprint,
            sentence_records,
            passage_entities,
            entity_frequencies,
            corpus_tag=corpus_tag,
            normalize_spacy_entities=normalize_spacy_entities,
        )
    else:
        metadata = cached["metadata"]
        sentence_records = cached["sentence_records"]
        passage_entities = cached["passage_entities"]
        entity_frequencies = cached["entity_frequencies"]

    question_entities = {}
    if questions is not None:
        question_entities = load_cached_question_entities(
            dataset_name,
            questions,
            spacy_model=spacy_model,
            cache_dir=cache_dir,
            corpus_tag=corpus_tag,
            normalize_spacy_entities=normalize_spacy_entities,
        )
        if force or question_entities is None:
            if nlp is None:
                nlp = load_spacy_model(spacy_model)
            question_entities = extract_question_entities(
                questions,
                nlp,
                batch_size=batch_size,
                normalize_spacy_entities=normalize_spacy_entities,
            )
            save_question_entities(
                dataset_name,
                questions,
                spacy_model,
                cache_dir,
                question_entities,
                corpus_tag=corpus_tag,
                normalize_spacy_entities=normalize_spacy_entities,
            )
    return {
        "metadata": metadata,
        "sentence_records": sentence_records,
        "passage_entities": passage_entities,
        "entity_frequencies": entity_frequencies,
        "question_entities": question_entities,
        "cache_root": str(cache_paths(dataset_name, spacy_model, cache_dir, corpus_tag)["root"]),
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Build spaCy entity co-occurrence graph cache.")
    parser.add_argument("--dataset_name", required=True, help="Dataset prefix, e.g. musique")
    parser.add_argument(
        "--dataset_path",
        help="Question dataset path. Defaults to the adapter path for --dataset_name.",
    )
    parser.add_argument("--dataset_dir", default="dataset")
    parser.add_argument("--corpus_path")
    parser.add_argument("--cache_dir", default="cache")
    parser.add_argument("--spacy_model", default=DEFAULT_SPACY_MODEL)
    parser.add_argument("--corpus_tag", default="raw")
    parser.add_argument(
        "--corpus_transform_mode",
        choices=sorted(CORPUS_TRANSFORM_MODES),
        help="Corpus mode before spaCy preprocessing (none uses the raw corpus).",
    )
    parser.add_argument(
        "--passage_limit",
        type=int,
        help="Only process the first N passages. Useful for smoke tests.",
    )
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument(
        "--normalize_spacy_entities",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Normalize spaCy entity strings by removing leading articles and possessive suffixes.",
    )
    parser.add_argument("--force", action="store_true", help="Ignore existing cache and rebuild")
    return parser.parse_args()


def main():
    args = parse_args()
    dataset_adapter = get_dataset_adapter(args.dataset_name)
    questions = dataset_adapter.load_questions(args.dataset_path)
    transform = load_or_transform_corpus(
        dataset_name=args.dataset_name,
        dataset_dir=args.dataset_dir,
        corpus_path=args.corpus_path,
        corpus_transform_mode=args.corpus_transform_mode,
        corpus_tag_override=None if args.corpus_tag == "raw" else args.corpus_tag,
    )
    passages = transform["passages"]
    if args.passage_limit is not None:
        passages = passages[: args.passage_limit]
    corpus_tag = transform["corpus_tag"]
    result = preprocess_dataset(
        dataset_name=args.dataset_name,
        dataset_dir=args.dataset_dir,
        corpus_path=args.corpus_path,
        cache_dir=args.cache_dir,
        spacy_model=args.spacy_model,
        batch_size=args.batch_size,
        force=args.force,
        passages=passages,
        questions=questions,
        corpus_tag=corpus_tag,
        normalize_spacy_entities=args.normalize_spacy_entities,
    )
    metadata = result["metadata"]
    print(f"cache_root: {result['cache_root']}")
    print(f"passages: {metadata['passage_count']}")
    print(f"sentences: {metadata['sentence_count']}")
    print(f"entities: {metadata['entity_count']}")
    print(f"questions: {len(result.get('question_entities', {}))}")


if __name__ == "__main__":
    main()
