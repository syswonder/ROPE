"""Cache orchestration for ROPE contextual alias linking.

The numerical linking algorithm is implemented in `src/entity_expansion.py`.
Paper correspondence: subsection "Offline Corpus-Side Relation Organization",
paragraph "Aliases as Relation: Context-Aware Alias Linking", Eqs.
`eq:contextual-alias-score` and `eq:alias-augmented-interface`.
"""

import hashlib
import json
import shutil
from pathlib import Path

from src.entity_expansion import expand_sentence_entities_with_contextual_embeddings
from src.preprocess_graph import (
    DEFAULT_SPACY_MODEL,
    cache_paths,
    corpus_fingerprint,
    load_cached_preprocessing,
    load_corpus,
    read_json,
    write_json,
)


ENTITY_EXPANSION_CACHE_FORMAT_VERSION = 9


def safe_cache_key(value):
    return str(value).replace("/", "__").replace("\\", "__").replace(":", "_")


def entity_expansion_metadata(
    embedding_model,
    torch_dtype=None,
    threshold=0.70,
    margin=0.02,
    vector_cache_shard_size=4096,
):
    return {
        "embedding_model": embedding_model,
        "torch_dtype": torch_dtype,
        "threshold": threshold,
        "margin": margin,
        "vector_cache_shard_size": vector_cache_shard_size,
        "cache_format_version": ENTITY_EXPANSION_CACHE_FORMAT_VERSION,
    }


def entity_expansion_cache_paths(cache_root, metadata):
    metadata_json = json.dumps(
        metadata,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    digest = hashlib.sha256(metadata_json.encode("utf-8")).hexdigest()[:12]
    model_key = safe_cache_key(metadata["embedding_model"])
    dtype_key = safe_cache_key(metadata.get("torch_dtype") or "fp32")
    root = Path(cache_root) / "entity_expansions" / f"{model_key}_{dtype_key}_{digest}"
    return {
        "root": root,
        "metadata": root / "metadata.json",
        "sentences": root / "sentence_records.json",
        "progress": root / "progress.jsonl",
        "vectors": root / "vectors",
    }


def load_cached_entity_expansion(cache_root, metadata):
    paths = entity_expansion_cache_paths(cache_root, metadata)
    if not paths["metadata"].exists() or not paths["sentences"].exists():
        return None
    cached_metadata = read_json(paths["metadata"])
    if cached_metadata.get("entity_expansion") != metadata:
        return None
    return {
        "metadata": cached_metadata,
        "sentence_records": read_json(paths["sentences"]),
        "cache_root": str(paths["root"]),
    }


def save_entity_expansion_cache(
    cache_root,
    base_metadata,
    sentence_records,
    metadata,
    corpus_tag=None,
):
    paths = entity_expansion_cache_paths(cache_root, metadata)
    cached_metadata = {
        "dataset_name": base_metadata.get("dataset_name"),
        "spacy_model": base_metadata.get("spacy_model"),
        "corpus_tag": corpus_tag or base_metadata.get("corpus_tag", "raw"),
        "corpus_fingerprint": base_metadata.get("corpus_fingerprint"),
        "sentence_count": len(sentence_records),
        "entity_expansion": metadata,
        "cache_format_version": ENTITY_EXPANSION_CACHE_FORMAT_VERSION,
    }
    write_json(paths["metadata"], cached_metadata)
    write_json(paths["sentences"], sentence_records)
    return {
        "metadata": cached_metadata,
        "sentence_records": sentence_records,
        "cache_root": str(paths["root"]),
    }


def load_entity_expansion_progress(cache_root, metadata):
    paths = entity_expansion_cache_paths(cache_root, metadata)
    if not paths["progress"].exists():
        return {}
    completed = {}
    with paths["progress"].open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            completed[item["sentence_id"]] = item["record"]
    return completed


def append_entity_expansion_progress(cache_root, metadata, record):
    paths = entity_expansion_cache_paths(cache_root, metadata)
    paths["root"].mkdir(parents=True, exist_ok=True)
    item = {
        "sentence_id": record["sentence_id"],
        "record": record,
    }
    with paths["progress"].open("a", encoding="utf-8") as f:
        f.write(json.dumps(item, ensure_ascii=False) + "\n")
        f.flush()


def merge_progress_records(base_sentence_records, completed_by_sentence_id):
    return [
        completed_by_sentence_id.get(record["sentence_id"], record)
        for record in base_sentence_records
    ]


def build_entity_expansion_cache(
    dataset_name,
    dataset_dir="dataset",
    cache_dir="cache",
    spacy_model=DEFAULT_SPACY_MODEL,
    corpus_tag="raw",
    passages=None,
    embedding_model="Qwen/Qwen3-Embedding-0.6B",
    device=None,
    devices=None,
    torch_dtype=None,
    threshold=0.70,
    margin=0.02,
    batch_size=32,
    vector_cache_shard_size=4096,
    force=False,
    normalize_spacy_entities=True,
):
    """Run the offline alias-linking step and persist augmented interfaces.

    Paper correspondence: paragraph "Aliases as Relation: Context-Aware Alias
    Linking", Eq. `eq:alias-augmented-interface`.
    """
    if passages is None:
        passages = load_corpus(dataset_name, dataset_dir)
    fingerprint = corpus_fingerprint(passages)
    preprocessing = load_cached_preprocessing(
        dataset_name,
        fingerprint,
        spacy_model=spacy_model,
        cache_dir=cache_dir,
        corpus_tag=corpus_tag,
        normalize_spacy_entities=normalize_spacy_entities,
    )
    if preprocessing is None:
        paths = cache_paths(dataset_name, spacy_model, cache_dir, corpus_tag)
        raise FileNotFoundError(
            "spaCy preprocessing cache not found or fingerprint mismatch. "
            "The retrieval stage in scripts/run_workflow.py builds this cache automatically. "
            f"Expected cache root: {paths['root']}"
        )

    metadata = entity_expansion_metadata(
        embedding_model=embedding_model,
        torch_dtype=torch_dtype,
        threshold=threshold,
        margin=margin,
        vector_cache_shard_size=vector_cache_shard_size,
    )
    paths = entity_expansion_cache_paths(preprocessing["cache_root"], metadata)
    if force:
        paths["progress"].unlink(missing_ok=True)
        paths["sentences"].unlink(missing_ok=True)
        paths["metadata"].unlink(missing_ok=True)
        shutil.rmtree(paths["vectors"], ignore_errors=True)
    if not force:
        cached = load_cached_entity_expansion(preprocessing["cache_root"], metadata)
        if cached is not None:
            return cached

    base_sentence_records = preprocessing["sentence_records"]
    completed_by_sentence_id = {} if force else load_entity_expansion_progress(
        preprocessing["cache_root"],
        metadata,
    )
    pending_count = sum(
        1
        for record in base_sentence_records
        if record["sentence_id"] not in completed_by_sentence_id
    )

    def save_progress(_record_index, record):
        if record["sentence_id"] in completed_by_sentence_id:
            return
        append_entity_expansion_progress(
            preprocessing["cache_root"],
            metadata,
            record,
        )
        completed_by_sentence_id[record["sentence_id"]] = record

    if pending_count:
        print(
            "entity expansion pending sentences: "
            f"{pending_count} / {len(base_sentence_records)}"
        )
    else:
        print("entity expansion progress is complete; finalizing cache")

    if pending_count:
        expand_sentence_entities_with_contextual_embeddings(
            sentence_records=[dict(record) for record in base_sentence_records],
            passages=passages,
            embedding_model_name=embedding_model,
            device=device,
            devices=devices,
            torch_dtype=torch_dtype,
            threshold=threshold,
            margin=margin,
            batch_size=batch_size,
            progress_callback=save_progress,
            vector_cache_dir=paths["vectors"],
            vector_cache_shard_size=vector_cache_shard_size,
        )
    sentence_records = merge_progress_records(
        base_sentence_records,
        completed_by_sentence_id,
    )
    return save_entity_expansion_cache(
        cache_root=preprocessing["cache_root"],
        base_metadata=preprocessing["metadata"],
        sentence_records=sentence_records,
        metadata=metadata,
        corpus_tag=corpus_tag,
    )
