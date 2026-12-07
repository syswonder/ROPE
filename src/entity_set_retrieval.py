"""ROPE relation recall and controlled evidence assembly.

Paper correspondence: subsection "Relation-Driven Retrieval", paragraphs
"Relation as Recall: Parallel Relation Recall" and "Relation as Constraint:
Controlled Evidence Assembly", Eqs. `eq:parallel-relation-recall`,
`eq:adaptive-relation-recall-budget`, `eq:frequency-aware-binding-budget`,
`eq:cross-layer-entity-binding`, and `eq:question-anchored-group-merge`.
"""

import gc
import heapq
import math
import multiprocessing as mp
import os
import queue
import re
import time
from collections import Counter, defaultdict, deque
from functools import lru_cache, wraps
from pathlib import Path

import numpy as np

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from src.corpus_transform import load_or_transform_corpus
from src.datasets import get_dataset_adapter
from src.entity_expansion_cache import build_entity_expansion_cache
from src.llm_decomposition import (
    DEFAULT_DECOMPOSITION_MODEL,
    CachedLLMDecompositionProvider,
    decompose_items,
)
from src.preprocess_graph import (
    DEFAULT_SPACY_MODEL,
    corpus_fingerprint,
    load_cached_preprocessing,
    load_or_build_question_entities,
    normalize_entity,
    preprocess_dataset,
    read_json,
    write_json,
)
from src.run_metrics import aggregate_token_usage, empty_token_usage, round_seconds


DEFAULT_EMBEDDING_MODEL = "Qwen/Qwen3-Embedding-0.6B"
DEFAULT_ENTITY_EXPANSION_THRESHOLD = 0.50
DEFAULT_ENTITY_EXPANSION_MARGIN = 0.05
DEFAULT_ENTITY_EXPANSION_VECTOR_CACHE_SHARD_SIZE = 4096
DECOMPOSITION_SOURCE_LLM = "llm"
DECOMPOSITION_SOURCES = {DECOMPOSITION_SOURCE_LLM}
ADVANCED_ENTITY_MERGE_NONE = "none"
ADVANCED_ENTITY_MERGE_EXPANSION = "expansion"
ADVANCED_ENTITY_MERGE_MODES = {
    ADVANCED_ENTITY_MERGE_NONE,
    ADVANCED_ENTITY_MERGE_EXPANSION,
}
SENTENCE_TEXT_MODE_SENTENCE = "sentence"
SENTENCE_TEXT_MODE_TITLE_SENTENCE = "title_sentence"
SENTENCE_TEXT_MODES = {
    SENTENCE_TEXT_MODE_SENTENCE,
    SENTENCE_TEXT_MODE_TITLE_SENTENCE,
}
SENTENCE_ENTITY_MODE_SENTENCE = "sentence"
SENTENCE_ENTITY_MODE_TITLE_SENTENCE = "title_sentence"
SENTENCE_ENTITY_MODES = {
    SENTENCE_ENTITY_MODE_SENTENCE,
    SENTENCE_ENTITY_MODE_TITLE_SENTENCE,
}
SENTENCE_ORDER_ORIGINAL = "original"
SENTENCE_ORDER_TITLE_ROUND_ROBIN = "title_round_robin"
SENTENCE_ORDER_ENTITY_BRIDGE_PACKING = "entity_bridge_packing"
SENTENCE_ORDER_MODES = {
    SENTENCE_ORDER_ORIGINAL,
    SENTENCE_ORDER_TITLE_ROUND_ROBIN,
    SENTENCE_ORDER_ENTITY_BRIDGE_PACKING,
}
POST_RETRIEVAL_SENTENCE_ORDER_MODES = frozenset(
    {
        SENTENCE_ORDER_ENTITY_BRIDGE_PACKING,
    }
)
ENTITY_BRIDGE_PACKING_DENSE_CANDIDATE_COUNT = 15
ENTITY_BRIDGE_PACKING_SPARSE_PREFIX_PASSAGES = 2
ENTITY_BRIDGE_PACKING_DENSE_PREFIX_PASSAGES = 3
ENTITY_BRIDGE_PACKING_TITLE_WEIGHT = 6.0
ENTITY_BRIDGE_PACKING_MENTION_WEIGHT = 0.35
ENTITY_BRIDGE_PACKING_RANK_WEIGHT = 0.10
ENTITY_BRIDGE_PACKING_TITLE_PENALTY = 0.10
ENTITY_BRIDGE_PACKING_SEEN_TITLE_DECAY = 0.25
QUESTION_BM25_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "by",
        "did",
        "do",
        "does",
        "for",
        "from",
        "has",
        "have",
        "how",
        "in",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "that",
        "the",
        "their",
        "this",
        "to",
        "was",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "with",
        "would",
    }
)
DEFAULT_FIRST_SUBQUESTION_QUERY_INSTRUCTION = (
    "Instruct: Given a question, retrieve relevant passages that answer the question\n"
    "Query: "
)
DEFAULT_FOLLOWUP_SUBQUESTION_QUERY_INSTRUCTION = (
    "Instruct: Retrieve evidence passages whose meaning matches the query, "
    "even if the exact words differ. The query may contain placeholders such as #1.\n"
    "Query: "
)
_QUESTION_WORKER_CONFIG = None
_QUESTION_WORKER_TASKS = None
PREPROCESS_STAGE_TIMING_KEYS = (
    "Spacy_time_sec",
    "expansion_time_sec",
    "retrieval_setup_time_sec",
)
RETRIEVAL_STAGE_TIMING_KEYS = (
    "question_decomposition_time_sec",
    "question_query_embeddings_time_sec",
    "question_retrieval_search_time_sec",
    "question_retrieval_payloads_time_sec",
)
QUERY_LATENCY_STAGE_TIMING_KEYS = (
    *RETRIEVAL_STAGE_TIMING_KEYS,
    "question_grouping_time_sec",
)


def initialize_retrieval_query_timings(questions):
    return [
        {
            "sample_index": sample.get("sample_index"),
            "id": sample.get("id"),
            **{key: 0.0 for key in QUERY_LATENCY_STAGE_TIMING_KEYS},
        }
        for sample in questions
    ]


def add_retrieval_query_timing(query_timings, question_index, key, duration):
    if query_timings is None:
        return
    query_timings[question_index][key] += max(0.0, float(duration or 0.0))


def merged_timing_interval_duration(intervals):
    total = 0.0
    merged_start = None
    merged_end = None
    for start, end in sorted(intervals):
        start = float(start)
        end = max(start, float(end))
        if merged_start is None:
            merged_start, merged_end = start, end
        elif start <= merged_end:
            merged_end = max(merged_end, end)
        else:
            total += merged_end - merged_start
            merged_start, merged_end = start, end
    if merged_start is not None:
        total += merged_end - merged_start
    return total


def add_batch_retrieval_query_timing(query_timings, jobs, key, batch_timing):
    if query_timings is None:
        return
    for question_index in {job["question_index"] for job in jobs}:
        if isinstance(batch_timing, (tuple, list)) and len(batch_timing) == 2:
            stage_intervals = query_timings[question_index].setdefault(
                "_parallel_stage_intervals", {}
            )
            intervals = stage_intervals.setdefault(key, [])
            intervals.append(tuple(batch_timing))
            query_timings[question_index][key] = merged_timing_interval_duration(
                intervals
            )
        else:
            add_retrieval_query_timing(
                query_timings, question_index, key, batch_timing
            )


@lru_cache(maxsize=65536)
def normalize_passage_title(title):
    return normalize_entity(str(title or ""))


_PLACEHOLDER_RE = re.compile(r"#(\d+)")


def count_previous_placeholders(question_text, subquestion_index):
    return len(previous_placeholder_indices(question_text, subquestion_index))


def previous_placeholder_indices(question_text, subquestion_index):
    placeholders = set()
    for match in _PLACEHOLDER_RE.finditer(question_text or ""):
        placeholder_index = int(match.group(1)) - 1
        if 0 <= placeholder_index < subquestion_index:
            placeholders.add(placeholder_index)
    return placeholders


def build_placeholder_dependency_merge_sources(subquestions):
    """Recover Dep(k) from #i references, including transitive dependencies.

    The resulting allowed layer sets constrain cross-layer binding during
    assembly. Paper correspondence: paragraphs "Relations at Once: One-Shot
    Relation-Chain Decomposition" and "Relation as Constraint: Controlled
    Evidence Assembly", Eqs. `eq:one-shot-relation-decomposition` and
    `eq:cross-layer-entity-binding`.
    """
    allowed_by_subquestion = []
    for position, subquestion in enumerate(subquestions):
        subquestion_index = subquestion.get("subquestion_index", position)
        references = previous_placeholder_indices(
            subquestion.get("question", ""),
            subquestion_index,
        )
        if not references:
            allowed_by_subquestion.append(None)
            continue
        allowed = set(references)
        for reference in references:
            if reference < len(allowed_by_subquestion):
                reference_allowed = allowed_by_subquestion[reference]
                if reference_allowed is not None:
                    allowed.update(reference_allowed)
        allowed_by_subquestion.append(allowed)
    return allowed_by_subquestion


def resolve_advanced_entity_merge_mode(
    advanced_entity_merge=ADVANCED_ENTITY_MERGE_NONE,
):
    if advanced_entity_merge is None:
        advanced_entity_merge = ADVANCED_ENTITY_MERGE_NONE
    if advanced_entity_merge not in ADVANCED_ENTITY_MERGE_MODES:
        raise ValueError(
            "advanced_entity_merge must be one of "
            f"{sorted(ADVANCED_ENTITY_MERGE_MODES)}, got {advanced_entity_merge!r}"
        )
    return advanced_entity_merge


def advanced_entity_merge_flags(advanced_entity_merge):
    advanced_entity_merge = resolve_advanced_entity_merge_mode(advanced_entity_merge)
    return {
        "enable_entity_expansion_merge": (
            advanced_entity_merge == ADVANCED_ENTITY_MERGE_EXPANSION
        ),
    }


def progress_iter(iterable=None, **kwargs):
    try:
        from tqdm.auto import tqdm
    except ImportError:
        if iterable is None:
            class NoOpProgress:
                def __enter__(self):
                    return self

                def __exit__(self, exc_type, exc, traceback):
                    return False

                def update(self, _n=1):
                    return None

                def close(self):
                    return None

            return NoOpProgress()
        return iterable
    return tqdm(iterable, **kwargs) if iterable is not None else tqdm(**kwargs)


def normalize_embedding_devices(embedding_device):
    if embedding_device is None:
        return []
    if isinstance(embedding_device, str):
        return [embedding_device]
    devices = list(embedding_device)
    return [device for device in devices if device]


def primary_embedding_device(embedding_device):
    devices = normalize_embedding_devices(embedding_device)
    return devices[0] if devices else None


def normalize_search_devices(search_device):
    return normalize_embedding_devices(search_device)


def join_completed_workers(processes, label, join_timeout=2.0):
    for process in processes:
        process.join(timeout=join_timeout)
    alive_processes = [process for process in processes if process.is_alive()]
    for process in alive_processes:
        process.terminate()
    for process in alive_processes:
        process.join()
    failed = [
        process.exitcode
        for process in processes
        if process.exitcode not in (0, -15)
    ]
    if failed:
        raise RuntimeError(f"{label} worker failed with exit codes: {failed}")


def suspend_gc_during_call(func):
    """Pause cyclic GC for an acyclic retrieval run and restore caller state."""

    @wraps(func)
    def wrapped(*args, **kwargs):
        gc_was_enabled = gc.isenabled()
        if gc_was_enabled:
            gc.disable()
        try:
            return func(*args, **kwargs)
        finally:
            if gc_was_enabled:
                gc.enable()

    return wrapped


class UnionFind:
    def __init__(self):
        self.parent = {}
        self.size = {}

    def add(self, item):
        if item not in self.parent:
            self.parent[item] = item
            self.size[item] = 1

    def find(self, item):
        self.add(item)
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def union(self, left, right):
        left_root = self.find(left)
        right_root = self.find(right)
        if left_root == right_root:
            return
        if self.size[left_root] < self.size[right_root]:
            left_root, right_root = right_root, left_root
        self.parent[right_root] = left_root
        self.size[left_root] += self.size[right_root]

    def groups(self):
        grouped = defaultdict(list)
        for item in self.parent:
            grouped[self.find(item)].append(item)
        return list(grouped.values())


def load_embedding_model(
    model_name_or_path=DEFAULT_EMBEDDING_MODEL,
    device=None,
    torch_dtype=None,
    local_files_only=False,
):
    from sentence_transformers import SentenceTransformer
    import torch

    kwargs = {}
    if device:
        kwargs["device"] = device
    if local_files_only:
        kwargs["local_files_only"] = True
    model_kwargs = {}
    if torch_dtype:
        import transformers

        dtype_by_name = {
            "float16": torch.float16,
            "fp16": torch.float16,
            "bfloat16": torch.bfloat16,
            "bf16": torch.bfloat16,
            "float32": torch.float32,
            "fp32": torch.float32,
        }
        if torch_dtype not in dtype_by_name:
            raise ValueError(
                f"Unsupported torch_dtype {torch_dtype!r}. "
                f"Choose one of {sorted(dtype_by_name)}."
            )
        dtype = dtype_by_name[torch_dtype]
        transformers_version = tuple(
            int(part)
            for part in transformers.__version__.split("+", 1)[0].split(".")[:2]
        )
        dtype_arg_name = "dtype" if transformers_version >= (4, 56) else "torch_dtype"
        model_kwargs[dtype_arg_name] = dtype
    if model_kwargs:
        kwargs["model_kwargs"] = model_kwargs
    return SentenceTransformer(model_name_or_path, **kwargs)


def sentence_embedding_cache_paths(cache_root, embedding_model, sentence_text_mode=SENTENCE_TEXT_MODE_SENTENCE):
    model_key = embedding_model.replace("/", "__").replace("\\", "__")
    root = Path(cache_root) / "embeddings" / model_key
    if sentence_text_mode != SENTENCE_TEXT_MODE_SENTENCE:
        root = root / sentence_text_mode
    return {
        "root": root,
        "metadata": root / "metadata.json",
        "embeddings": root / "sentence_embeddings.npy",
    }


def resolve_sentence_records_from_cache_root(cache_root, advanced_entity_merge):
    cache_root = Path(cache_root)
    if advanced_entity_merge == ADVANCED_ENTITY_MERGE_EXPANSION:
        expansion_root = cache_root / "entity_expansions"
        expansion_records = sorted(expansion_root.glob("*/sentence_records.json"))
        if not expansion_records:
            raise FileNotFoundError(
                "No entity expansion sentence_records.json found under "
                f"{expansion_root}"
            )
        if len(expansion_records) > 1:
            raise ValueError(
                "Multiple entity expansion caches found under "
                f"{expansion_root}; keep one cache or remove stale caches."
            )
        return expansion_records[0]
    return cache_root / "sentence_records.json"


def load_or_build_expansion_sentence_records(
    preprocessing,
    passages,
    dataset_name,
    dataset_dir="dataset",
    cache_dir="cache",
    spacy_model=DEFAULT_SPACY_MODEL,
    embedding_model=DEFAULT_EMBEDDING_MODEL,
    device=None,
    devices=None,
    torch_dtype=None,
    threshold=DEFAULT_ENTITY_EXPANSION_THRESHOLD,
    margin=DEFAULT_ENTITY_EXPANSION_MARGIN,
    batch_size=32,
    vector_cache_shard_size=DEFAULT_ENTITY_EXPANSION_VECTOR_CACHE_SHARD_SIZE,
    force=False,
    normalize_spacy_entities=True,
):
    cache_root = Path(preprocessing["cache_root"])
    try:
        records_path = resolve_sentence_records_from_cache_root(
            cache_root,
            ADVANCED_ENTITY_MERGE_EXPANSION,
        )
    except FileNotFoundError:
        print(
            "Entity expansion cache not found; building automatically under "
            f"{cache_root}."
        )
        expansion = build_entity_expansion_cache(
            dataset_name=dataset_name,
            dataset_dir=dataset_dir,
            cache_dir=cache_dir,
            spacy_model=spacy_model,
            corpus_tag=preprocessing["metadata"].get("corpus_tag", "raw"),
            passages=passages,
            embedding_model=embedding_model,
            device=device,
            devices=devices,
            torch_dtype=torch_dtype,
            threshold=threshold,
            margin=margin,
            batch_size=batch_size,
            vector_cache_shard_size=vector_cache_shard_size,
            force=force,
            normalize_spacy_entities=normalize_spacy_entities,
        )
        records_path = Path(expansion["cache_root"]) / "sentence_records.json"
    return read_json(records_path), records_path


def validate_sentence_text_mode(sentence_text_mode):
    if sentence_text_mode not in SENTENCE_TEXT_MODES:
        raise ValueError(
            f"sentence_text_mode must be one of {sorted(SENTENCE_TEXT_MODES)}, "
            f"got {sentence_text_mode!r}"
        )
    return sentence_text_mode


def validate_sentence_entity_mode(sentence_entity_mode):
    if sentence_entity_mode not in SENTENCE_ENTITY_MODES:
        raise ValueError(
            f"sentence_entity_mode must be one of {sorted(SENTENCE_ENTITY_MODES)}, "
            f"got {sentence_entity_mode!r}"
        )
    return sentence_entity_mode


def sentence_text_for_embedding(record, sentence_text_mode=SENTENCE_TEXT_MODE_SENTENCE):
    validate_sentence_text_mode(sentence_text_mode)
    if (
        sentence_text_mode == SENTENCE_TEXT_MODE_TITLE_SENTENCE
        and not record.get("title_is_synthetic")
    ):
        title = str(record.get("passage_title", "")).strip()
        text = record["text"]
        return f"{title}: {text}" if title else text
    return record["text"]


def get_sentence_texts(sentence_records, sentence_text_mode=SENTENCE_TEXT_MODE_SENTENCE):
    return [
        sentence_text_for_embedding(record, sentence_text_mode=sentence_text_mode)
        for record in sentence_records
    ]


def deduplicate_synthetic_sentence_records(sentence_records):
    """Remove exact text duplicates only when both records have synthetic titles."""
    seen_synthetic_texts = set()
    deduplicated = []
    for record in sentence_records:
        if not record.get("title_is_synthetic"):
            deduplicated.append(record)
            continue
        text_key = " ".join(str(record.get("text", "")).casefold().split())
        if text_key and text_key in seen_synthetic_texts:
            continue
        if text_key:
            seen_synthetic_texts.add(text_key)
        deduplicated.append(record)
    return deduplicated


def sentence_entities_for_mode(
    record,
    sentence_entity_mode=SENTENCE_ENTITY_MODE_SENTENCE,
    include_full_title_entity_grounding=True,
    include_title_ner_entity_grounding=True,
):
    """Construct the anchor-augmented interface for one relation sentence.

    With `title_sentence` mode, the interface unions sentence mentions, title
    NER identities, and the normalized full title. Passages explicitly marked
    as having synthetic titles do not contribute this title anchor.

    Paper correspondence: paragraphs "Coreference as Relation: Referential
    Recovery" and "Anchor as Relation: Summary-Anchor Identity Completion",
    Eq. `eq:anchor-augmented-interface`.
    """
    validate_sentence_entity_mode(sentence_entity_mode)
    entities = list(record.get("entities", []))
    if (
        sentence_entity_mode == SENTENCE_ENTITY_MODE_TITLE_SENTENCE
        and not record.get("title_is_synthetic")
    ):
        title_entities = (
            list(record.get("title_entities", []))
            if include_title_ner_entity_grounding
            else []
        )
        if include_full_title_entity_grounding:
            full_title_entity = normalize_entity(str(record.get("passage_title", "")))
            if full_title_entity and full_title_entity not in title_entities:
                title_entities.append(full_title_entity)
        seen = set()
        merged_entities = []
        for entity in title_entities + entities:
            if entity not in seen:
                seen.add(entity)
                merged_entities.append(entity)
        return merged_entities
    return entities


def apply_sentence_entity_mode(
    sentence_records,
    sentence_entity_mode=SENTENCE_ENTITY_MODE_SENTENCE,
    include_full_title_entity_grounding=True,
    include_title_ner_entity_grounding=True,
):
    validate_sentence_entity_mode(sentence_entity_mode)
    if sentence_entity_mode == SENTENCE_ENTITY_MODE_SENTENCE:
        return sentence_records
    updated_records = []
    for record in sentence_records:
        updated_record = dict(record)
        updated_entities = sentence_entities_for_mode(
            record,
            sentence_entity_mode=sentence_entity_mode,
            include_full_title_entity_grounding=(
                include_full_title_entity_grounding
            ),
            include_title_ner_entity_grounding=(
                include_title_ner_entity_grounding
            ),
        )
        updated_record["entities"] = updated_entities
        updated_record["sentence_entity_mode"] = sentence_entity_mode
        updated_records.append(updated_record)
    return updated_records


def build_unique_title_aliases(sentence_records):
    raw_and_canonical_titles = {
        (
            " ".join(str(record.get("passage_title", "")).split()),
            normalize_entity(str(record.get("passage_title", ""))),
        )
        for record in sentence_records
        if not record.get("title_is_synthetic")
    }
    raw_and_canonical_titles = {
        (raw_title, canonical_title)
        for raw_title, canonical_title in raw_and_canonical_titles
        if raw_title and canonical_title
    }
    canonical_by_alias = defaultdict(set)
    for raw_title, canonical_title in raw_and_canonical_titles:
        canonical_by_alias[raw_title].add(canonical_title)
        canonical_by_alias[canonical_title].add(canonical_title)
        base_title = re.sub(r"\s*\([^()]*\)\s*$", "", canonical_title).strip()
        if base_title and base_title != canonical_title:
            canonical_by_alias[base_title].add(canonical_title)
    return sorted(
        (
            (alias, next(iter(canonical_candidates)))
            for alias, canonical_candidates in canonical_by_alias.items()
            if len(canonical_candidates) == 1
            and len(alias) > 2
            and re.search(r"[A-Za-z]", alias)
        ),
        key=lambda item: (-len(item[0]), item[0]),
    )


def build_title_alias_match_index(title_aliases):
    alias_indices_by_first_token = defaultdict(list)
    aliases_without_token = []
    for alias_index, (alias, _) in enumerate(title_aliases):
        first_token_match = re.search(r"\w+", alias, flags=re.UNICODE)
        if first_token_match is None:
            aliases_without_token.append(alias_index)
        else:
            alias_indices_by_first_token[first_token_match.group(0).lower()].append(
                alias_index
            )
    return alias_indices_by_first_token, aliases_without_token


def match_unique_title_aliases(
    question_text,
    title_aliases,
    alias_match_index=None,
):
    if alias_match_index is None:
        alias_match_index = build_title_alias_match_index(title_aliases)
    alias_indices_by_first_token, aliases_without_token = alias_match_index
    normalized_question = normalize_entity(question_text or "")
    candidate_alias_indices = set(aliases_without_token)
    for question_token in re.findall(
        r"\w+",
        normalized_question.lower(),
        flags=re.UNICODE,
    ):
        candidate_alias_indices.update(
            alias_indices_by_first_token.get(question_token, ())
        )
    matched_titles = []
    matched_title_keys = set()
    for alias_index in sorted(candidate_alias_indices):
        alias, canonical_title = title_aliases[alias_index]
        case_sensitive = len(alias.split()) == 1
        haystack = normalized_question if case_sensitive else normalized_question.lower()
        needle = alias if case_sensitive else alias.lower()
        match_start = haystack.find(needle)
        matched = False
        while match_start >= 0:
            match_end = match_start + len(needle)
            starts_at_boundary = match_start == 0 or not (
                haystack[match_start - 1].isalnum()
                or haystack[match_start - 1] == "_"
            )
            ends_at_boundary = match_end == len(haystack) or not (
                haystack[match_end].isalnum() or haystack[match_end] == "_"
            )
            if starts_at_boundary and ends_at_boundary:
                matched = True
                break
            match_start = haystack.find(needle, match_start + 1)
        if not matched:
            continue
        canonical_key = normalize_question_entity_merge_key(canonical_title)
        if canonical_key not in matched_title_keys:
            matched_titles.append(canonical_title)
            matched_title_keys.add(canonical_key)
    return matched_titles


def augment_question_entities_with_title_aliases(
    questions,
    question_entities_by_id,
    title_aliases,
):
    """Add uniquely grounded canonical aliases to normalized question mentions.

    Paper correspondence: paragraph "Question as Relation: Question Relations
    and Virtual Connections", Eq. `eq:question-entity-interface`.
    """
    augmented = {
        str(question_id): list(entities)
        for question_id, entities in question_entities_by_id.items()
    }
    alias_match_index = build_title_alias_match_index(title_aliases)
    for question in questions:
        question_id = str(question["id"])
        entities = augmented.setdefault(question_id, [])
        entity_keys = {
            normalize_question_entity_merge_key(entity) for entity in entities
        }
        matched_titles = match_unique_title_aliases(
            question.get("question", ""),
            title_aliases,
            alias_match_index=alias_match_index,
        )
        for canonical_title in matched_titles:
            canonical_key = normalize_question_entity_merge_key(canonical_title)
            if canonical_key not in entity_keys:
                entities.append(canonical_title)
                entity_keys.add(canonical_key)
    return augmented


def copy_title_entities_from_base_records(sentence_records, base_sentence_records):
    title_entities_by_sentence_id = {
        record["sentence_id"]: list(record.get("title_entities", []))
        for record in base_sentence_records
    }
    updated_records = []
    updated = False
    for record in sentence_records:
        if "title_entities" in record:
            updated_records.append(record)
            continue
        updated_record = dict(record)
        updated_record["title_entities"] = title_entities_by_sentence_id.get(
            record["sentence_id"],
            [],
        )
        updated_records.append(updated_record)
        updated = True
    return updated_records if updated else sentence_records


SENTENCE_EMBEDDING_BLOCK_SIZE = 512


def sentence_embedding_block_path(cache_root, block_index):
    return Path(cache_root) / f"sentence_embeddings.block_{block_index:06d}.npy"


def encode_sentence_embedding_blocks(
    worker_index,
    device,
    sentence_texts,
    block_size,
    block_queue,
    output_root,
    embedding_model_name,
    batch_size,
    torch_dtype,
    local_files_only,
):
    model = load_embedding_model(
        embedding_model_name,
        device=device,
        torch_dtype=torch_dtype,
        local_files_only=local_files_only,
    )
    with progress_iter(
        desc=f"Sentence embedding blocks {device}",
        unit="block",
        position=worker_index,
        leave=False,
    ) as block_progress:
        while True:
            block_index = block_queue.get()
            if block_index is None:
                break
            start_index = block_index * block_size
            texts = sentence_texts[start_index : start_index + block_size]
            output_path = sentence_embedding_block_path(output_root, block_index)
            if output_path.exists():
                block_progress.update(1)
                continue
            tmp_path = output_path.with_name(output_path.name + ".tmp.npy")
            block_embeddings = []
            batch_ranges = range(0, len(texts), batch_size)
            for start in progress_iter(
                batch_ranges,
                desc=f"Sentence embedding batches {device} block {block_index}",
                unit="batch",
                position=worker_index + 2,
                leave=False,
            ):
                batch_texts = texts[start : start + batch_size]
                batch_embeddings = model.encode(
                    batch_texts,
                    batch_size=batch_size,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                )
                block_embeddings.append(np.asarray(batch_embeddings, dtype=np.float32))
            embeddings = np.vstack(block_embeddings)
            np.save(tmp_path, np.asarray(embeddings, dtype=np.float32))
            tmp_path.replace(output_path)
            block_progress.update(1)


def load_or_build_sentence_embeddings(
    sentence_records,
    embedding_model_name,
    cache_root,
    batch_size=64,
    device=None,
    embedding_devices=None,
    torch_dtype=None,
    local_files_only=False,
    force=False,
    embedding_model=None,
    sentence_text_mode=SENTENCE_TEXT_MODE_SENTENCE,
):
    validate_sentence_text_mode(sentence_text_mode)
    paths = sentence_embedding_cache_paths(
        cache_root,
        embedding_model_name,
        sentence_text_mode=sentence_text_mode,
    )
    sentence_ids = [record["sentence_id"] for record in sentence_records]

    if not force and paths["metadata"].exists() and paths["embeddings"].exists():
        metadata = read_json(paths["metadata"])
        if (
            metadata.get("sentence_ids") == sentence_ids
            and metadata.get("sentence_text_mode", SENTENCE_TEXT_MODE_SENTENCE)
            == sentence_text_mode
        ):
            return np.load(paths["embeddings"])

    sentence_texts = get_sentence_texts(
        sentence_records,
        sentence_text_mode=sentence_text_mode,
    )
    if embedding_devices and embedding_model is None:
        paths["root"].mkdir(parents=True, exist_ok=True)
        block_size = max(SENTENCE_EMBEDDING_BLOCK_SIZE, batch_size)
        missing_block_indices = []
        for start in range(0, len(sentence_texts), block_size):
            block_index = start // block_size
            block_texts = sentence_texts[start : start + block_size]
            block_path = sentence_embedding_block_path(paths["root"], block_index)
            if block_path.exists():
                cached_block = np.load(block_path, mmap_mode="r")
                if cached_block.shape[0] == len(block_texts):
                    continue
                block_path.unlink()
            missing_block_indices.append(block_index)

        context = mp.get_context("spawn")
        block_queue = context.Queue()
        for block_index in missing_block_indices:
            block_queue.put(block_index)
        for _device in embedding_devices:
            block_queue.put(None)
        processes = []
        for index, shard_device in enumerate(embedding_devices):
            process = context.Process(
                target=encode_sentence_embedding_blocks,
                args=(
                    index,
                    shard_device,
                    sentence_texts,
                    block_size,
                    block_queue,
                    paths["root"],
                    embedding_model_name,
                    batch_size,
                    torch_dtype,
                    local_files_only,
                ),
            )
            process.start()
            processes.append(process)
        for process in processes:
            process.join()
        failed = [process.exitcode for process in processes if process.exitcode != 0]
        if failed:
            raise RuntimeError(f"Embedding worker failed with exit codes: {failed}")

        block_paths = [
            sentence_embedding_block_path(paths["root"], index)
            for index in range(math.ceil(len(sentence_texts) / block_size))
        ]
        missing_blocks = [path for path in block_paths if not path.exists()]
        if missing_blocks:
            raise RuntimeError(
                "Missing sentence embedding block files after prebuild: "
                + ", ".join(str(path) for path in missing_blocks[:5])
            )
        if not block_paths:
            raise ValueError("Cannot build sentence embeddings for empty sentence records.")
        first_block = np.load(block_paths[0], mmap_mode="r")
        embeddings = np.empty(
            (len(sentence_texts), first_block.shape[1]),
            dtype=np.float32,
        )
        for block_index, block_path in enumerate(
            progress_iter(block_paths, desc="Merging sentence embedding blocks")
        ):
            start = block_index * block_size
            block_embeddings = np.load(block_path)
            embeddings[start : start + block_embeddings.shape[0]] = block_embeddings
        for block_path in block_paths:
            block_path.unlink(missing_ok=True)
    else:
        model = embedding_model or load_embedding_model(
            embedding_model_name,
            device=device,
            torch_dtype=torch_dtype,
            local_files_only=local_files_only,
        )
        embeddings = model.encode(
            sentence_texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=True,
        )
    embeddings = np.asarray(embeddings, dtype=np.float32)

    paths["root"].mkdir(parents=True, exist_ok=True)
    np.save(paths["embeddings"], embeddings)
    write_json(
        paths["metadata"],
        {
            "embedding_model": embedding_model_name,
            "sentence_text_mode": sentence_text_mode,
            "sentence_ids": sentence_ids,
            "embedding_shape": list(embeddings.shape),
        },
    )
    return embeddings


def score_subquestion_sentences(
    subquestion,
    sentence_embeddings,
    embedding_model,
    query_instruction="",
    timing=None,
):
    query_text = f"{query_instruction}{subquestion}" if query_instruction else subquestion
    embedding_started = time.perf_counter()
    query_embedding = embedding_model.encode(
        query_text,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    if timing is not None:
        timing["question_query_embeddings_time_sec"] = timing.get(
            "question_query_embeddings_time_sec", 0.0
        ) + (time.perf_counter() - embedding_started)
    query_embedding = np.asarray(query_embedding, dtype=np.float32)
    return sentence_embeddings @ query_embedding


def encode_query_embedding_batches_worker(
    worker_index,
    device,
    embedding_model_name,
    torch_dtype,
    local_files_only,
    batch_size,
    task_queue,
    result_queue,
):
    try:
        model = load_embedding_model(
            embedding_model_name,
            device=device,
            torch_dtype=torch_dtype,
            local_files_only=local_files_only,
        )
        result_queue.put(("ready", worker_index, device))
        query_progress = progress_iter(
            desc=f"Question query batches {device}",
            unit="batch",
            position=worker_index + 1,
            leave=False,
        )
        while True:
            task = task_queue.get()
            if task is None:
                break
            batch_index, query_texts = task
            batch_started = time.perf_counter()
            embeddings = model.encode(
                query_texts,
                batch_size=batch_size,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            embeddings = np.asarray(embeddings, dtype=np.float32)
            if embeddings.ndim == 1:
                embeddings = embeddings.reshape(1, -1)
            result_queue.put(
                (
                    "result",
                    batch_index,
                    embeddings,
                    batch_started,
                )
            )
            query_progress.update(1)
        query_progress.close()
    except BaseException as exc:
        result_queue.put(("error", worker_index, repr(exc)))
        raise


def encode_query_embeddings_multi_device(
    query_texts,
    embedding_model_name,
    devices,
    batch_size=16,
    torch_dtype=None,
    local_files_only=False,
    return_batch_timings=False,
):
    query_texts = list(query_texts)
    if not query_texts:
        empty = np.empty((0, 0), dtype=np.float32)
        return (empty, []) if return_batch_timings else empty
    devices = normalize_embedding_devices(devices)
    if len(devices) < 2:
        raise ValueError("Multi-device query encoding requires at least two devices.")
    batch_size = max(1, batch_size or 1)
    batches = [
        (batch_index, query_texts[start : start + batch_size])
        for batch_index, start in enumerate(range(0, len(query_texts), batch_size))
    ]
    context = mp.get_context("spawn")
    task_queue = context.Queue()
    result_queue = context.Queue()

    processes = []
    for worker_index, device in enumerate(devices):
        process = context.Process(
            target=encode_query_embedding_batches_worker,
            args=(
                worker_index,
                device,
                embedding_model_name,
                torch_dtype,
                local_files_only,
                batch_size,
                task_queue,
                result_queue,
            ),
        )
        process.start()
        processes.append(process)

    results_by_batch = {}
    timings_by_batch = {}
    try:
        ready_workers = set()
        while len(ready_workers) < len(processes):
            try:
                message = result_queue.get(timeout=0.5)
            except queue.Empty:
                failed = [
                    process.exitcode
                    for process in processes
                    if process.exitcode not in (None, 0)
                ]
                if failed:
                    raise RuntimeError(
                        "Query embedding worker failed with exit codes: "
                        f"{failed}"
                    )
                continue
            message_type = message[0]
            if message_type == "error":
                _message_type, worker_index, error = message
                raise RuntimeError(
                    f"Query embedding worker {worker_index} failed: {error}"
                )
            if message_type != "ready":
                raise RuntimeError(
                    "Unexpected query embedding worker message before ready: "
                    f"{message_type!r}"
                )
            _message_type, worker_index, _device = message
            ready_workers.add(worker_index)
        for batch in batches:
            task_queue.put(batch)
        for _device in devices:
            task_queue.put(None)
        with progress_iter(
            total=len(batches),
            desc=f"Question query embeddings ({', '.join(devices)})",
            unit="batch",
            position=0,
        ) as query_progress:
            while len(results_by_batch) < len(batches):
                try:
                    message = result_queue.get(timeout=0.5)
                except queue.Empty:
                    failed = [
                        process.exitcode
                        for process in processes
                        if process.exitcode not in (None, 0)
                    ]
                    if failed:
                        raise RuntimeError(
                            "Query embedding worker failed with exit codes: "
                            f"{failed}"
                        )
                    continue
                message_type = message[0]
                if message_type == "error":
                    _message_type, worker_index, error = message
                    raise RuntimeError(
                        f"Query embedding worker {worker_index} failed: {error}"
                    )
                _message_type, batch_index, embeddings, batch_started = message
                results_by_batch[batch_index] = embeddings
                timings_by_batch[batch_index] = (
                    batch_started,
                    time.perf_counter(),
                )
                query_progress.update(1)
    except BaseException:
        for process in processes:
            if process.is_alive():
                process.terminate()
        for process in processes:
            process.join()
        raise

    join_completed_workers(processes, "Query embedding")

    ordered_batches = [results_by_batch[index] for index in range(len(batches))]
    embeddings = np.vstack(ordered_batches).astype(np.float32, copy=False)
    if return_batch_timings:
        return embeddings, [timings_by_batch[index] for index in range(len(batches))]
    return embeddings


def resolve_subquestion_query_instruction(
    subquestion_index,
    first_subquestion_query_instruction=DEFAULT_FIRST_SUBQUESTION_QUERY_INSTRUCTION,
    followup_subquestion_query_instruction=DEFAULT_FOLLOWUP_SUBQUESTION_QUERY_INSTRUCTION,
):
    if subquestion_index == 0:
        return first_subquestion_query_instruction or ""
    return followup_subquestion_query_instruction or ""


def normalize_placeholder_query_for_embedding(question_text):
    if not re.search(r"#\d+\s*>>", question_text or ""):
        return question_text
    normalized = re.sub(r"#\d+\s*>>\s*", " ", question_text)
    normalized = " ".join(normalized.split())
    return normalized or question_text


def top_n_indices(scores, top_n):
    if top_n <= 0:
        return []
    top_n = min(top_n, len(scores))
    candidate_indices = np.argpartition(-scores, top_n - 1)[:top_n]
    return candidate_indices[np.argsort(-scores[candidate_indices])].tolist()


def top_n_indices_from_torch_scores(scores, top_n):
    if top_n <= 0:
        return [], np.asarray([], dtype=np.float32)
    import torch

    top_n = min(top_n, scores.numel())
    values, indices = torch.topk(scores, k=top_n, largest=True, sorted=True)
    return indices.detach().cpu().numpy().tolist(), values.detach().cpu().numpy()


def retrieved_scores_by_index(indices, values):
    return {
        int(sentence_idx): float(score)
        for sentence_idx, score in zip(indices, values)
    }


class SelectedSentenceRecord:
    __slots__ = (
        "base_record",
        "retrieval_score",
        "retrieval_rank",
        "retrieval_subquestion_indices",
        "overrides",
    )

    def __init__(
        self,
        base_record,
        retrieval_score,
        retrieval_rank,
        subquestion_index,
    ):
        self.base_record = base_record
        self.retrieval_score = retrieval_score
        self.retrieval_rank = retrieval_rank
        self.retrieval_subquestion_indices = [subquestion_index]
        self.overrides = None

    def __getitem__(self, key):
        if key == "retrieval_score":
            return self.retrieval_score
        if key == "retrieval_rank":
            return self.retrieval_rank
        if key == "retrieval_subquestion_indices":
            return self.retrieval_subquestion_indices
        if self.overrides is not None and key in self.overrides:
            return self.overrides[key]
        if key == "title_entities":
            raise KeyError(key)
        if key in {"expanded_entities", "entity_expansions"}:
            return self.base_record.get(key, [])
        value = self.base_record[key]
        if key == "title_is_synthetic" and not value:
            raise KeyError(key)
        return value

    def __setitem__(self, key, value):
        if key == "retrieval_score":
            self.retrieval_score = value
            return
        if key == "retrieval_rank":
            self.retrieval_rank = value
            return
        if key == "retrieval_subquestion_indices":
            self.retrieval_subquestion_indices = value
            return
        if self.overrides is None:
            self.overrides = {}
        self.overrides[key] = value

    def get(self, key, default=None):
        if key == "retrieval_score":
            return self.retrieval_score
        if key == "retrieval_rank":
            return self.retrieval_rank
        if key == "retrieval_subquestion_indices":
            return self.retrieval_subquestion_indices
        if self.overrides is not None and key in self.overrides:
            return self.overrides[key]
        if key == "title_entities":
            return default
        if key in {"expanded_entities", "entity_expansions"}:
            return self.base_record.get(key, [])
        if key == "title_is_synthetic":
            return self.base_record.get(key) or default
        return self.base_record.get(key, default)

    def setdefault(self, key, default=None):
        try:
            return self[key]
        except KeyError:
            self[key] = default
            return default

    def as_dict(self):
        record = {
            "sentence_id": self.base_record["sentence_id"],
            "passage_id": self.base_record["passage_id"],
            "passage_title": self.base_record["passage_title"],
            "sentence_index": self.base_record["sentence_index"],
            "text": self.base_record["text"],
            "entities": self.base_record["entities"],
            "expanded_entities": self.base_record.get("expanded_entities", []),
            "entity_expansions": self.base_record.get("entity_expansions", []),
        }
        if self.base_record.get("title_is_synthetic"):
            record["title_is_synthetic"] = True
        record["retrieval_score"] = self.retrieval_score
        record["retrieval_rank"] = self.retrieval_rank
        record["retrieval_subquestion_indices"] = (
            self.retrieval_subquestion_indices
        )
        if self.overrides is not None:
            record.update(self.overrides)
        return record

    def __eq__(self, other):
        if isinstance(other, SelectedSentenceRecord):
            other = other.as_dict()
        return self.as_dict() == other


def build_selected_sentence_record(
    base_record,
    retrieval_score,
    retrieval_rank,
    subquestion_index,
):
    return SelectedSentenceRecord(
        base_record,
        retrieval_score,
        retrieval_rank,
        subquestion_index,
    )


def build_title_representative_sentence_records(
    sentence_records,
    require_unique_raw_title=False,
):
    representatives = {}
    representative_keys = {}
    raw_titles_by_canonical = defaultdict(set)
    for record in sentence_records:
        if record.get("title_is_synthetic"):
            continue
        raw_title = " ".join(str(record.get("passage_title", "")).split())
        canonical_title = normalize_entity(raw_title)
        if not canonical_title:
            continue
        raw_titles_by_canonical[canonical_title].add(raw_title)
        candidate_key = (
            record.get("sentence_index", float("inf")),
            -len(record.get("entities", [])),
            str(record.get("sentence_id", "")),
        )
        if candidate_key < representative_keys.get(
            canonical_title,
            (float("inf"), float("inf"), ""),
        ):
            representatives[canonical_title] = record
            representative_keys[canonical_title] = candidate_key
    if require_unique_raw_title:
        representatives = {
            canonical_title: record
            for canonical_title, record in representatives.items()
            if len(raw_titles_by_canonical[canonical_title]) == 1
        }
    return representatives


def build_entity_title_closure_representative_records(
    sentence_records,
    title_aliases,
):
    representatives = build_title_representative_sentence_records(
        sentence_records,
        require_unique_raw_title=True,
    )
    canonical_targets_by_alias = defaultdict(set)
    for alias, canonical_title in title_aliases:
        normalized_alias = normalize_entity(str(alias))
        if normalized_alias and normalized_alias not in representatives:
            canonical_targets_by_alias[normalized_alias].add(canonical_title)
    for alias, canonical_targets in canonical_targets_by_alias.items():
        if len(canonical_targets) != 1:
            continue
        canonical_title = next(iter(canonical_targets))
        representative = representatives.get(canonical_title)
        if representative is not None:
            representatives[alias] = representative
    return representatives


def inject_entity_title_closure_sentences(
    retrieval_payload,
    subquestions,
    representative_records,
    max_sentences,
    source_rank_limit=1,
    min_title_words=2,
):
    """Add one representative sentence for an identified unretrieved passage.

    A high-ranked relation sentence may expose an entity that uniquely names a
    passage. The representative is inserted into the next retrieval-required
    relation layer without issuing another search.

    Paper correspondence: paragraph "Relation as Recall: Parallel Relation
    Recall", immediately after Eq. `eq:adaptive-relation-recall-budget`.
    """
    if max_sentences is None or max_sentences <= 0 or not subquestions:
        return 0
    selected_by_sentence_id = retrieval_payload["selected_by_sentence_id"]
    selected_titles = {
        normalize_passage_title(record.get("passage_title", ""))
        for record in selected_by_sentence_id.values()
    }
    exact_candidates = []
    exact_candidate_titles = set()
    alias_candidates = []
    alias_candidate_titles = set()
    for source_position, subquestion_result in enumerate(
        retrieval_payload["subquestion_results"]
    ):
        for sentence in subquestion_result.get("top_sentences", []):
            if sentence.get("rank", float("inf")) > source_rank_limit:
                continue
            source_title = normalize_passage_title(sentence.get("passage_title", ""))
            for entity in sentence.get("entities", []):
                entity_key = normalize_entity(str(entity))
                base_record = representative_records.get(entity_key)
                canonical_title = (
                    normalize_passage_title(base_record.get("passage_title", ""))
                    if base_record is not None
                    else ""
                )
                is_alias = entity_key != canonical_title
                if (
                    canonical_title == source_title
                    or canonical_title in selected_titles
                    or canonical_title in exact_candidate_titles
                    or (is_alias and canonical_title in alias_candidate_titles)
                    or base_record is None
                    or len(canonical_title.split()) < min_title_words
                ):
                    continue
                target_position = next(
                    (
                        position
                        for position in range(source_position + 1, len(subquestions))
                        if is_subquestion_retrieval_required(subquestions[position])
                    ),
                    source_position,
                )
                candidate = (
                    canonical_title,
                    target_position,
                    base_record,
                    is_alias,
                    entity_key,
                    source_title,
                    source_position,
                    sentence.get("rank"),
                )
                if is_alias:
                    alias_candidates.append(candidate)
                    alias_candidate_titles.add(canonical_title)
                else:
                    exact_candidates.append(candidate)
                    exact_candidate_titles.add(canonical_title)

    candidates = exact_candidates + [
        candidate
        for candidate in alias_candidates
        if candidate[0] not in exact_candidate_titles
    ]

    injected = 0
    for (
        canonical_title,
        target_position,
        base_record,
        is_alias,
        entity_key,
        source_title,
        source_position,
        source_rank,
    ) in candidates:
        if injected >= max_sentences:
            break
        subquestion = subquestions[target_position]
        subquestion_result = retrieval_payload["subquestion_results"][target_position]
        retrieval_rank = max(
            int(subquestion_result.get("top_n_sentences", 0)),
            len(retrieval_payload["sentence_ids_by_subquestion"][target_position]),
        ) + 1
        selected_record = build_selected_sentence_record(
            base_record,
            retrieval_score=0.0,
            retrieval_rank=retrieval_rank,
            subquestion_index=subquestion["subquestion_index"],
        )
        selected_record["entity_title_closure"] = True
        if is_alias:
            selected_record["entity_title_closure_alias"] = True
            selected_record["entities"] = [entity_key, canonical_title]
            selected_record["expanded_entities"] = []
            selected_record["entity_expansions"] = []
        sentence_id = selected_record["sentence_id"]
        selected_by_sentence_id[sentence_id] = selected_record
        retrieval_payload["sentence_ids_by_subquestion"][target_position].append(
            sentence_id
        )
        subquestion_result.setdefault("entity_title_closure", []).append(
            {
                "canonical_title": canonical_title,
                "passage_title": selected_record["passage_title"],
                "sentence_id": sentence_id,
                "rank": retrieval_rank,
                "source_entity": entity_key,
                "source_title": source_title,
                "source_position": source_position,
                "source_rank": source_rank,
                "is_alias": is_alias,
            }
        )
        selected_titles.add(canonical_title)
        injected += 1
    return injected


def promote_selected_entity_title_closure_sentences(
    retrieval_payload,
    subquestions,
    representative_records,
    max_promotions,
    source_rank_limit=1,
    target_rank_limit=None,
    min_title_words=2,
):
    """Move an already recalled representative into its dependent layer.

    This is the no-duplicate counterpart of
    `inject_entity_title_closure_sentences`: if the target passage is already in
    another layer, reuse its best sentence rather than launching serial recall.

    Paper correspondence: paragraph "Relation as Recall: Parallel Relation
    Recall", immediately after Eq. `eq:adaptive-relation-recall-budget`.
    """
    if max_promotions is None or max_promotions <= 0 or not subquestions:
        return 0

    selected_by_sentence_id = retrieval_payload["selected_by_sentence_id"]
    selected_records_by_title = defaultdict(list)
    for record in selected_by_sentence_id.values():
        target_rank = record.get("retrieval_rank", float("inf"))
        if target_rank_limit is not None and target_rank > target_rank_limit:
            continue
        canonical_title = normalize_passage_title(record.get("passage_title", ""))
        if canonical_title:
            selected_records_by_title[canonical_title].append(record)

    exact_candidates = []
    exact_candidate_titles = set()
    alias_candidates = []
    alias_candidate_titles = set()
    for source_position, subquestion_result in enumerate(
        retrieval_payload["subquestion_results"]
    ):
        target_position = next(
            (
                position
                for position in range(source_position + 1, len(subquestions))
                if is_subquestion_retrieval_required(subquestions[position])
            ),
            None,
        )
        if target_position is None:
            continue
        for sentence in subquestion_result.get("top_sentences", []):
            source_rank = sentence.get("rank", float("inf"))
            if source_rank > source_rank_limit:
                continue
            source_title = normalize_passage_title(sentence.get("passage_title", ""))
            for entity in sentence.get("entities", []):
                entity_key = normalize_entity(str(entity))
                base_record = representative_records.get(entity_key)
                canonical_title = (
                    normalize_passage_title(base_record.get("passage_title", ""))
                    if base_record is not None
                    else ""
                )
                is_alias = entity_key != canonical_title
                if (
                    base_record is None
                    or canonical_title == source_title
                    or canonical_title not in selected_records_by_title
                    or len(canonical_title.split()) < min_title_words
                    or canonical_title in exact_candidate_titles
                    or (is_alias and canonical_title in alias_candidate_titles)
                ):
                    continue
                candidate = (
                    canonical_title,
                    target_position,
                    entity_key,
                    source_title,
                    source_position,
                    source_rank,
                    is_alias,
                )
                if is_alias:
                    alias_candidates.append(candidate)
                    alias_candidate_titles.add(canonical_title)
                else:
                    exact_candidates.append(candidate)
                    exact_candidate_titles.add(canonical_title)

    candidates = exact_candidates + [
        candidate
        for candidate in alias_candidates
        if candidate[0] not in exact_candidate_titles
    ]
    promoted_titles = set()
    promoted = 0
    for (
        canonical_title,
        target_position,
        entity_key,
        source_title,
        source_position,
        source_rank,
        is_alias,
    ) in candidates:
        if promoted >= max_promotions:
            break
        if canonical_title in promoted_titles:
            continue
        target_sentence_ids = retrieval_payload["sentence_ids_by_subquestion"][
            target_position
        ]
        target_sentence_id_set = set(target_sentence_ids)
        records = sorted(
            selected_records_by_title[canonical_title],
            key=lambda record: (
                record.get("retrieval_rank", float("inf")),
                -record.get("retrieval_score", float("-inf")),
                record.get("sentence_index", float("inf")),
                str(record.get("sentence_id", "")),
            ),
        )
        selected_record = next(
            (
                record
                for record in records
                if record["sentence_id"] not in target_sentence_id_set
            ),
            None,
        )
        if selected_record is None:
            continue

        target_subquestion = subquestions[target_position]
        target_subquestion_index = target_subquestion["subquestion_index"]
        sentence_id = selected_record["sentence_id"]
        target_sentence_ids.append(sentence_id)
        retrieval_indices = selected_record.setdefault(
            "retrieval_subquestion_indices", []
        )
        if target_subquestion_index not in retrieval_indices:
            retrieval_indices.append(target_subquestion_index)
        selected_record["entity_title_closure_promotion"] = True
        retrieval_payload["subquestion_results"][target_position].setdefault(
            "entity_title_closure_promotions", []
        ).append(
            {
                "canonical_title": canonical_title,
                "passage_title": selected_record["passage_title"],
                "sentence_id": sentence_id,
                "original_rank": selected_record.get("retrieval_rank"),
                "source_entity": entity_key,
                "source_title": source_title,
                "source_position": source_position,
                "source_rank": source_rank,
                "is_alias": is_alias,
            }
        )
        promoted_titles.add(canonical_title)
        promoted += 1
    return promoted


def top_sentence_entries_from_ranked_indices(
    sentence_records,
    regular_indices,
    regular_scores,
    subquestion_supporting_title=None,
    max_regular_sentences=10,
    include_supporting_title_diagnostics=False,
    supporting_ranked=None,
):
    top_sentences = [
        build_top_sentence_output_entry(
            rank,
            score,
            sentence_records[int(sentence_idx)],
            subquestion_supporting_title=subquestion_supporting_title,
        )
        for rank, (sentence_idx, score) in enumerate(
            zip(
                regular_indices[:max_regular_sentences],
                regular_scores[:max_regular_sentences],
            ),
            start=1,
        )
    ]

    if (
        subquestion_supporting_title is None
        or not include_supporting_title_diagnostics
        or not supporting_ranked
    ):
        return top_sentences

    regular_index_set = set(regular_indices[:max_regular_sentences])
    top_sentences.extend(
        build_top_sentence_output_entry(
            supporting_rank,
            supporting_score,
            sentence_records[sentence_idx],
            subquestion_supporting_title=subquestion_supporting_title,
        )
        for supporting_rank, sentence_idx, supporting_score in supporting_ranked
        if sentence_idx not in regular_index_set
    )
    return top_sentences


def supporting_ranked_from_scores(
    scores,
    sentence_records,
    subquestion_supporting_title=None,
    regular_indices=None,
):
    if subquestion_supporting_title is None:
        return []
    regular_index_set = set(regular_indices or [])
    supporting_indices = [
        sentence_idx
        for sentence_idx, record in enumerate(sentence_records)
        if sentence_idx not in regular_index_set
        and record["passage_title"] == subquestion_supporting_title
    ]
    supporting_ranked = []
    for sentence_idx in supporting_indices:
        supporting_score = scores[sentence_idx]
        supporting_rank = int(np.count_nonzero(scores > supporting_score) + 1)
        supporting_ranked.append((supporting_rank, sentence_idx, supporting_score))
    supporting_ranked.sort(key=lambda item: (item[0], item[1]))
    return supporting_ranked


def supporting_ranked_from_torch_scores(
    scores,
    sentence_records,
    subquestion_supporting_title=None,
    regular_indices=None,
):
    if subquestion_supporting_title is None:
        return []
    import torch

    regular_index_set = set(regular_indices or [])
    supporting_indices = [
        sentence_idx
        for sentence_idx, record in enumerate(sentence_records)
        if sentence_idx not in regular_index_set
        and record["passage_title"] == subquestion_supporting_title
    ]
    if not supporting_indices:
        return []
    supporting_index_tensor = torch.as_tensor(
        supporting_indices,
        dtype=torch.long,
        device=scores.device,
    )
    supporting_scores = scores.index_select(0, supporting_index_tensor)
    supporting_ranks = (
        (scores.unsqueeze(0) > supporting_scores.unsqueeze(1)).sum(dim=1) + 1
    )
    supporting_scores_cpu = supporting_scores.detach().cpu().numpy()
    supporting_ranks_cpu = supporting_ranks.detach().cpu().numpy()
    supporting_ranked = [
        (int(rank), int(sentence_idx), float(score))
        for sentence_idx, rank, score in zip(
            supporting_indices,
            supporting_ranks_cpu,
            supporting_scores_cpu,
        )
    ]
    supporting_ranked.sort(key=lambda item: (item[0], item[1]))
    return supporting_ranked


def resolve_subquestion_top_n(
    top_n_sentences_per_subquestion,
    subquestion_index,
    question_text=None,
    dynamic_by_placeholder=False,
    retrieval_required=True,
    non_retrieval_top_n=None,
):
    """Evaluate the adaptive per-relation recall budget N_k.

    Aggregate relations may receive zero; placeholder relations receive the
    large budget; known-entity relations receive the small budget.

    Paper correspondence: paragraph "Relation as Recall: Parallel Relation
    Recall", Eq. `eq:adaptive-relation-recall-budget`.
    """
    if retrieval_required is False and non_retrieval_top_n is not None:
        return non_retrieval_top_n
    if dynamic_by_placeholder:
        if len(top_n_sentences_per_subquestion) != 2:
            raise ValueError(
                "dynamic top-n by placeholder requires exactly two values: "
                "[no_placeholder_top_n, placeholder_top_n]"
            )
        if count_previous_placeholders(question_text, subquestion_index) > 0:
            return top_n_sentences_per_subquestion[1]
        return top_n_sentences_per_subquestion[0]
    list_index = min(subquestion_index, len(top_n_sentences_per_subquestion) - 1)
    return top_n_sentences_per_subquestion[list_index]


def is_subquestion_retrieval_required(subquestion):
    if subquestion.get("retrieval_required") is not False:
        return True
    if subquestion.get("type") != "aggregate":
        return True
    return False


def prepare_question_retrieval_payload(
    subquestions,
    sentence_records,
    sentence_embeddings,
    embedding_model,
    top_n_sentences_per_subquestion=(5,),
    dynamic_top_n_sentences_by_placeholder=False,
    normalize_placeholder_queries_for_embedding=False,
    non_retrieval_subquestion_top_n=None,
    first_subquestion_query_instruction=DEFAULT_FIRST_SUBQUESTION_QUERY_INSTRUCTION,
    followup_subquestion_query_instruction=DEFAULT_FOLLOWUP_SUBQUESTION_QUERY_INSTRUCTION,
    include_supporting_title_diagnostics=False,
    timing=None,
):
    selected_by_sentence_id = {}
    sentence_ids_by_subquestion = []
    subquestion_results = []

    for subquestion in subquestions:
        subquestion_supporting_title = subquestion.get("supporting_title")
        query_instruction = resolve_subquestion_query_instruction(
            subquestion["subquestion_index"],
            first_subquestion_query_instruction=first_subquestion_query_instruction,
            followup_subquestion_query_instruction=followup_subquestion_query_instruction,
        )
        subquestion_top_n = resolve_subquestion_top_n(
            top_n_sentences_per_subquestion,
            subquestion["subquestion_index"],
            question_text=subquestion["question"],
            dynamic_by_placeholder=dynamic_top_n_sentences_by_placeholder,
            retrieval_required=is_subquestion_retrieval_required(subquestion),
            non_retrieval_top_n=non_retrieval_subquestion_top_n,
        )
        if subquestion_top_n <= 0:
            subquestion_results.append(
                build_empty_subquestion_retrieval_result(
                    subquestion,
                    query_instruction,
                    subquestion_top_n,
                )
            )
            sentence_ids_by_subquestion.append([])
            continue
        embedding_question = subquestion["question"]
        if normalize_placeholder_queries_for_embedding:
            embedding_question = normalize_placeholder_query_for_embedding(
                embedding_question
            )
        query_embedding_time_before = (
            timing.get("question_query_embeddings_time_sec", 0.0)
            if timing is not None
            else 0.0
        )
        search_started = time.perf_counter()
        scores = score_subquestion_sentences(
            embedding_question,
            sentence_embeddings,
            embedding_model,
            query_instruction=query_instruction,
            timing=timing,
        )
        indices = top_n_indices(scores, subquestion_top_n)
        top_scores = scores[indices]
        supporting_ranked = (
            supporting_ranked_from_scores(
                scores,
                sentence_records,
                subquestion_supporting_title=subquestion_supporting_title,
                regular_indices=indices[:10],
            )
            if include_supporting_title_diagnostics
            else None
        )
        if timing is not None:
            query_embedding_elapsed = (
                timing.get("question_query_embeddings_time_sec", 0.0)
                - query_embedding_time_before
            )
            timing["question_retrieval_search_time_sec"] = timing.get(
                "question_retrieval_search_time_sec", 0.0
            ) + max(
                0.0,
                time.perf_counter() - search_started - query_embedding_elapsed,
            )
        top_sentences = top_sentence_entries_from_ranked_indices(
            sentence_records,
            indices,
            top_scores,
            subquestion_supporting_title=subquestion_supporting_title,
            supporting_ranked=supporting_ranked,
            include_supporting_title_diagnostics=(
                include_supporting_title_diagnostics
            ),
        )
        subquestion_sentence_ids = []

        for rank, sentence_idx in enumerate(indices, start=1):
            base_record = sentence_records[sentence_idx]
            sentence_id = base_record["sentence_id"]
            retrieval_score = float(top_scores[rank - 1])
            existing_record = selected_by_sentence_id.get(sentence_id)
            if existing_record is None:
                selected_by_sentence_id[sentence_id] = build_selected_sentence_record(
                    base_record,
                    retrieval_score,
                    rank,
                    subquestion["subquestion_index"],
                )
            else:
                existing_record.setdefault("retrieval_subquestion_indices", [])
                if (
                    subquestion["subquestion_index"]
                    not in existing_record["retrieval_subquestion_indices"]
                ):
                    existing_record["retrieval_subquestion_indices"].append(
                        subquestion["subquestion_index"]
                    )
                if retrieval_score > existing_record.get("retrieval_score", float("-inf")):
                    existing_record["retrieval_score"] = retrieval_score
                    existing_record["retrieval_rank"] = rank
            subquestion_sentence_ids.append(sentence_id)

        subquestion_results.append(
            {
                "subquestion_index": subquestion["subquestion_index"],
                "subquestion": subquestion["question"],
                "paragraph_support_idx": subquestion.get("paragraph_support_idx"),
                "supporting_title": subquestion_supporting_title,
                "query_instruction": query_instruction,
                "top_n_sentences": subquestion_top_n,
                "retrieval_required": is_subquestion_retrieval_required(subquestion),
                "type": subquestion.get("type"),
                "top_sentences": top_sentences,
            }
        )
        sentence_ids_by_subquestion.append(subquestion_sentence_ids)

    return {
        "selected_by_sentence_id": selected_by_sentence_id,
        "sentence_ids_by_subquestion": sentence_ids_by_subquestion,
        "subquestion_results": subquestion_results,
    }


def build_empty_subquestion_retrieval_result(
    subquestion,
    query_instruction,
    top_n_sentences,
):
    return {
        "subquestion_index": subquestion["subquestion_index"],
        "subquestion": subquestion["question"],
        "paragraph_support_idx": subquestion.get("paragraph_support_idx"),
        "supporting_title": subquestion.get("supporting_title"),
        "query_instruction": query_instruction,
        "top_n_sentences": top_n_sentences,
        "retrieval_required": is_subquestion_retrieval_required(subquestion),
        "type": subquestion.get("type"),
        "top_sentences": [],
    }


def build_question_retrieval_jobs(
    question_items,
    top_n_sentences_per_subquestion=(5,),
    dynamic_top_n_sentences_by_placeholder=False,
    normalize_placeholder_queries_for_embedding=False,
    non_retrieval_subquestion_top_n=None,
    first_subquestion_query_instruction=DEFAULT_FIRST_SUBQUESTION_QUERY_INSTRUCTION,
    followup_subquestion_query_instruction=DEFAULT_FOLLOWUP_SUBQUESTION_QUERY_INSTRUCTION,
    query_timings=None,
):
    """Create one independent recall job for every evidence-bearing relation.

    Keeping a separate payload/layer per q_k implements S_k; y_k=False jobs are
    materialized as empty layers when N_k=0.

    Paper correspondence: paragraph "Relation as Recall: Parallel Relation
    Recall", Eqs. `eq:parallel-relation-recall` and
    `eq:adaptive-relation-recall-budget`.
    """
    jobs = []
    payloads = []
    for question_index, (sample, subquestions) in enumerate(question_items):
        payload_started = time.perf_counter()
        payload = {
            "selected_by_sentence_id": {},
            "sentence_ids_by_subquestion": [[] for _ in subquestions],
            "subquestion_results": [None for _ in subquestions],
        }
        payloads.append(payload)
        for subquestion_position, subquestion in enumerate(subquestions):
            query_instruction = resolve_subquestion_query_instruction(
                subquestion["subquestion_index"],
                first_subquestion_query_instruction=first_subquestion_query_instruction,
                followup_subquestion_query_instruction=(
                    followup_subquestion_query_instruction
                ),
            )
            subquestion_top_n = resolve_subquestion_top_n(
                top_n_sentences_per_subquestion,
                subquestion["subquestion_index"],
                question_text=subquestion["question"],
                dynamic_by_placeholder=dynamic_top_n_sentences_by_placeholder,
                retrieval_required=is_subquestion_retrieval_required(subquestion),
                non_retrieval_top_n=non_retrieval_subquestion_top_n,
            )
            if subquestion_top_n <= 0:
                payload["subquestion_results"][subquestion_position] = (
                    build_empty_subquestion_retrieval_result(
                        subquestion,
                        query_instruction,
                        subquestion_top_n,
                    )
                )
                continue
            embedding_question = subquestion["question"]
            if normalize_placeholder_queries_for_embedding:
                embedding_question = normalize_placeholder_query_for_embedding(
                    embedding_question
                )
            query_text = (
                f"{query_instruction}{embedding_question}"
                if query_instruction
                else embedding_question
            )
            jobs.append(
                {
                    "question_index": question_index,
                    "subquestion_position": subquestion_position,
                    "subquestion": subquestion,
                    "query_instruction": query_instruction,
                    "query_text": query_text,
                    "top_n": subquestion_top_n,
                }
            )
        add_retrieval_query_timing(
            query_timings,
            question_index,
            "question_retrieval_payloads_time_sec",
            time.perf_counter() - payload_started,
        )
    return jobs, payloads


def add_retrieval_job_results_to_payload(
    payload,
    job,
    indices,
    retrieved_scores_by_index,
    sentence_records,
    include_supporting_title_diagnostics=False,
    supporting_ranked=None,
    retrieved_score_values=None,
):
    subquestion = job["subquestion"]
    subquestion_position = job["subquestion_position"]
    subquestion_supporting_title = subquestion.get("supporting_title")
    if retrieved_score_values is None:
        top_sentences = top_sentence_entries_from_retrieved_scores(
            sentence_records,
            regular_indices=indices,
            retrieved_scores_by_index=retrieved_scores_by_index,
            subquestion_supporting_title=subquestion_supporting_title,
            include_supporting_title_diagnostics=include_supporting_title_diagnostics,
            supporting_ranked=supporting_ranked,
        )
        ranked_items = (
            (sentence_idx, retrieved_scores_by_index[sentence_idx])
            for sentence_idx in indices
        )
    else:
        top_sentences = top_sentence_entries_from_ranked_indices(
            sentence_records,
            indices,
            retrieved_score_values,
            subquestion_supporting_title=subquestion_supporting_title,
            include_supporting_title_diagnostics=include_supporting_title_diagnostics,
            supporting_ranked=supporting_ranked,
        )
        ranked_items = zip(indices, retrieved_score_values)
    subquestion_sentence_ids = []
    selected_by_sentence_id = payload["selected_by_sentence_id"]
    subquestion_index = subquestion["subquestion_index"]

    for rank, (sentence_idx, retrieval_score) in enumerate(ranked_items, start=1):
        sentence_idx = int(sentence_idx)
        base_record = sentence_records[sentence_idx]
        sentence_id = base_record["sentence_id"]
        retrieval_score = float(retrieval_score)
        existing_record = selected_by_sentence_id.get(sentence_id)
        if existing_record is None:
            selected_by_sentence_id[sentence_id] = build_selected_sentence_record(
                base_record,
                retrieval_score,
                rank,
                subquestion_index,
            )
        else:
            existing_record.setdefault("retrieval_subquestion_indices", [])
            if (
                subquestion_index
                not in existing_record["retrieval_subquestion_indices"]
            ):
                    existing_record["retrieval_subquestion_indices"].append(
                        subquestion_index
                    )
            if retrieval_score > existing_record.get("retrieval_score", float("-inf")):
                existing_record["retrieval_score"] = retrieval_score
                existing_record["retrieval_rank"] = rank
        subquestion_sentence_ids.append(sentence_id)

    payload["subquestion_results"][subquestion_position] = {
        "subquestion_index": subquestion["subquestion_index"],
        "subquestion": subquestion["question"],
        "paragraph_support_idx": subquestion.get("paragraph_support_idx"),
        "supporting_title": subquestion_supporting_title,
        "query_instruction": job["query_instruction"],
        "top_n_sentences": job["top_n"],
        "retrieval_required": is_subquestion_retrieval_required(subquestion),
        "type": subquestion.get("type"),
        "top_sentences": top_sentences,
    }
    payload["sentence_ids_by_subquestion"][
        subquestion_position
    ] = subquestion_sentence_ids


def materialize_retrieval_payloads_from_batch_results(
    jobs,
    batch_results,
    payloads,
    sentence_records,
    query_batch_size,
    include_supporting_title_diagnostics=False,
    query_timings=None,
):
    gc_was_enabled = gc.isenabled()
    if gc_was_enabled:
        gc.disable()
    try:
        materialize_batches = progress_iter(
            enumerate(batch_results),
            total=len(batch_results),
            desc="Question retrieval payloads",
            unit="batch",
            position=0,
        )
        for batch_index, row_results in materialize_batches:
            batch_start = batch_index * query_batch_size
            batch_jobs = jobs[batch_start : batch_start + query_batch_size]
            for job, row_result in zip(batch_jobs, row_results):
                indices, top_values, supporting_ranked = row_result
                materialization_started = time.perf_counter()
                add_retrieval_job_results_to_payload(
                    payloads[job["question_index"]],
                    job,
                    indices,
                    None,
                    sentence_records,
                    include_supporting_title_diagnostics=(
                        include_supporting_title_diagnostics
                    ),
                    supporting_ranked=supporting_ranked,
                    retrieved_score_values=top_values,
                )
                add_retrieval_query_timing(
                    query_timings,
                    job["question_index"],
                    "question_retrieval_payloads_time_sec",
                    time.perf_counter() - materialization_started,
                )
    finally:
        if gc_was_enabled:
            gc.enable()
    return payloads


def compute_torch_search_batch_results(
    batch_jobs,
    query_embeddings,
    torch_sentence_embeddings,
    sentence_records,
    device,
    include_supporting_title_diagnostics=False,
):
    import torch

    query_tensor = torch.as_tensor(
        query_embeddings,
        dtype=torch.float32,
        device=device,
    )
    batch_scores = query_tensor @ torch_sentence_embeddings.T
    row_results = []
    if include_supporting_title_diagnostics:
        for row_index, job in enumerate(batch_jobs):
            indices, top_values = top_n_indices_from_torch_scores(
                batch_scores[row_index],
                job["top_n"],
            )
            supporting_ranked = supporting_ranked_from_torch_scores(
                batch_scores[row_index],
                sentence_records,
                subquestion_supporting_title=job["subquestion"].get(
                    "supporting_title"
                ),
                regular_indices=indices[:10],
            )
            row_results.append((indices, top_values, supporting_ranked))
    else:
        row_indices_by_top_n = defaultdict(list)
        for row_index, job in enumerate(batch_jobs):
            row_indices_by_top_n[job["top_n"]].append(row_index)
        top_results_by_row = {}
        for top_n, row_indices in row_indices_by_top_n.items():
            if top_n <= 0:
                empty_indices = []
                empty_values = np.asarray([], dtype=np.float32)
                for row_index in row_indices:
                    top_results_by_row[row_index] = (
                        empty_indices,
                        empty_values,
                    )
                continue
            top_n = min(top_n, batch_scores.shape[1])
            row_index_tensor = torch.as_tensor(
                row_indices,
                dtype=torch.long,
                device=device,
            )
            selected_scores = batch_scores.index_select(0, row_index_tensor)
            top_values, top_indices = torch.topk(
                selected_scores,
                k=top_n,
                largest=True,
                sorted=True,
            )
            top_indices_cpu = top_indices.detach().cpu().numpy()
            top_values_cpu = top_values.detach().cpu().numpy()
            for offset, row_index in enumerate(row_indices):
                top_results_by_row[row_index] = (
                    top_indices_cpu[offset].tolist(),
                    top_values_cpu[offset],
                )
        for row_index in range(len(batch_jobs)):
            indices, top_values = top_results_by_row[row_index]
            row_results.append((indices, top_values, None))
    del query_tensor, batch_scores
    return row_results


def search_question_retrieval_batches_worker(
    worker_index,
    device,
    sentence_embeddings,
    sentence_records,
    include_supporting_title_diagnostics,
    task_queue,
    result_queue,
):
    try:
        import torch

        print(
            "Question retrieval: moving sentence embeddings to "
            f"{device} for search worker...",
            flush=True,
        )
        torch_sentence_embeddings = torch.as_tensor(
            sentence_embeddings,
            dtype=torch.float32,
            device=device,
        )
        print(
            "Question retrieval: sentence embeddings are ready on "
            f"{device}.",
            flush=True,
        )
        result_queue.put(("ready", worker_index, device))
        search_progress = progress_iter(
            desc=f"Question retrieval batches {device}",
            unit="batch",
            position=worker_index + 1,
            leave=False,
        )
        while True:
            task = task_queue.get()
            if task is None:
                break
            batch_index, batch_jobs, query_embeddings = task
            batch_started = time.perf_counter()
            row_results = compute_torch_search_batch_results(
                batch_jobs,
                query_embeddings,
                torch_sentence_embeddings,
                sentence_records,
                device=device,
                include_supporting_title_diagnostics=(
                    include_supporting_title_diagnostics
                ),
            )
            result_queue.put(
                (
                    "result",
                    batch_index,
                    row_results,
                    batch_started,
                )
            )
            search_progress.update(1)
        search_progress.close()
    except BaseException as exc:
        result_queue.put(("error", worker_index, repr(exc)))
        raise


def run_question_retrieval_search_multi_device(
    jobs,
    query_embeddings,
    sentence_embeddings,
    sentence_records,
    search_devices,
    query_batch_size=16,
    include_supporting_title_diagnostics=False,
    return_batch_timings=False,
):
    search_devices = normalize_search_devices(search_devices)
    if len(search_devices) < 2:
        raise ValueError("Multi-device search requires at least two devices.")
    query_batch_size = max(1, query_batch_size or 1)
    batches = [
        (
            batch_index,
            jobs[start : start + query_batch_size],
            query_embeddings[start : start + query_batch_size],
        )
        for batch_index, start in enumerate(range(0, len(jobs), query_batch_size))
    ]

    context = mp.get_context("spawn")
    task_queue = context.Queue()
    result_queue = context.Queue()

    processes = []
    for worker_index, device in enumerate(search_devices):
        process = context.Process(
            target=search_question_retrieval_batches_worker,
            args=(
                worker_index,
                device,
                sentence_embeddings,
                sentence_records,
                include_supporting_title_diagnostics,
                task_queue,
                result_queue,
            ),
        )
        process.start()
        processes.append(process)

    results_by_batch = {}
    timings_by_batch = {}
    try:
        ready_workers = set()
        while len(ready_workers) < len(processes):
            try:
                message = result_queue.get(timeout=0.5)
            except queue.Empty:
                failed = [
                    process.exitcode
                    for process in processes
                    if process.exitcode not in (None, 0)
                ]
                if failed:
                    raise RuntimeError(
                        "Question retrieval search worker failed with "
                        f"exit codes: {failed}"
                    )
                continue
            message_type = message[0]
            if message_type == "error":
                _message_type, worker_index, error = message
                raise RuntimeError(
                    "Question retrieval search worker "
                    f"{worker_index} failed: {error}"
                )
            if message_type != "ready":
                raise RuntimeError(
                    "Unexpected question retrieval search worker message "
                    f"before ready: {message_type!r}"
                )
            _message_type, worker_index, _device = message
            ready_workers.add(worker_index)
        for batch in batches:
            task_queue.put(batch)
        for _device in search_devices:
            task_queue.put(None)
        with progress_iter(
            total=len(batches),
            desc=f"Question retrieval search ({', '.join(search_devices)})",
            unit="batch",
            position=0,
        ) as search_progress:
            while len(results_by_batch) < len(batches):
                try:
                    message = result_queue.get(timeout=0.5)
                except queue.Empty:
                    failed = [
                        process.exitcode
                        for process in processes
                        if process.exitcode not in (None, 0)
                    ]
                    if failed:
                        raise RuntimeError(
                            "Question retrieval search worker failed with "
                            f"exit codes: {failed}"
                        )
                    continue
                message_type = message[0]
                if message_type == "error":
                    _message_type, worker_index, error = message
                    raise RuntimeError(
                        "Question retrieval search worker "
                        f"{worker_index} failed: {error}"
                    )
                _message_type, batch_index, row_results, batch_started = message
                results_by_batch[batch_index] = row_results
                timings_by_batch[batch_index] = (
                    batch_started,
                    time.perf_counter(),
                )
                search_progress.update(1)
    except BaseException:
        for process in processes:
            if process.is_alive():
                process.terminate()
        for process in processes:
            process.join()
        raise

    join_completed_workers(processes, "Question retrieval search")
    ordered_results = [
        results_by_batch[batch_index]
        for batch_index in range(len(batches))
    ]
    if return_batch_timings:
        return ordered_results, [
            timings_by_batch[batch_index] for batch_index in range(len(batches))
        ]
    return ordered_results


def prepare_question_retrieval_payloads_batched(
    question_items,
    sentence_records,
    sentence_embeddings,
    embedding_model,
    embedding_model_name=None,
    top_n_sentences_per_subquestion=(5,),
    dynamic_top_n_sentences_by_placeholder=False,
    normalize_placeholder_queries_for_embedding=False,
    non_retrieval_subquestion_top_n=None,
    first_subquestion_query_instruction=DEFAULT_FIRST_SUBQUESTION_QUERY_INSTRUCTION,
    followup_subquestion_query_instruction=DEFAULT_FOLLOWUP_SUBQUESTION_QUERY_INSTRUCTION,
    query_batch_size=16,
    query_embedding_devices=None,
    embedding_torch_dtype=None,
    embedding_local_files_only=False,
    search_device=None,
    include_supporting_title_diagnostics=False,
    timing=None,
    query_timings=None,
):
    """Encode and search all relation layers independently in parallel batches.

    Normalized query and sentence embeddings are scored by matrix dot product;
    each row is truncated to its own N_k and retained as a distinct S_k.

    Paper correspondence: paragraph "Relation as Recall: Parallel Relation
    Recall", Eq. `eq:parallel-relation-recall`.
    """
    jobs, payloads = build_question_retrieval_jobs(
        question_items,
        top_n_sentences_per_subquestion=top_n_sentences_per_subquestion,
        dynamic_top_n_sentences_by_placeholder=dynamic_top_n_sentences_by_placeholder,
        normalize_placeholder_queries_for_embedding=(
            normalize_placeholder_queries_for_embedding
        ),
        non_retrieval_subquestion_top_n=non_retrieval_subquestion_top_n,
        first_subquestion_query_instruction=first_subquestion_query_instruction,
        followup_subquestion_query_instruction=followup_subquestion_query_instruction,
        query_timings=query_timings,
    )
    if not jobs:
        return payloads
    query_batch_size = max(1, query_batch_size or 1)
    query_embedding_devices = normalize_embedding_devices(query_embedding_devices)
    search_devices = normalize_search_devices(search_device)
    use_multi_device_query_embedding = len(query_embedding_devices) > 1
    use_multi_device_search = len(search_devices) > 1
    precomputed_query_embeddings = None
    if use_multi_device_query_embedding:
        embedding_started = time.perf_counter()
        encode_kwargs = {
            "embedding_model_name": embedding_model_name,
            "devices": query_embedding_devices,
            "batch_size": query_batch_size,
            "torch_dtype": embedding_torch_dtype,
            "local_files_only": embedding_local_files_only,
        }
        if query_timings is not None:
            encode_kwargs["return_batch_timings"] = True
        encoded_queries = encode_query_embeddings_multi_device(
            [job["query_text"] for job in jobs],
            **encode_kwargs,
        )
        if query_timings is None:
            precomputed_query_embeddings = encoded_queries
        else:
            precomputed_query_embeddings, embedding_batch_timings = encoded_queries
            for batch_index, duration in enumerate(embedding_batch_timings):
                batch_start = batch_index * query_batch_size
                add_batch_retrieval_query_timing(
                    query_timings,
                    jobs[batch_start : batch_start + query_batch_size],
                    "question_query_embeddings_time_sec",
                    duration,
                )
        if timing is not None:
            timing["question_query_embeddings_time_sec"] = timing.get(
                "question_query_embeddings_time_sec", 0.0
            ) + (time.perf_counter() - embedding_started)
    elif embedding_model is None:
        raise ValueError("embedding_model is required for single-device query retrieval.")
    elif use_multi_device_search:
        query_batches = []
        query_starts = progress_iter(
            range(0, len(jobs), query_batch_size),
            total=math.ceil(len(jobs) / query_batch_size),
            desc="Question query embeddings",
            unit="batch",
            position=0,
        )
        for start in query_starts:
            batch_jobs = jobs[start : start + query_batch_size]
            embedding_started = time.perf_counter()
            query_embeddings = embedding_model.encode(
                [job["query_text"] for job in batch_jobs],
                batch_size=query_batch_size,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            embedding_elapsed = time.perf_counter() - embedding_started
            add_batch_retrieval_query_timing(
                query_timings,
                batch_jobs,
                "question_query_embeddings_time_sec",
                embedding_elapsed,
            )
            if timing is not None:
                timing["question_query_embeddings_time_sec"] = timing.get(
                    "question_query_embeddings_time_sec", 0.0
                ) + embedding_elapsed
            query_embeddings = np.asarray(query_embeddings, dtype=np.float32)
            if query_embeddings.ndim == 1:
                query_embeddings = query_embeddings.reshape(1, -1)
            query_batches.append(query_embeddings)
        precomputed_query_embeddings = np.vstack(query_batches)

    if use_multi_device_search:
        search_started = time.perf_counter()
        search_kwargs = {
            "query_batch_size": query_batch_size,
            "include_supporting_title_diagnostics": (
                include_supporting_title_diagnostics
            ),
        }
        if query_timings is not None:
            search_kwargs["return_batch_timings"] = True
        search_output = run_question_retrieval_search_multi_device(
            jobs,
            precomputed_query_embeddings,
            sentence_embeddings,
            sentence_records,
            search_devices,
            **search_kwargs,
        )
        if query_timings is None:
            batch_results = search_output
        else:
            batch_results, search_batch_timings = search_output
            for batch_index, duration in enumerate(search_batch_timings):
                batch_start = batch_index * query_batch_size
                add_batch_retrieval_query_timing(
                    query_timings,
                    jobs[batch_start : batch_start + query_batch_size],
                    "question_retrieval_search_time_sec",
                    duration,
                )
        if timing is not None:
            timing["question_retrieval_search_time_sec"] = timing.get(
                "question_retrieval_search_time_sec", 0.0
            ) + (time.perf_counter() - search_started)
        return materialize_retrieval_payloads_from_batch_results(
            jobs,
            batch_results,
            payloads,
            sentence_records,
            query_batch_size=query_batch_size,
            include_supporting_title_diagnostics=(
                include_supporting_title_diagnostics
            ),
            query_timings=query_timings,
        )

    torch_sentence_embeddings = None
    torch = None
    if search_devices:
        search_setup_started = time.perf_counter()
        search_device = search_devices[0]
        import torch as torch_module

        torch = torch_module
        print(
            "Question retrieval: moving sentence embeddings to "
            f"{search_device} for batched search...",
            flush=True,
        )
        torch_sentence_embeddings = torch.as_tensor(
            sentence_embeddings,
            dtype=torch.float32,
            device=search_device,
        )
        print(
            "Question retrieval: sentence embeddings are ready on "
            f"{search_device}; running {math.ceil(len(jobs) / query_batch_size)} "
            f"batch(es).",
            flush=True,
        )
        if timing is not None:
            timing["question_retrieval_search_time_sec"] = timing.get(
                "question_retrieval_search_time_sec", 0.0
            ) + (time.perf_counter() - search_setup_started)
    else:
        print(
            "Question retrieval: running "
            f"{math.ceil(len(jobs) / query_batch_size)} CPU batch(es).",
            flush=True,
        )

    starts = range(0, len(jobs), query_batch_size)
    starts = progress_iter(
        starts,
        total=math.ceil(len(jobs) / query_batch_size),
        desc="Question retrieval batches",
        unit="batch",
        position=0,
    )
    for start in starts:
        batch_jobs = jobs[start : start + query_batch_size]
        if precomputed_query_embeddings is not None:
            query_embeddings = precomputed_query_embeddings[
                start : start + len(batch_jobs)
            ]
        else:
            query_texts = [job["query_text"] for job in batch_jobs]
            embedding_started = time.perf_counter()
            query_embeddings = embedding_model.encode(
                query_texts,
                batch_size=query_batch_size,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            embedding_elapsed = time.perf_counter() - embedding_started
            add_batch_retrieval_query_timing(
                query_timings,
                batch_jobs,
                "question_query_embeddings_time_sec",
                embedding_elapsed,
            )
            if timing is not None:
                timing["question_query_embeddings_time_sec"] = timing.get(
                    "question_query_embeddings_time_sec", 0.0
                ) + embedding_elapsed
            query_embeddings = np.asarray(query_embeddings, dtype=np.float32)
            if query_embeddings.ndim == 1:
                query_embeddings = query_embeddings.reshape(1, -1)

        search_started = time.perf_counter()
        payload_materialization_time = 0.0
        if torch_sentence_embeddings is not None:
            query_tensor = torch.as_tensor(
                query_embeddings,
                dtype=torch.float32,
                device=search_device,
            )
            # Paper Eq. `eq:parallel-relation-recall`: one dot-product score
            # row per q_k, followed by the layer-specific Top_{N_k} below.
            batch_scores = query_tensor @ torch_sentence_embeddings.T
            if include_supporting_title_diagnostics:
                for row_index, job in enumerate(batch_jobs):
                    indices, _top_values = top_n_indices_from_torch_scores(
                        batch_scores[row_index],
                        job["top_n"],
                    )
                    score_row = batch_scores[row_index]
                    supporting_ranked = supporting_ranked_from_torch_scores(
                        score_row,
                        sentence_records,
                        subquestion_supporting_title=job["subquestion"].get(
                            "supporting_title"
                        ),
                        regular_indices=indices[:10],
                    )
                    materialization_started = time.perf_counter()
                    add_retrieval_job_results_to_payload(
                        payloads[job["question_index"]],
                        job,
                        indices,
                        None,
                        sentence_records,
                        include_supporting_title_diagnostics=True,
                        supporting_ranked=supporting_ranked,
                        retrieved_score_values=_top_values,
                    )
                    materialization_elapsed = (
                        time.perf_counter() - materialization_started
                    )
                    payload_materialization_time += materialization_elapsed
                    add_retrieval_query_timing(
                        query_timings,
                        job["question_index"],
                        "question_retrieval_payloads_time_sec",
                        materialization_elapsed,
                    )
            else:
                row_indices_by_top_n = defaultdict(list)
                for row_index, job in enumerate(batch_jobs):
                    row_indices_by_top_n[job["top_n"]].append(row_index)
                top_results_by_row = {}
                for top_n, row_indices in row_indices_by_top_n.items():
                    if top_n <= 0:
                        empty_indices = []
                        empty_values = np.asarray([], dtype=np.float32)
                        for row_index in row_indices:
                            top_results_by_row[row_index] = (
                                empty_indices,
                                empty_values,
                            )
                        continue
                    top_n = min(top_n, batch_scores.shape[1])
                    row_index_tensor = torch.as_tensor(
                        row_indices,
                        dtype=torch.long,
                        device=search_device,
                    )
                    selected_scores = batch_scores.index_select(0, row_index_tensor)
                    top_values, top_indices = torch.topk(
                        selected_scores,
                        k=top_n,
                        largest=True,
                        sorted=True,
                    )
                    top_indices_cpu = top_indices.detach().cpu().numpy()
                    top_values_cpu = top_values.detach().cpu().numpy()
                    for offset, row_index in enumerate(row_indices):
                        top_results_by_row[row_index] = (
                            top_indices_cpu[offset].tolist(),
                            top_values_cpu[offset],
                        )
                for row_index, job in enumerate(batch_jobs):
                    indices, _top_values = top_results_by_row[row_index]
                    materialization_started = time.perf_counter()
                    add_retrieval_job_results_to_payload(
                        payloads[job["question_index"]],
                        job,
                        indices,
                        None,
                        sentence_records,
                        include_supporting_title_diagnostics=False,
                        supporting_ranked=None,
                        retrieved_score_values=_top_values,
                    )
                    materialization_elapsed = (
                        time.perf_counter() - materialization_started
                    )
                    payload_materialization_time += materialization_elapsed
                    add_retrieval_query_timing(
                        query_timings,
                        job["question_index"],
                        "question_retrieval_payloads_time_sec",
                        materialization_elapsed,
                    )
            del query_tensor, batch_scores
        else:
            # CPU implementation of the same independent S_k score matrix in
            # Paper Eq. `eq:parallel-relation-recall`.
            batch_scores = query_embeddings @ sentence_embeddings.T
            for row_index, job in enumerate(batch_jobs):
                scores = np.asarray(batch_scores[row_index], dtype=np.float32)
                indices = top_n_indices(scores, job["top_n"])
                top_scores = scores[indices]
                supporting_ranked = (
                    supporting_ranked_from_scores(
                        scores,
                        sentence_records,
                        subquestion_supporting_title=job["subquestion"].get(
                            "supporting_title"
                        ),
                        regular_indices=indices[:10],
                    )
                    if include_supporting_title_diagnostics
                    else None
                )
                materialization_started = time.perf_counter()
                add_retrieval_job_results_to_payload(
                    payloads[job["question_index"]],
                    job,
                    indices,
                    None,
                    sentence_records,
                    include_supporting_title_diagnostics=(
                        include_supporting_title_diagnostics
                    ),
                    supporting_ranked=supporting_ranked,
                    retrieved_score_values=top_scores,
                )
                materialization_elapsed = (
                    time.perf_counter() - materialization_started
                )
                payload_materialization_time += materialization_elapsed
                add_retrieval_query_timing(
                    query_timings,
                    job["question_index"],
                    "question_retrieval_payloads_time_sec",
                    materialization_elapsed,
                )
        search_elapsed = max(
            0.0,
            time.perf_counter() - search_started - payload_materialization_time,
        )
        add_batch_retrieval_query_timing(
            query_timings,
            batch_jobs,
            "question_retrieval_search_time_sec",
            search_elapsed,
        )
        if timing is not None:
            timing["question_retrieval_search_time_sec"] = timing.get(
                "question_retrieval_search_time_sec", 0.0
            ) + search_elapsed

    return payloads


def select_top_sentences_for_output(top_sentences, max_regular_sentences=10):
    selected = list(top_sentences[:max_regular_sentences])
    if any(sentence["is_subquestion_supporting_title"] for sentence in selected):
        return selected

    selected.extend(
        sentence
        for sentence in top_sentences[max_regular_sentences:]
        if sentence["is_subquestion_supporting_title"]
    )
    return selected


def build_top_sentence_output_entry(
    rank,
    score,
    record,
    subquestion_supporting_title=None,
):
    entry = {
        "rank": rank,
        "score": float(score),
        "sentence_id": record["sentence_id"],
        "passage_id": record["passage_id"],
        "passage_title": record["passage_title"],
        "subquestion_supporting_title": subquestion_supporting_title,
        "is_subquestion_supporting_title": (
            subquestion_supporting_title is not None
            and record["passage_title"] == subquestion_supporting_title
        ),
        "sentence_index": record["sentence_index"],
        "text": record["text"],
        "entities": record["entities"],
        "expanded_entities": record.get("expanded_entities", []),
        "entity_expansions": record.get("entity_expansions", []),
    }
    if record.get("title_is_synthetic"):
        entry["title_is_synthetic"] = True
    return entry


def top_sentence_entries_from_retrieved_scores(
    sentence_records,
    regular_indices,
    retrieved_scores_by_index,
    subquestion_supporting_title=None,
    max_regular_sentences=10,
    include_supporting_title_diagnostics=False,
    supporting_ranked=None,
):
    regular_indices = list(regular_indices[:max_regular_sentences])
    top_sentences = [
        build_top_sentence_output_entry(
            rank,
            retrieved_scores_by_index[sentence_idx],
            sentence_records[sentence_idx],
            subquestion_supporting_title=subquestion_supporting_title,
        )
        for rank, sentence_idx in enumerate(regular_indices, start=1)
    ]

    if (
        subquestion_supporting_title is None
        or not include_supporting_title_diagnostics
        or not supporting_ranked
    ):
        return top_sentences

    regular_index_set = set(regular_indices)
    top_sentences.extend(
        build_top_sentence_output_entry(
            supporting_rank,
            supporting_score,
            sentence_records[sentence_idx],
            subquestion_supporting_title=subquestion_supporting_title,
        )
        for supporting_rank, sentence_idx, supporting_score in supporting_ranked
        if sentence_idx not in regular_index_set
    )
    return top_sentences


def top_sentence_entries_for_output(
    scores,
    sentence_records,
    regular_indices=None,
    subquestion_supporting_title=None,
    max_regular_sentences=10,
    include_supporting_title_diagnostics=False,
):
    if regular_indices is None:
        regular_indices = top_n_indices(scores, max_regular_sentences)
    retrieved_scores_by_index = {
        sentence_idx: scores[sentence_idx]
        for sentence_idx in regular_indices[:max_regular_sentences]
    }

    supporting_ranked = []
    if subquestion_supporting_title is not None and include_supporting_title_diagnostics:
        regular_index_set = set(regular_indices)
        for sentence_idx, record in enumerate(sentence_records):
            if (
                sentence_idx in regular_index_set
                or record["passage_title"] != subquestion_supporting_title
            ):
                continue
            supporting_score = scores[sentence_idx]
            supporting_rank = int(np.count_nonzero(scores > supporting_score) + 1)
            supporting_ranked.append((supporting_rank, sentence_idx, supporting_score))
        supporting_ranked.sort(key=lambda item: (item[0], item[1]))

    return top_sentence_entries_from_retrieved_scores(
        sentence_records,
        regular_indices,
        retrieved_scores_by_index,
        subquestion_supporting_title=subquestion_supporting_title,
        max_regular_sentences=max_regular_sentences,
        include_supporting_title_diagnostics=include_supporting_title_diagnostics,
        supporting_ranked=supporting_ranked,
    )


def union_sentence_entities(union_find, sentence_record):
    entities = sentence_record["entities"]
    if not entities:
        return
    for entity in entities:
        union_find.add(entity)
    first = entities[0]
    for entity in entities[1:]:
        union_find.union(first, entity)


QUESTION_ENTITY_MERGE_MAX_SENTENCE_FREQUENCY = 50


def normalize_question_entity_merge_key(entity):
    return " ".join(str(entity).lower().split())


def is_question_entity_merge_anchor(
    entity,
    entity_frequencies=None,
    max_sentence_frequency=QUESTION_ENTITY_MERGE_MAX_SENTENCE_FREQUENCY,
):
    normalized = " ".join(str(entity).split())
    if len(normalized) <= 2:
        return False
    if re.fullmatch(r"\d+", normalized):
        return False
    if entity_frequencies is not None:
        if (
            entity_sentence_frequency(entity_frequencies, entity)
            > max_sentence_frequency
        ):
            return False
    return True


def merge_groups_by_question_entities(
    groups,
    question_entities,
    supporting_titles=None,
    supporting_sentences=None,
    entity_frequencies=None,
    selected_by_sentence_id=None,
):
    question_entity_set = {
        entity
        for entity in (question_entities or [])
        if is_question_entity_merge_anchor(
            entity,
            entity_frequencies=entity_frequencies,
        )
    }
    if not question_entity_set:
        return groups
    question_entity_keys = {
        normalize_question_entity_merge_key(entity) for entity in question_entity_set
    }

    union_find = UnionFind()
    entity_node_by_group_index = {}
    for group_index, group in enumerate(groups):
        group_node = f"group:{group_index}"
        union_find.add(group_node)
        shared_question_entities = [
            entity
            for entity in group.get("entities", [])
            if normalize_question_entity_merge_key(entity) in question_entity_keys
        ]
        if not shared_question_entities:
            continue
        entity_node_by_group_index[group_index] = sorted(shared_question_entities)
        union_find.union(group_node, "question_entities")

    groups_by_root = defaultdict(list)
    for group_index, group in enumerate(groups):
        groups_by_root[union_find.find(f"group:{group_index}")].append(
            (group_index, group)
        )

    merged_groups = []
    for root_groups in groups_by_root.values():
        if len(root_groups) == 1:
            group_index, root_group = root_groups[0]
            group = dict(root_group)
            matched = entity_node_by_group_index.get(group_index)
            if matched:
                group["question_entity_matches"] = matched
            merged_groups.append(group)
            continue

        sentence_ids = set()
        sentence_by_id = {}
        question_entity_matches = set()
        for _, group in root_groups:
            question_entity_matches.update(
                entity
                for entity in group.get("entities", [])
                if normalize_question_entity_merge_key(entity) in question_entity_keys
            )
            if selected_by_sentence_id is not None and "_sentence_ids" in group:
                sentence_ids.update(group.get("_sentence_ids", []))
            else:
                for sentence in group.get("sentences", []):
                    sentence_ids.add(sentence["sentence_id"])
                    sentence_by_id[sentence["sentence_id"]] = sentence

        if selected_by_sentence_id is not None:
            merged_group = collect_sentence_group_summary(
                sorted(sentence_ids),
                selected_by_sentence_id,
                supporting_titles=supporting_titles,
                supporting_sentences=supporting_sentences,
            )
        else:
            merged_group = collect_sentence_group_details(
                sorted(sentence_by_id),
                sentence_by_id,
                supporting_titles=supporting_titles,
                supporting_sentences=supporting_sentences,
            )
        merged_group["question_entity_matches"] = sorted(question_entity_matches)
        merged_groups.append(merged_group)

    return merged_groups


def calculate_supporting_title_recall(group_titles, supporting_titles):
    supporting_title_set = set(supporting_titles)
    if not supporting_title_set:
        return {
            "supporting_title_recall": None,
            "matched_supporting_titles": [],
            "missed_supporting_titles": [],
            "supporting_title_count": 0,
            "matched_supporting_title_count": 0,
        }

    group_title_set = set(group_titles)
    matched = sorted(group_title_set & supporting_title_set)
    missed = sorted(supporting_title_set - group_title_set)
    return {
        "supporting_title_recall": len(matched) / len(supporting_title_set),
        "matched_supporting_titles": matched,
        "missed_supporting_titles": missed,
        "supporting_title_count": len(supporting_title_set),
        "matched_supporting_title_count": len(matched),
    }


def normalize_evidence_text(text):
    text = "" if text is None else str(text)
    text = re.sub(r"[^\w\s]", " ", text.lower())
    return " ".join(text.split())


def evidence_texts_match(left, right):
    left_normalized = normalize_evidence_text(left)
    right_normalized = normalize_evidence_text(right)
    if not left_normalized or not right_normalized:
        return False
    return (
        left_normalized == right_normalized
        or left_normalized in right_normalized
        or right_normalized in left_normalized
    )


def calculate_supporting_sentence_recall(group_sentences, supporting_sentences):
    supporting_sentences = [sentence for sentence in supporting_sentences or [] if sentence]
    if not supporting_sentences:
        return {
            "supporting_sentence_recall": None,
            "matched_supporting_sentences": [],
            "missed_supporting_sentences": [],
            "supporting_sentence_count": 0,
            "matched_supporting_sentence_count": 0,
        }

    matched = []
    missed = []
    group_texts = [sentence.get("text", "") for sentence in group_sentences]
    for supporting_sentence in supporting_sentences:
        if any(evidence_texts_match(supporting_sentence, text) for text in group_texts):
            matched.append(supporting_sentence)
        else:
            missed.append(supporting_sentence)
    return {
        "supporting_sentence_recall": len(matched) / len(supporting_sentences),
        "matched_supporting_sentences": matched,
        "missed_supporting_sentences": missed,
        "supporting_sentence_count": len(supporting_sentences),
        "matched_supporting_sentence_count": len(matched),
    }


def collect_group_details(
    group_entities,
    selected_sentence_records,
    supporting_titles=None,
    supporting_sentences=None,
):
    entity_set = set(group_entities)
    sentences = []
    titles = set()
    supporting_titles = supporting_titles or []

    for record in selected_sentence_records:
        overlap = [entity for entity in record["entities"] if entity in entity_set]
        if not overlap:
            continue
        titles.add(record["passage_title"])
        sentence = {
                "sentence_id": record["sentence_id"],
                "passage_id": record["passage_id"],
                "passage_title": record["passage_title"],
                "sentence_index": record["sentence_index"],
                "text": record["text"],
                "entities": overlap,
                "retrieval_score": record.get("retrieval_score"),
                "retrieval_rank": record.get("retrieval_rank"),
                "retrieval_subquestion_indices": record.get(
                    "retrieval_subquestion_indices", []
                ),
        }
        if record.get("title_is_synthetic"):
            sentence["title_is_synthetic"] = True
        if record.get("entity_title_closure"):
            sentence["entity_title_closure"] = True
        if record.get("entity_title_closure_alias"):
            sentence["entity_title_closure_alias"] = True
        if record.get("entity_title_closure_promotion"):
            sentence["entity_title_closure_promotion"] = True
        sentences.append(sentence)

    sorted_titles = sorted(titles)
    details = {
        "entities": sorted(entity_set),
        "entity_count": len(entity_set),
        "activated_sentence_count": len(sentences),
        "titles": sorted_titles,
        "sentences": sentences,
    }
    details.update(calculate_group_retrieval_score_stats(sentences))
    details.update(calculate_group_layer_retrieval_stats(details))
    details.update(calculate_supporting_title_recall(sorted_titles, supporting_titles))
    if supporting_sentences:
        details.update(
            calculate_supporting_sentence_recall(sentences, supporting_sentences)
        )
    return details


def calculate_group_retrieval_score_stats(sentences):
    scores = [
        sentence["retrieval_score"]
        for sentence in sentences
        if sentence.get("retrieval_score") is not None
    ]
    if not scores:
        return {
            "avg_retrieval_score": None,
            "max_retrieval_score": None,
            "min_retrieval_score": None,
        }
    return {
        "avg_retrieval_score": sum(scores) / len(scores),
        "max_retrieval_score": max(scores),
        "min_retrieval_score": min(scores),
    }


def calculate_group_layer_retrieval_stats(group):
    if (
        "covered_subquestion_count" in group
        and "layer_rank_score" in group
        and "avg_layer_score" in group
    ):
        return {
            "covered_subquestion_count": group["covered_subquestion_count"],
            "layer_rank_score": group["layer_rank_score"],
            "avg_layer_score": group["avg_layer_score"],
        }

    best_rank_by_layer = {}
    best_score_by_layer = {}
    for sentence in group.get("sentences", []):
        for subquestion_index in sentence.get("retrieval_subquestion_indices", []):
            rank = sentence.get("retrieval_rank")
            if rank is not None:
                best_rank_by_layer[subquestion_index] = min(
                    best_rank_by_layer.get(subquestion_index, float("inf")),
                    rank,
                )
            score = sentence.get("retrieval_score")
            if score is not None:
                best_score_by_layer[subquestion_index] = max(
                    best_score_by_layer.get(subquestion_index, float("-inf")),
                    score,
                )

    layer_rank_score = sum(
        1.0 / math.log2(rank + 2.0)
        for rank in best_rank_by_layer.values()
        if rank != float("inf")
    )
    layer_scores = [
        score
        for score in best_score_by_layer.values()
        if score != float("-inf")
    ]
    avg_layer_score = (
        sum(layer_scores) / len(layer_scores)
        if layer_scores
        else float("-inf")
    )
    return {
        "covered_subquestion_count": len(
            set(best_rank_by_layer) | set(best_score_by_layer)
        ),
        "layer_rank_score": layer_rank_score,
        "avg_layer_score": avg_layer_score,
    }


def group_candidate_sort_key(group):
    """Rank groups by layer coverage, layer rank/score, and compactness.

    Paper correspondence: final text of paragraph "Relation as Constraint:
    Controlled Evidence Assembly".
    """
    if "_sort_key" in group:
        return group["_sort_key"]
    layer_stats = calculate_group_layer_retrieval_stats(group)
    avg_score = group.get("avg_retrieval_score")
    if avg_score is None:
        avg_score = float("-inf")
    return (
        -layer_stats["covered_subquestion_count"],
        -layer_stats["layer_rank_score"],
        -layer_stats["avg_layer_score"],
        len(group.get("titles", [])),
        group["activated_sentence_count"],
        -avg_score,
        -group["entity_count"],
        group["entities"],
    )


def question_anchored_group_candidate_sort_key(group):
    """Give priority to groups covering more question-anchor entities.

    Paper correspondence: paragraph "Relation as Constraint: Controlled
    Evidence Assembly", Eq. `eq:question-anchored-group-merge` and its final
    group-ranking text.
    """
    return (
        -len(group.get("question_entity_matches", []) or []),
    ) + group_candidate_sort_key(group)


def stable_top_n_groups(groups, n, key):
    """Return the same prefix as a stable full sort without sorting the tail."""
    if n <= 0:
        return []
    if n >= len(groups):
        return sorted(groups, key=key)
    return heapq.nsmallest(n, groups, key=key)


def collect_sentence_group_details(
    sentence_ids,
    selected_by_sentence_id,
    supporting_titles=None,
    supporting_sentences=None,
):
    sentences = []
    titles = set()
    entities = set()
    supporting_titles = supporting_titles or []

    for sentence_id in sentence_ids:
        record = selected_by_sentence_id[sentence_id]
        titles.add(record["passage_title"])
        entities.update(record["entities"])
        sentence = {
            "sentence_id": record["sentence_id"],
            "passage_id": record["passage_id"],
            "passage_title": record["passage_title"],
            "sentence_index": record["sentence_index"],
            "text": record["text"],
            "entities": record["entities"],
            "expanded_entities": record.get("expanded_entities", []),
            "entity_expansions": record.get("entity_expansions", []),
            "retrieval_score": record.get("retrieval_score"),
            "retrieval_rank": record.get("retrieval_rank"),
            "retrieval_subquestion_indices": record.get(
                "retrieval_subquestion_indices", []
            ),
        }
        if record.get("title_is_synthetic"):
            sentence["title_is_synthetic"] = True
        if record.get("entity_title_closure"):
            sentence["entity_title_closure"] = True
        if record.get("entity_title_closure_alias"):
            sentence["entity_title_closure_alias"] = True
        if record.get("entity_title_closure_promotion"):
            sentence["entity_title_closure_promotion"] = True
        sentences.append(sentence)

    sorted_titles = sorted(titles)
    details = {
        "entities": sorted(entities),
        "entity_count": len(entities),
        "activated_sentence_count": len(sentences),
        "titles": sorted_titles,
        "sentences": sentences,
    }
    details.update(calculate_group_retrieval_score_stats(sentences))
    details.update(calculate_group_layer_retrieval_stats(details))
    details.update(calculate_supporting_title_recall(sorted_titles, supporting_titles))
    if supporting_sentences:
        details.update(
            calculate_supporting_sentence_recall(sentences, supporting_sentences)
        )
    return details


def collect_sentence_group_summary(
    sentence_ids,
    selected_by_sentence_id,
    supporting_titles=None,
    supporting_sentences=None,
    include_supporting_details=False,
):
    sentence_ids = list(sentence_ids)
    titles = set()
    entities = set()
    scores = []
    best_rank_by_layer = {}
    best_score_by_layer = {}
    group_texts = []
    supporting_titles = supporting_titles or []

    for sentence_id in sentence_ids:
        record = selected_by_sentence_id[sentence_id]
        titles.add(record["passage_title"])
        entities.update(record["entities"])
        score = record.get("retrieval_score")
        if score is not None:
            scores.append(score)
        group_texts.append(record.get("text", ""))
        for subquestion_index in record.get("retrieval_subquestion_indices", []):
            rank = record.get("retrieval_rank")
            if rank is not None:
                best_rank_by_layer[subquestion_index] = min(
                    best_rank_by_layer.get(subquestion_index, float("inf")),
                    rank,
                )
            if score is not None:
                best_score_by_layer[subquestion_index] = max(
                    best_score_by_layer.get(subquestion_index, float("-inf")),
                    score,
                )

    sorted_titles = sorted(titles)
    layer_rank_score = sum(
        1.0 / math.log2(rank + 2.0)
        for rank in best_rank_by_layer.values()
        if rank != float("inf")
    )
    layer_scores = [
        score
        for score in best_score_by_layer.values()
        if score != float("-inf")
    ]
    details = {
        "_sentence_ids": sentence_ids,
        "entities": sorted(entities),
        "entity_count": len(entities),
        "activated_sentence_count": len(sentence_ids),
        "titles": sorted_titles,
        "covered_subquestion_count": len(
            set(best_rank_by_layer) | set(best_score_by_layer)
        ),
        "layer_rank_score": layer_rank_score,
        "avg_layer_score": (
            sum(layer_scores) / len(layer_scores)
            if layer_scores
            else float("-inf")
        ),
    }
    if scores:
        details.update(
            {
                "avg_retrieval_score": sum(scores) / len(scores),
                "max_retrieval_score": max(scores),
                "min_retrieval_score": min(scores),
            }
        )
    else:
        details.update(
            {
                "avg_retrieval_score": None,
                "max_retrieval_score": None,
                "min_retrieval_score": None,
            }
        )
    if include_supporting_details:
        details.update(calculate_supporting_title_recall(sorted_titles, supporting_titles))
        supporting_sentences = [
            sentence for sentence in supporting_sentences or [] if sentence
        ]
        if supporting_sentences:
            matched = []
            missed = []
            for supporting_sentence in supporting_sentences:
                if any(
                    evidence_texts_match(supporting_sentence, text)
                    for text in group_texts
                ):
                    matched.append(supporting_sentence)
                else:
                    missed.append(supporting_sentence)
            details.update(
                {
                    "supporting_sentence_recall": (
                        len(matched) / len(supporting_sentences)
                    ),
                    "matched_supporting_sentences": matched,
                    "missed_supporting_sentences": missed,
                    "supporting_sentence_count": len(supporting_sentences),
                    "matched_supporting_sentence_count": len(matched),
                }
            )
    return details


def collect_sentence_group_sort_candidate(
    sentence_ids,
    selected_by_sentence_id,
    supporting_titles=None,
    supporting_sentences=None,
    entity_set_by_sentence_id=None,
):
    sentence_ids = list(sentence_ids)
    if len(sentence_ids) == 1:
        record = selected_by_sentence_id[sentence_ids[0]]
        score = record.get("retrieval_score")
        rank = record.get("retrieval_rank")
        subquestion_indices = record.get("retrieval_subquestion_indices", [])
        unique_subquestion_count = (
            len(subquestion_indices)
            if len(subquestion_indices) <= 1
            else len(set(subquestion_indices))
        )
        record_entities = (
            entity_set_by_sentence_id[sentence_ids[0]]
            if entity_set_by_sentence_id is not None
            else set(record["entities"])
        )
        entities = sorted(record_entities)
        if rank is None or not unique_subquestion_count:
            layer_rank_score = 0.0
        elif unique_subquestion_count == 1:
            layer_rank_score = 1.0 / math.log2(rank + 2.0)
        else:
            layer_rank_score = sum(
                1.0 / math.log2(rank + 2.0)
                for _ in range(unique_subquestion_count)
            )
        if score is None or not unique_subquestion_count:
            avg_layer_score = float("-inf")
        elif unique_subquestion_count == 1:
            avg_layer_score = score
        else:
            avg_layer_score = (
                sum(score for _ in range(unique_subquestion_count))
                / unique_subquestion_count
            )
        return {
            "_sentence_ids": sentence_ids,
            "_sort_key": (
                -unique_subquestion_count
                if rank is not None or score is not None
                else 0,
                -layer_rank_score,
                -avg_layer_score,
                1,
                1,
                -(score if score is not None else float("-inf")),
                -len(entities),
                entities,
            ),
        }
    titles = set()
    entities = set()
    scores = []
    best_rank_by_layer = {}
    best_score_by_layer = {}

    for sentence_id in sentence_ids:
        record = selected_by_sentence_id[sentence_id]
        titles.add(record["passage_title"])
        entities.update(
            entity_set_by_sentence_id[sentence_id]
            if entity_set_by_sentence_id is not None
            else record["entities"]
        )
        score = record.get("retrieval_score")
        if score is not None:
            scores.append(score)
        for subquestion_index in record.get("retrieval_subquestion_indices", []):
            rank = record.get("retrieval_rank")
            if rank is not None:
                best_rank_by_layer[subquestion_index] = min(
                    best_rank_by_layer.get(subquestion_index, float("inf")),
                    rank,
                )
            if score is not None:
                best_score_by_layer[subquestion_index] = max(
                    best_score_by_layer.get(subquestion_index, float("-inf")),
                    score,
                )

    layer_rank_score = sum(
        1.0 / math.log2(rank + 2.0)
        for rank in best_rank_by_layer.values()
        if rank != float("inf")
    )
    layer_scores = [
        score
        for score in best_score_by_layer.values()
        if score != float("-inf")
    ]
    avg_layer_score = (
        sum(layer_scores) / len(layer_scores)
        if layer_scores
        else float("-inf")
    )
    avg_score = sum(scores) / len(scores) if scores else float("-inf")
    sorted_entities = sorted(entities)

    return {
        "_sentence_ids": sentence_ids,
        "_sort_key": (
            -len(set(best_rank_by_layer) | set(best_score_by_layer)),
            -layer_rank_score,
            -avg_layer_score,
            len(titles),
            len(sentence_ids),
            -avg_score,
            -len(entities),
            sorted_entities,
        ),
    }


def sentence_output_from_record(record):
    sentence = {
        "sentence_id": record["sentence_id"],
        "passage_id": record["passage_id"],
        "passage_title": record["passage_title"],
        "sentence_index": record["sentence_index"],
        "text": record["text"],
        "entities": record["entities"],
        "expanded_entities": record.get("expanded_entities", []),
        "entity_expansions": record.get("entity_expansions", []),
        "retrieval_score": record.get("retrieval_score"),
        "retrieval_rank": record.get("retrieval_rank"),
        "retrieval_subquestion_indices": record.get(
            "retrieval_subquestion_indices", []
        ),
    }
    if record.get("title_is_synthetic"):
        sentence["title_is_synthetic"] = True
    if record.get("entity_title_closure"):
        sentence["entity_title_closure"] = True
    if record.get("entity_title_closure_alias"):
        sentence["entity_title_closure_alias"] = True
    if record.get("entity_title_closure_promotion"):
        sentence["entity_title_closure_promotion"] = True
    return sentence


def materialize_sentence_group_details(
    group,
    selected_by_sentence_id,
    supporting_titles=None,
    supporting_sentences=None,
):
    details = {
        key: value
        for key, value in group.items()
        if key not in {"_sentence_ids", "_sort_key"}
    }
    if (
        "_sentence_ids" in group
        and (
            "sentences" not in details
            or "entities" not in details
            or "titles" not in details
        )
    ):
        refreshed = collect_sentence_group_details(
            group.get("_sentence_ids", []),
            selected_by_sentence_id,
            supporting_titles=supporting_titles,
            supporting_sentences=supporting_sentences,
        )
        refreshed.update(details)
        details = refreshed
    elif "sentences" not in details:
        sentence_ids = group.get("_sentence_ids", [])
        details["sentences"] = [
            sentence_output_from_record(selected_by_sentence_id[sentence_id])
            for sentence_id in sentence_ids
        ]
    if supporting_titles is not None and "supporting_title_recall" not in details:
        details.update(
            calculate_supporting_title_recall(
                details.get("titles", []),
                supporting_titles,
            )
        )
    if supporting_sentences and "supporting_sentence_recall" not in details:
        details.update(
            calculate_supporting_sentence_recall(
                details.get("sentences", []),
                supporting_sentences,
            )
        )
    return details


def materialize_sentence_group_details_list(
    groups,
    selected_by_sentence_id,
    supporting_titles=None,
    supporting_sentences=None,
):
    return [
        materialize_sentence_group_details(
            group,
            selected_by_sentence_id,
            supporting_titles=supporting_titles,
            supporting_sentences=supporting_sentences,
        )
        for group in groups
    ]


def collect_existing_sentence_group_details(
    sentences,
    supporting_titles=None,
    supporting_sentences=None,
):
    copied_sentences = []
    titles = set()
    entities = set()
    supporting_titles = supporting_titles or []

    for sentence in sentences:
        copied_sentence = dict(sentence)
        copied_sentence["entities"] = list(sentence.get("entities", []))
        copied_sentence["expanded_entities"] = list(sentence.get("expanded_entities", []))
        copied_sentence["entity_expansions"] = list(sentence.get("entity_expansions", []))
        titles.add(copied_sentence["passage_title"])
        entities.update(copied_sentence["entities"])
        copied_sentences.append(copied_sentence)

    sorted_titles = sorted(titles)
    details = {
        "entities": sorted(entities),
        "entity_count": len(entities),
        "activated_sentence_count": len(copied_sentences),
        "titles": sorted_titles,
        "sentences": copied_sentences,
    }
    details.update(calculate_group_retrieval_score_stats(copied_sentences))
    details.update(calculate_group_layer_retrieval_stats(details))
    details.update(calculate_supporting_title_recall(sorted_titles, supporting_titles))
    if supporting_sentences:
        details.update(
            calculate_supporting_sentence_recall(copied_sentences, supporting_sentences)
        )
    return details


def should_compress_large_group(
    group,
    min_titles=None,
    min_sentences=None,
):
    regular_sentences = [
        sentence
        for sentence in group.get("sentences", [])
        if not sentence.get("entity_title_closure_alias")
    ]
    if len(regular_sentences) < len(group.get("sentences", [])):
        title_count = len(
            {sentence.get("passage_title") for sentence in regular_sentences}
        )
        sentence_count = len(regular_sentences)
    else:
        title_count = len(group.get("titles", []))
        sentence_count = group.get("activated_sentence_count", 0)
    if min_titles is not None and title_count > min_titles:
        return True
    if min_sentences is not None and sentence_count > min_sentences:
        return True
    return False


def sentence_layer_sort_key(sentence):
    rank = sentence.get("retrieval_rank")
    if rank is None:
        rank = float("inf")
    score = sentence.get("retrieval_score")
    if score is None:
        score = float("-inf")
    return (rank, -score, sentence["sentence_id"])


def question_bm25_tokens(text):
    return [
        token
        for token in re.findall(r"[a-z0-9]+", str(text or "").casefold())
        if token not in QUESTION_BM25_STOPWORDS
    ]


def question_bm25_scores(question_text, sentences):
    """Score the already retrieved candidates with local lexical evidence.

    This is deliberately local to the selected group: it introduces no index,
    model call, or corpus-wide scan after dense retrieval has completed.
    """
    query_tokens = set(question_bm25_tokens(question_text))
    documents = [
        question_bm25_tokens(
            f"{sentence.get('passage_title', '')} {sentence.get('text', '')}"
        )
        for sentence in sentences
    ]
    if not query_tokens or not documents:
        return [0.0] * len(sentences)
    frequencies = [Counter(document) for document in documents]
    document_frequencies = Counter(
        token for document in documents for token in set(document)
    )
    average_length = sum(map(len, documents)) / len(documents)
    scores = []
    for document, frequency in zip(documents, frequencies):
        length_normalizer = 1.5 * (
            0.25 + 0.75 * len(document) / max(average_length, 1.0)
        )
        score = 0.0
        for token in query_tokens:
            count = frequency[token]
            if not count:
                continue
            inverse_document_frequency = math.log(
                1.0
                + (
                    len(documents) - document_frequencies[token] + 0.5
                )
                / (document_frequencies[token] + 0.5)
            )
            score += (
                inverse_document_frequency
                * count
                * 2.5
                / (count + length_normalizer)
            )
        scores.append(score)
    return scores


def entity_bridge_packing_key(value):
    return " ".join(
        normalize_entity(str(value or "")).casefold().split()
    )


def entity_bridge_packing_words(value):
    return tuple(re.findall(r"\w+", str(value or ""), flags=re.UNICODE))


def entity_bridge_packing_title_aliases(title):
    canonical = entity_bridge_packing_key(title)
    aliases = {canonical} if canonical else set()
    base_title = re.sub(r"\s*\([^()]*\)\s*$", "", canonical).strip()
    if base_title:
        aliases.add(base_title)
    return aliases


def entity_bridge_packing_title_strength(active_entities, title_aliases):
    """Return a bounded bridge score for an entity-to-passage-title edge."""
    strongest = 0.0
    for entity in active_entities:
        entity_words = entity_bridge_packing_words(entity)
        if not entity_words:
            continue
        for alias in title_aliases:
            if entity == alias:
                strongest = max(strongest, 1.0)
                continue
            alias_words = entity_bridge_packing_words(alias)
            if len(entity_words) < 2 or len(entity_words) > len(alias_words):
                continue
            if any(
                alias_words[index : index + len(entity_words)] == entity_words
                for index in range(len(alias_words) - len(entity_words) + 1)
            ):
                strongest = max(strongest, 0.55)
    return strongest


def entity_bridge_packing_mentions(sentence):
    values = [sentence.get("passage_title", "")]
    values.extend(sentence.get("entities", []))
    values.extend(sentence.get("expanded_entities", []))
    return {
        key
        for value in values
        if (key := entity_bridge_packing_key(value))
    }


def order_group_sentences_by_entity_bridge_packing(
    group,
    question_text,
    question_entities=None,
):
    """Pack retrieved sentences along explicit entity-to-title bridges.

    A selected relation sentence often names the next-hop document. The
    selected sentence's cached entities are therefore promoted to lightweight
    title anchors for the remaining candidates. This uses no extra model or
    corpus search: all lexical scores and entity lists already exist after
    retrieval.
    """
    sentences = list(group.get("sentences", []))
    lexical_scores = question_bm25_scores(question_text, sentences)
    title_aliases = [
        entity_bridge_packing_title_aliases(sentence.get("passage_title", ""))
        for sentence in sentences
    ]
    mentions = [entity_bridge_packing_mentions(sentence) for sentence in sentences]
    initial_entities = {
        key
        for entity in (question_entities or [])
        if (key := entity_bridge_packing_key(entity))
    }
    known_entities = set(initial_entities)
    for values in mentions:
        known_entities.update(values)
    for aliases in title_aliases:
        known_entities.update(aliases)

    title_bridge_targets = defaultdict(list)
    mention_targets = defaultdict(list)
    for index, values in enumerate(mentions):
        for entity in values:
            mention_targets[entity].append(index)
    for entity in known_entities:
        for index, aliases in enumerate(title_aliases):
            strength = entity_bridge_packing_title_strength({entity}, aliases)
            if strength:
                title_bridge_targets[entity].append((index, strength))

    active_entities = set()
    title_strengths = [0.0] * len(sentences)
    mention_overlaps = [0] * len(sentences)

    def activate_entity(entity):
        if not entity or entity in active_entities:
            return
        active_entities.add(entity)
        for index, strength in title_bridge_targets.get(entity, []):
            title_strengths[index] = max(title_strengths[index], strength)
        for index in mention_targets.get(entity, []):
            mention_overlaps[index] += 1

    for entity in initial_entities:
        activate_entity(entity)
    remaining_indices = set(range(len(sentences)))
    title_counts = Counter()
    ordered_sentences = []

    while remaining_indices:
        def candidate_score(index):
            sentence = sentences[index]
            title = sentence.get("passage_title", "")
            title_count = title_counts[title]
            title_strength = title_strengths[index]
            if title_count:
                title_strength *= ENTITY_BRIDGE_PACKING_SEEN_TITLE_DECAY
            mention_overlap = mention_overlaps[index]
            rank = sentence_layer_sort_key(sentence)[0]
            rank_reward = 1.0 / math.log2(max(rank, 1) + 2.0)
            return (
                lexical_scores[index]
                + ENTITY_BRIDGE_PACKING_TITLE_WEIGHT * title_strength
                + ENTITY_BRIDGE_PACKING_MENTION_WEIGHT * min(mention_overlap, 3)
                + ENTITY_BRIDGE_PACKING_RANK_WEIGHT * rank_reward
            ) / (1.0 + ENTITY_BRIDGE_PACKING_TITLE_PENALTY * title_count)

        selected_index = max(
            remaining_indices,
            key=lambda index: (
                candidate_score(index),
                -sentence_layer_sort_key(sentences[index])[0],
                -sentence_layer_sort_key(sentences[index])[1],
                str(sentences[index].get("sentence_id", "")),
            ),
        )
        selected_sentence = sentences[selected_index]
        ordered_sentences.append(selected_sentence)
        remaining_indices.remove(selected_index)
        title_counts[selected_sentence.get("passage_title", "")] += 1
        for entity in mentions[selected_index]:
            activate_entity(entity)
        for alias in title_aliases[selected_index]:
            activate_entity(alias)

    return ordered_sentences


def prioritize_existing_group_prefix_sentences(
    ordered_sentences,
    prefix_passage_count,
):
    """Move selected opening sentences forward without adding any records.

    The first bridge-selected passages are useful context anchors, but this
    function only promotes sentence 0 or 1 when that exact sentence was
    already retrieved in the group. The result is consequently a stable
    permutation of ``ordered_sentences`` rather than a prefix expansion.
    """
    prefix_positions = defaultdict(lambda: defaultdict(list))
    for position, sentence in enumerate(ordered_sentences):
        sentence_index = int(sentence.get("sentence_index", -1))
        if sentence_index not in (0, 1):
            continue
        passage_identity = (
            str(sentence.get("passage_id", "")),
            normalize_passage_title(sentence.get("passage_title", "")),
        )
        prefix_positions[passage_identity][sentence_index].append(position)

    promoted_passages = set()
    emitted_positions = set()
    output = []
    for position, sentence in enumerate(ordered_sentences):
        passage_identity = (
            str(sentence.get("passage_id", "")),
            normalize_passage_title(sentence.get("passage_title", "")),
        )
        if (
            passage_identity not in promoted_passages
            and len(promoted_passages) < prefix_passage_count
        ):
            promoted_passages.add(passage_identity)
            for sentence_index in (0, 1):
                for prefix_position in prefix_positions[passage_identity].get(
                    sentence_index, []
                ):
                    if prefix_position in emitted_positions:
                        continue
                    output.append(ordered_sentences[prefix_position])
                    emitted_positions.add(prefix_position)
        if position not in emitted_positions:
            output.append(sentence)
            emitted_positions.add(position)
    return output


def order_retrieval_results_sentences(
    results,
    mode=SENTENCE_ORDER_ORIGINAL,
):
    """Apply the post-retrieval entity-bridge sentence order."""
    if mode not in SENTENCE_ORDER_MODES:
        valid_modes = ", ".join(sorted(SENTENCE_ORDER_MODES))
        raise ValueError(
            f"Unknown sentence_order_mode: {mode}. Valid modes: {valid_modes}."
        )
    if mode not in POST_RETRIEVAL_SENTENCE_ORDER_MODES:
        return results
    ordered_results = []
    for result in results:
        ordering_started = time.perf_counter()
        groups = result.get("top_entity_groups", [])
        candidate_sentence_count = sum(
            len(group.get("sentences", [])) for group in groups
        )
        prefix_passage_count = (
            ENTITY_BRIDGE_PACKING_DENSE_PREFIX_PASSAGES
            if candidate_sentence_count >= ENTITY_BRIDGE_PACKING_DENSE_CANDIDATE_COUNT
            else ENTITY_BRIDGE_PACKING_SPARSE_PREFIX_PASSAGES
        )
        ordered_groups = []
        for group in groups:
            ordered_group = dict(group)
            ordered_sentences = order_group_sentences_by_entity_bridge_packing(
                group,
                result.get("question", ""),
                question_entities=result.get("question_entities", []),
            )
            ordered_sentences = prioritize_existing_group_prefix_sentences(
                ordered_sentences,
                prefix_passage_count,
            )
            ordered_group["sentences"] = ordered_sentences
            ordered_group["sentence_order_mode"] = mode
            ordered_groups.append(ordered_group)
        ordered_result = dict(result)
        ordered_result["top_entity_groups"] = ordered_groups
        ordered_result["_grouping_time_sec"] = float(
            result.get("_grouping_time_sec", 0.0) or 0.0
        ) + (time.perf_counter() - ordering_started)
        ordered_results.append(ordered_result)
    return ordered_results


def order_group_sentences(group, mode=SENTENCE_ORDER_ORIGINAL):
    if mode not in SENTENCE_ORDER_MODES:
        valid_modes = ", ".join(sorted(SENTENCE_ORDER_MODES))
        raise ValueError(
            f"Unknown sentence_order_mode: {mode}. Valid modes: {valid_modes}."
        )
    if mode == SENTENCE_ORDER_ORIGINAL:
        return group

    if mode in POST_RETRIEVAL_SENTENCE_ORDER_MODES:
        raise ValueError(
            f"{mode} must be applied after retrieval with "
            "order_retrieval_results_sentences."
        )

    sentences_by_title = defaultdict(list)
    for sentence in group.get("sentences", []):
        sentences_by_title[sentence.get("passage_title", "")].append(sentence)
    queues = {
        title: deque(sorted(sentences, key=sentence_layer_sort_key))
        for title, sentences in sentences_by_title.items()
    }
    ordered_sentences = []
    while queues:
        titles = sorted(
            queues,
            key=lambda title: sentence_layer_sort_key(queues[title][0])
            + (str(title),),
        )
        for title in titles:
            ordered_sentences.append(queues[title].popleft())
            if not queues[title]:
                del queues[title]

    ordered_group = dict(group)
    ordered_group["sentences"] = ordered_sentences
    ordered_group["sentence_order_mode"] = mode
    return ordered_group


def order_groups_sentences(groups, mode=SENTENCE_ORDER_ORIGINAL):
    return [order_group_sentences(group, mode=mode) for group in groups]


def compress_large_group_by_subquestion_top_n(
    group,
    supporting_titles=None,
    supporting_sentences=None,
    top_n_per_subquestion=None,
    min_titles=None,
    min_sentences=None,
):
    """Bound oversized groups while retaining top evidence from every layer.

    Paper correspondence: final text of paragraph "Relation as Constraint:
    Controlled Evidence Assembly" (the top-k-per-relation-layer safeguard
    after title/sentence thresholds).
    """
    if top_n_per_subquestion is None or top_n_per_subquestion <= 0:
        return group
    if not should_compress_large_group(
        group,
        min_titles=min_titles,
        min_sentences=min_sentences,
    ):
        return group

    sentences_by_subquestion = defaultdict(list)
    for sentence in group.get("sentences", []):
        for subquestion_index in sentence.get("retrieval_subquestion_indices", []):
            sentences_by_subquestion[subquestion_index].append(sentence)

    selected_sentences = []
    selected_ids = set()
    selected_subquestion_indices = []
    for subquestion_index in sorted(sentences_by_subquestion):
        ranked_sentences = sorted(
            sentences_by_subquestion[subquestion_index],
            key=sentence_layer_sort_key,
        )
        selected_for_layer = ranked_sentences[:top_n_per_subquestion]
        if selected_for_layer:
            selected_subquestion_indices.append(subquestion_index)
        for sentence in selected_for_layer:
            sentence_id = sentence["sentence_id"]
            if sentence_id in selected_ids:
                continue
            selected_ids.add(sentence_id)
            selected_sentences.append(sentence)

    if not selected_sentences:
        return group

    preserved_keys = set(group) - {
        "entities",
        "entity_count",
        "activated_sentence_count",
        "titles",
        "sentences",
        "avg_retrieval_score",
        "max_retrieval_score",
        "min_retrieval_score",
        "supporting_title_recall",
        "matched_supporting_titles",
        "missed_supporting_titles",
        "supporting_title_count",
        "matched_supporting_title_count",
        "supporting_sentence_recall",
        "matched_supporting_sentences",
        "missed_supporting_sentences",
        "supporting_sentence_count",
        "matched_supporting_sentence_count",
        "compressed",
        "compression",
    }
    compressed_group = {key: group[key] for key in preserved_keys}
    compressed_group.update(
        collect_existing_sentence_group_details(
            selected_sentences,
            supporting_titles=supporting_titles,
            supporting_sentences=supporting_sentences,
        )
    )
    compressed_group["compressed"] = True
    compressed_group["compression"] = {
        "method": "subquestion_top_n",
        "top_n_per_subquestion": top_n_per_subquestion,
        "min_titles": min_titles,
        "min_sentences": min_sentences,
        "original_title_count": len(group.get("titles", [])),
        "original_sentence_count": group.get("activated_sentence_count", 0),
        "selected_subquestion_indices": selected_subquestion_indices,
    }
    return compressed_group


def compress_large_groups_by_subquestion_top_n(
    groups,
    supporting_titles=None,
    supporting_sentences=None,
    top_n_per_subquestion=None,
    min_titles=None,
    min_sentences=None,
):
    return [
        compress_large_group_by_subquestion_top_n(
            group,
            supporting_titles=supporting_titles,
            supporting_sentences=supporting_sentences,
            top_n_per_subquestion=top_n_per_subquestion,
            min_titles=min_titles,
            min_sentences=min_sentences,
        )
        for group in groups
    ]


def build_cross_subquestion_sentence_groups(
    selected_by_sentence_id,
    sentence_ids_by_subquestion,
    supporting_titles=None,
    supporting_sentences=None,
    entity_frequencies=None,
    use_entity_merge_budget=False,
    entity_merge_budget_base=12,
    entity_merge_budget_min=1,
    entity_merge_budget_max=12,
    max_cross_subquestion_merges_per_component=None,
    max_previous_components_per_current_sentence=1,
    allowed_previous_subquestions_by_subquestion=None,
    enable_entity_expansion_merge=False,
    entity_merge_budgets=None,
    lazy_group_details=False,
    question_entities=None,
    merge_groups_by_question_entities_enabled=False,
    allow_intra_subquestion_merge=False,
    question_entity_merge_key_by_entity=None,
):
    """Assemble relation layers into local groups under controlled binding.

    Candidates only bind to allowed dependency layers and must share an exact
    or accepted canonical entity. Each binding consumes the entity's
    frequency-aware budget and each candidate observes the fan-in limit.
    Finally, the question entity interface may join separate branch groups.

    Paper correspondence: paragraph "Relation as Constraint: Controlled
    Evidence Assembly",
    Eqs. `eq:frequency-aware-binding-budget`,
    `eq:cross-layer-entity-binding`, and
    `eq:question-anchored-group-merge`.
    """
    union_find = UnionFind()
    previous_sentence_ids = []
    previous_subquestion_index_by_position = []
    previous_positions_by_entity = defaultdict(list)
    entity_set_by_sentence_id = {
        sentence_id: frozenset(record.get("entities", []))
        for sentence_id, record in selected_by_sentence_id.items()
    }
    expanded_entity_set_by_sentence_id = {}

    def get_expanded_entity_set(sentence_id):
        expanded_entities = expanded_entity_set_by_sentence_id.get(sentence_id)
        if expanded_entities is None:
            expanded_entities = frozenset(
                selected_by_sentence_id[sentence_id].get("expanded_entities", []) or []
            )
            expanded_entity_set_by_sentence_id[sentence_id] = expanded_entities
        return expanded_entities
    entity_merge_budget = {}
    entity_merge_used = defaultdict(int)
    previous_positions_by_expanded_entity = defaultdict(list)

    # Paper Eq. `eq:frequency-aware-binding-budget`: precompute B(e) from f(e).
    if use_entity_merge_budget:
        if entity_merge_budgets is None:
            entity_merge_budget = build_entity_merge_budgets(
                entity_frequencies or {},
                base=entity_merge_budget_base,
                min_budget=entity_merge_budget_min,
                max_budget=entity_merge_budget_max,
            )
        else:
            entity_merge_budget = entity_merge_budgets
    for subquestion_index, current_sentence_ids in enumerate(sentence_ids_by_subquestion):
        allowed_previous_subquestions = None
        if allowed_previous_subquestions_by_subquestion is not None:
            allowed_previous_subquestions = (
                allowed_previous_subquestions_by_subquestion[subquestion_index]
            )
        previous_component_by_sentence_id = {
            sentence_id: union_find.find(sentence_id)
            for sentence_id in previous_sentence_ids
        }
        component_merge_used = defaultdict(int)
        def merge_marked_candidates(candidate_positions):
            did_merge = False
            merged_previous_components = set()
            for previous_position in sorted(candidate_positions):
                # Paper Eq. `eq:cross-layer-entity-binding`: r must belong
                # to Dep(k); disallowed relation layers cannot bind.
                if (
                    allowed_previous_subquestions is not None
                    and previous_subquestion_index_by_position[previous_position]
                    not in allowed_previous_subquestions
                ):
                    continue
                previous_sentence_id = previous_sentence_ids[previous_position]
                previous_component = previous_component_by_sentence_id[
                    previous_sentence_id
                ]
                if (
                    max_cross_subquestion_merges_per_component is not None
                    and component_merge_used[previous_component]
                    >= max_cross_subquestion_merges_per_component
                ):
                    continue
                if previous_component in merged_previous_components:
                    continue
                previous_entities = entity_set_by_sentence_id[previous_sentence_id]
                # The second binding condition is a non-empty intersection
                # between the two relation-instance entity interfaces.
                shared_entities = current_entities & previous_entities
                if not shared_entities and enable_entity_expansion_merge:
                    shared_entities = set()
                    current_expanded_entities = get_expanded_entity_set(
                        current_sentence_id
                    )
                    previous_expanded_entities = get_expanded_entity_set(
                        previous_sentence_id
                    )
                    shared_entities.update(
                        f"expanded:{entity}"
                        for entity in (
                            current_expanded_entities & previous_expanded_entities
                        )
                    )
                if not shared_entities:
                    continue
                if not use_entity_merge_budget:
                    if union_find.find(current_sentence_id) != union_find.find(
                        previous_sentence_id
                    ):
                        union_find.union(current_sentence_id, previous_sentence_id)
                        component_merge_used[previous_component] += 1
                        did_merge = True
                    continue
                # Enforce u(e) < B(e), favoring the least frequent shared
                # entity when more than one binding identity is available.
                merge_entity = choose_entity_for_budgeted_merge(
                    shared_entities,
                    entity_frequencies or {},
                    entity_merge_budget,
                    entity_merge_used,
                )
                if merge_entity is None:
                    continue
                if union_find.find(current_sentence_id) != union_find.find(
                    previous_sentence_id
                ):
                    union_find.union(current_sentence_id, previous_sentence_id)
                    entity_merge_used[merge_entity] += 1
                    component_merge_used[previous_component] += 1
                    did_merge = True
                    merged_previous_components.add(previous_component)
                    if (
                        max_previous_components_per_current_sentence is not None
                        and len(merged_previous_components)
                        >= max_previous_components_per_current_sentence
                    ):
                        break
            return did_merge

        for current_sentence_id in current_sentence_ids:
            union_find.add(current_sentence_id)
            current_entities = entity_set_by_sentence_id[current_sentence_id]
            if not current_entities:
                continue

            exact_candidate_positions = set()
            for entity in current_entities:
                if (
                    use_entity_merge_budget
                    and entity_merge_used[entity]
                    >= entity_merge_budget.get(entity, 1)
                ):
                    continue
                exact_candidate_positions.update(
                    previous_positions_by_entity.get(entity, ())
                )

            did_exact_merge = False
            if exact_candidate_positions:
                did_exact_merge = merge_marked_candidates(exact_candidate_positions)

            if enable_entity_expansion_merge and not did_exact_merge:
                expansion_candidate_positions = set()
                current_expanded_entities = selected_by_sentence_id[
                    current_sentence_id
                ].get("expanded_entities", []) or []
                for entity in current_expanded_entities:
                    if entity in current_entities:
                        continue
                    if (
                        use_entity_merge_budget
                        and entity_merge_used[f"expanded:{entity}"]
                        >= entity_merge_budget.get(f"expanded:{entity}", 1)
                    ):
                        continue
                    expansion_candidate_positions.update(
                        previous_positions_by_expanded_entity.get(entity, ())
                    )
                if expansion_candidate_positions:
                    merge_marked_candidates(expansion_candidate_positions)
        previous_sentence_ids.extend(current_sentence_ids)
        for current_sentence_id in current_sentence_ids:
            previous_position = len(previous_subquestion_index_by_position)
            previous_subquestion_index_by_position.append(subquestion_index)
            for entity in entity_set_by_sentence_id[current_sentence_id]:
                previous_positions_by_entity[entity].append(previous_position)
            if enable_entity_expansion_merge:
                for entity in (
                    selected_by_sentence_id[current_sentence_id].get(
                        "expanded_entities", []
                    )
                    or []
                ):
                    previous_positions_by_expanded_entity[entity].append(
                        previous_position
                    )

    if allow_intra_subquestion_merge:
        # Cross-layer construction above remains unchanged. Intra-layer edges are
        # added afterward so they cannot displace an existing cross-layer merge.
        for current_sentence_ids in sentence_ids_by_subquestion:
            previous_sentence_ids_in_layer = []
            previous_positions_by_entity_in_layer = defaultdict(list)
            for current_sentence_id in current_sentence_ids:
                union_find.add(current_sentence_id)
                current_entities = entity_set_by_sentence_id[current_sentence_id]
                candidate_positions = set()
                for entity in current_entities:
                    if (
                        use_entity_merge_budget
                        and entity_merge_used[entity]
                        >= entity_merge_budget.get(entity, 1)
                    ):
                        continue
                    candidate_positions.update(
                        previous_positions_by_entity_in_layer.get(entity, ())
                    )

                for previous_position in sorted(candidate_positions):
                    previous_sentence_id = previous_sentence_ids_in_layer[
                        previous_position
                    ]
                    if union_find.find(current_sentence_id) == union_find.find(
                        previous_sentence_id
                    ):
                        continue
                    shared_entities = set(
                        current_entities
                        & entity_set_by_sentence_id[previous_sentence_id]
                    )
                    if not shared_entities:
                        continue
                    if use_entity_merge_budget:
                        merge_entity = choose_entity_for_budgeted_merge(
                            shared_entities,
                            entity_frequencies or {},
                            entity_merge_budget,
                            entity_merge_used,
                        )
                        if merge_entity is None:
                            continue
                        entity_merge_used[merge_entity] += 1
                    union_find.union(current_sentence_id, previous_sentence_id)

                current_position = len(previous_sentence_ids_in_layer)
                previous_sentence_ids_in_layer.append(current_sentence_id)
                for entity in current_entities:
                    previous_positions_by_entity_in_layer[entity].append(
                        current_position
                    )

    # Paper Eq. `eq:question-anchored-group-merge`: the full-question relation
    # virtually joins local branches that contain question-interface entities.
    question_entity_matches_by_sentence_id = {}
    if merge_groups_by_question_entities_enabled:
        question_entity_set = {
            entity
            for entity in (question_entities or [])
            if is_question_entity_merge_anchor(
                entity,
                entity_frequencies=entity_frequencies,
            )
        }
        if question_entity_set:
            question_entity_keys = {
                (
                    question_entity_merge_key_by_entity.get(entity)
                    if question_entity_merge_key_by_entity is not None
                    and question_entity_merge_key_by_entity.get(entity) is not None
                    else normalize_question_entity_merge_key(entity)
                )
                for entity in question_entity_set
            }
            anchor_sentence_id = None
            merged_matches = set()
            normalized_entity_key_by_entity = {}
            for sentence_id, sentence_entities in entity_set_by_sentence_id.items():
                if sentence_id not in union_find.parent:
                    continue
                matched_entities = set()
                for entity in sentence_entities:
                    normalized_key = normalized_entity_key_by_entity.get(entity)
                    if normalized_key is None:
                        if question_entity_merge_key_by_entity is not None:
                            normalized_key = question_entity_merge_key_by_entity.get(
                                entity
                            )
                        if normalized_key is None:
                            normalized_key = normalize_question_entity_merge_key(entity)
                        normalized_entity_key_by_entity[entity] = normalized_key
                    if normalized_key in question_entity_keys:
                        matched_entities.add(entity)
                if not matched_entities:
                    continue
                if anchor_sentence_id is None:
                    anchor_sentence_id = sentence_id
                else:
                    union_find.union(anchor_sentence_id, sentence_id)
                merged_matches.update(matched_entities)
            if anchor_sentence_id is not None:
                question_entity_matches_by_sentence_id[anchor_sentence_id] = sorted(
                    merged_matches
                )

    groups = []
    for group in union_find.groups():
        if lazy_group_details:
            details = collect_sentence_group_sort_candidate(
                group,
                selected_by_sentence_id,
                supporting_titles=supporting_titles,
                supporting_sentences=supporting_sentences,
                entity_set_by_sentence_id=entity_set_by_sentence_id,
            )
        else:
            details = collect_sentence_group_details(
                group,
                selected_by_sentence_id,
                supporting_titles=supporting_titles,
                supporting_sentences=supporting_sentences,
            )
        matched = None
        for sentence_id in group:
            matched = question_entity_matches_by_sentence_id.get(sentence_id)
            if matched:
                break
        if matched:
            details["question_entity_matches"] = matched
        groups.append(details)
    return groups


def entity_sentence_frequency(entity_frequencies, entity):
    value = entity_frequencies.get(entity)
    if isinstance(value, dict):
        return value.get("sentence_frequency", 1) or 1
    if value is None:
        return 1
    return value or 1


def build_entity_merge_budgets(
    entity_frequencies,
    base=12,
    min_budget=1,
    max_budget=12,
):
    """Compute B(e)=clip(ceil(beta/sqrt(f(e))), B_min, B_max).

    Paper correspondence: paragraph "Relation as Constraint: Controlled
    Evidence Assembly", Eq. `eq:frequency-aware-binding-budget`.
    """
    budgets = {}
    for entity in entity_frequencies:
        sentence_frequency = entity_sentence_frequency(entity_frequencies, entity)
        budget = math.ceil(base / math.sqrt(sentence_frequency))
        budgets[entity] = max(min_budget, min(max_budget, budget))
    return budgets


def choose_entity_for_budgeted_merge(
    shared_entities,
    entity_frequencies,
    entity_merge_budget,
    entity_merge_used,
):
    """Select a shared entity satisfying u(e) < B(e).

    Lower-frequency identities are tried first to implement the paper's
    selectivity preference. Paper correspondence: Eq.
    `eq:cross-layer-entity-binding` and its following explanation.
    """
    ranked_entities = sorted(
        shared_entities,
        key=lambda entity: (
            entity_sentence_frequency(entity_frequencies, entity),
            entity_merge_used[entity],
            entity,
        ),
    )
    for entity in ranked_entities:
        budget = entity_merge_budget.get(entity)
        if budget is None:
            budget = 1
        if entity_merge_used[entity] < budget:
            return entity
    return None


def build_question_entity_sets_from_retrieval_payload(
    sample,
    subquestions,
    retrieval_payload,
    entity_frequencies=None,
    question_entities=None,
    top_k_groups=3,
    prioritize_question_entity_groups=False,
    disable_intra_subquestion_merge=False,
    enable_single_subquestion_intra_merge=False,
    use_entity_merge_budget=False,
    entity_merge_budget_base=12,
    entity_merge_budget_min=1,
    entity_merge_budget_max=12,
    max_cross_subquestion_merges_per_component=None,
    compress_large_group_top_n_per_subquestion=None,
    compress_large_group_min_titles=None,
    compress_large_group_min_sentences=None,
    sentence_order_mode=SENTENCE_ORDER_ORIGINAL,
    max_previous_components_per_current_sentence=1,
    restrict_placeholder_merge_to_dependency_subtree=False,
    advanced_entity_merge=ADVANCED_ENTITY_MERGE_NONE,
    merge_groups_by_question_entities_enabled=False,
    entity_merge_budgets=None,
    question_entity_merge_key_by_entity=None,
):
    """Execute controlled assembly, group ranking, and final compression.

    Paper correspondence: paragraph "Relation as Constraint: Controlled
    Evidence Assembly", Eqs. `eq:frequency-aware-binding-budget` through
    `eq:question-anchored-group-merge`.
    """
    advanced_entity_merge = resolve_advanced_entity_merge_mode(advanced_entity_merge)
    merge_flags = advanced_entity_merge_flags(advanced_entity_merge)
    selected_by_sentence_id = retrieval_payload["selected_by_sentence_id"]
    sentence_ids_by_subquestion = retrieval_payload["sentence_ids_by_subquestion"]
    subquestion_results = retrieval_payload["subquestion_results"]
    supporting_titles = sample.get("supporting_titles", [])
    supporting_sentences = sample.get("supporting_sentences", [])
    use_legacy_single_subquestion_merge = len(subquestions) == 1 and (
        enable_single_subquestion_intra_merge or not disable_intra_subquestion_merge
    )
    allowed_previous_subquestions_by_subquestion = None
    if restrict_placeholder_merge_to_dependency_subtree:
        allowed_previous_subquestions_by_subquestion = (
            build_placeholder_dependency_merge_sources(subquestions)
        )
    if not use_legacy_single_subquestion_merge:
        groups = build_cross_subquestion_sentence_groups(
            selected_by_sentence_id,
            sentence_ids_by_subquestion,
            supporting_titles=supporting_titles,
            supporting_sentences=supporting_sentences,
            entity_frequencies=entity_frequencies,
            use_entity_merge_budget=use_entity_merge_budget,
            entity_merge_budget_base=entity_merge_budget_base,
            entity_merge_budget_min=entity_merge_budget_min,
            entity_merge_budget_max=entity_merge_budget_max,
            max_cross_subquestion_merges_per_component=(
                max_cross_subquestion_merges_per_component
            ),
            max_previous_components_per_current_sentence=(
                max_previous_components_per_current_sentence
            ),
            allowed_previous_subquestions_by_subquestion=(
                allowed_previous_subquestions_by_subquestion
            ),
            entity_merge_budgets=entity_merge_budgets,
            lazy_group_details=True,
            question_entities=question_entities,
            merge_groups_by_question_entities_enabled=(
                merge_groups_by_question_entities_enabled
            ),
            allow_intra_subquestion_merge=not disable_intra_subquestion_merge,
            question_entity_merge_key_by_entity=(
                question_entity_merge_key_by_entity
            ),
            **merge_flags,
        )
    else:
        union_find = UnionFind()
        for sentence_ids in sentence_ids_by_subquestion:
            for sentence_id in sentence_ids:
                union_sentence_entities(
                    union_find,
                    selected_by_sentence_id[sentence_id],
                )

        question_entity_matches_by_entity = {}
        if merge_groups_by_question_entities_enabled:
            question_entity_set = {
                entity
                for entity in (question_entities or [])
                if is_question_entity_merge_anchor(
                    entity,
                    entity_frequencies=entity_frequencies,
                )
            }
            question_entity_keys = {
                normalize_question_entity_merge_key(entity)
                for entity in question_entity_set
            }
            matched_question_entities = [
                entity
                for entity in union_find.parent
                if normalize_question_entity_merge_key(entity) in question_entity_keys
            ]
            if matched_question_entities:
                anchor_entity = sorted(matched_question_entities)[0]
                for entity in matched_question_entities:
                    union_find.union(anchor_entity, entity)
                question_entity_matches_by_entity[anchor_entity] = sorted(
                    matched_question_entities
                )
        selected_sentence_records = list(selected_by_sentence_id.values())
        groups = []
        for group in union_find.groups():
            details = collect_group_details(
                group,
                selected_sentence_records,
                supporting_titles=supporting_titles,
                supporting_sentences=supporting_sentences,
            )
            matched = None
            for entity in group:
                matched = question_entity_matches_by_entity.get(entity)
                if matched:
                    break
            if matched:
                details["question_entity_matches"] = matched
            groups.append(details)
    if prioritize_question_entity_groups:
        group_sort_key = question_anchored_group_candidate_sort_key
    else:
        group_sort_key = group_candidate_sort_key
    groups = stable_top_n_groups(groups, top_k_groups, key=group_sort_key)
    groups = materialize_sentence_group_details_list(
        groups,
        selected_by_sentence_id,
        supporting_titles=supporting_titles,
        supporting_sentences=supporting_sentences,
    )
    groups = compress_large_groups_by_subquestion_top_n(
        groups,
        supporting_titles=supporting_titles,
        supporting_sentences=supporting_sentences,
        top_n_per_subquestion=compress_large_group_top_n_per_subquestion,
        min_titles=compress_large_group_min_titles,
        min_sentences=compress_large_group_min_sentences,
    )
    if sentence_order_mode not in POST_RETRIEVAL_SENTENCE_ORDER_MODES:
        groups = order_groups_sentences(groups, mode=sentence_order_mode)

    return {
        "sample_index": sample["sample_index"],
        "id": sample["id"],
        "question": sample["question"],
        "question_entities": question_entities or [],
        "answer": sample.get("answer"),
        "answer_aliases": sample.get("answer_aliases", []),
        "supporting_paragraphs": sample.get("supporting_paragraphs", []),
        "supporting_titles": supporting_titles,
        "supporting_sentences": supporting_sentences,
        "subquestions": subquestion_results,
        # Stable output field for readers of earlier retrieval artifacts.
        "max_previous_components_by_subquestion": None,
        "allowed_previous_subquestions_by_subquestion": (
            [
                sorted(allowed) if allowed is not None else None
                for allowed in allowed_previous_subquestions_by_subquestion
            ]
            if allowed_previous_subquestions_by_subquestion is not None
            else None
        ),
        "top_entity_groups": groups,
    }


def build_question_entity_sets(
    sample,
    subquestions,
    sentence_records,
    sentence_embeddings,
    embedding_model,
    entity_frequencies=None,
    question_entities=None,
    top_n_sentences_per_subquestion=(5,),
    dynamic_top_n_sentences_by_placeholder=False,
    normalize_placeholder_queries_for_embedding=False,
    non_retrieval_subquestion_top_n=None,
    top_k_groups=3,
    prioritize_question_entity_groups=False,
    first_subquestion_query_instruction=DEFAULT_FIRST_SUBQUESTION_QUERY_INSTRUCTION,
    followup_subquestion_query_instruction=DEFAULT_FOLLOWUP_SUBQUESTION_QUERY_INSTRUCTION,
    include_supporting_title_diagnostics=False,
    disable_intra_subquestion_merge=False,
    enable_single_subquestion_intra_merge=False,
    use_entity_merge_budget=False,
    entity_merge_budget_base=12,
    entity_merge_budget_min=1,
    entity_merge_budget_max=12,
    max_cross_subquestion_merges_per_component=None,
    compress_large_group_top_n_per_subquestion=None,
    compress_large_group_min_titles=None,
    compress_large_group_min_sentences=None,
    sentence_order_mode=SENTENCE_ORDER_ORIGINAL,
    max_previous_components_per_current_sentence=1,
    restrict_placeholder_merge_to_dependency_subtree=False,
    advanced_entity_merge=ADVANCED_ENTITY_MERGE_NONE,
    merge_groups_by_question_entities_enabled=False,
    entity_merge_budgets=None,
):
    retrieval_payload = prepare_question_retrieval_payload(
        subquestions,
        sentence_records,
        sentence_embeddings,
        embedding_model,
        top_n_sentences_per_subquestion=top_n_sentences_per_subquestion,
        dynamic_top_n_sentences_by_placeholder=(
            dynamic_top_n_sentences_by_placeholder
        ),
        normalize_placeholder_queries_for_embedding=(
            normalize_placeholder_queries_for_embedding
        ),
        non_retrieval_subquestion_top_n=non_retrieval_subquestion_top_n,
        first_subquestion_query_instruction=first_subquestion_query_instruction,
        followup_subquestion_query_instruction=followup_subquestion_query_instruction,
        include_supporting_title_diagnostics=include_supporting_title_diagnostics,
    )
    return build_question_entity_sets_from_retrieval_payload(
        sample,
        subquestions,
        retrieval_payload,
        entity_frequencies=entity_frequencies,
        question_entities=question_entities,
        top_k_groups=top_k_groups,
        prioritize_question_entity_groups=prioritize_question_entity_groups,
        disable_intra_subquestion_merge=disable_intra_subquestion_merge,
        enable_single_subquestion_intra_merge=(
            enable_single_subquestion_intra_merge
        ),
        use_entity_merge_budget=use_entity_merge_budget,
        entity_merge_budget_base=entity_merge_budget_base,
        entity_merge_budget_min=entity_merge_budget_min,
        entity_merge_budget_max=entity_merge_budget_max,
        max_cross_subquestion_merges_per_component=(
            max_cross_subquestion_merges_per_component
        ),
        compress_large_group_top_n_per_subquestion=(
            compress_large_group_top_n_per_subquestion
        ),
        compress_large_group_min_titles=compress_large_group_min_titles,
        compress_large_group_min_sentences=compress_large_group_min_sentences,
        sentence_order_mode=sentence_order_mode,
        max_previous_components_per_current_sentence=(
            max_previous_components_per_current_sentence
        ),
        restrict_placeholder_merge_to_dependency_subtree=(
            restrict_placeholder_merge_to_dependency_subtree
        ),
        advanced_entity_merge=advanced_entity_merge,
        merge_groups_by_question_entities_enabled=(
            merge_groups_by_question_entities_enabled
        ),
        entity_merge_budgets=entity_merge_budgets,
    )


def init_question_worker(config):
    global _QUESTION_WORKER_CONFIG
    _QUESTION_WORKER_CONFIG = config
    # The inherited retrieval payload is acyclic and read-only. Scanning it in
    # every fork worker causes large cyclic-GC pauses on high-recall runs.
    gc.disable()


def build_timed_question_entity_sets(task, grouping_options):
    sample, subquestions, retrieval_payload, question_entities = task
    grouping_started = time.perf_counter()
    result = build_question_entity_sets_from_retrieval_payload(
        sample,
        subquestions,
        retrieval_payload,
        question_entities=question_entities,
        **grouping_options,
    )
    result["_grouping_time_sec"] = time.perf_counter() - grouping_started
    return result


def build_question_entity_sets_fork_worker(task_index):
    return build_timed_question_entity_sets(
        _QUESTION_WORKER_TASKS[task_index], _QUESTION_WORKER_CONFIG
    )


def collect_retrieval_query_timings(results, query_timings=None):
    records = []
    durations = []
    latencies = []
    for question_index, result in enumerate(results):
        duration = float(result.pop("_grouping_time_sec", 0.0) or 0.0)
        durations.append(duration)
        record = {
            "sample_index": result.get("sample_index"),
            "id": result.get("id"),
            "grouping_time_sec": round_seconds(duration),
        }
        if query_timings is not None:
            stage_timing = query_timings[question_index]
            stage_timing["question_grouping_time_sec"] = duration
            latency = sum(
                float(stage_timing.get(key, 0.0) or 0.0)
                for key in QUERY_LATENCY_STAGE_TIMING_KEYS
            )
            latencies.append(latency)
            record.update(
                {
                    "decomposition_time_sec": round_seconds(
                        stage_timing["question_decomposition_time_sec"]
                    ),
                    "query_embeddings_time_sec": round_seconds(
                        stage_timing["question_query_embeddings_time_sec"]
                    ),
                    "retrieval_search_time_sec": round_seconds(
                        stage_timing["question_retrieval_search_time_sec"]
                    ),
                    "retrieval_payloads_time_sec": round_seconds(
                        stage_timing["question_retrieval_payloads_time_sec"]
                    ),
                    "latency_sec": round_seconds(latency),
                }
            )
        records.append(record)
    total = sum(durations)
    count = len(durations)
    summary = {
        "count": count,
        "avg_retrieval_time_sec": round_seconds(total / count if count else 0.0),
        "min_retrieval_time_sec": round_seconds(min(durations) if durations else 0.0),
        "max_retrieval_time_sec": round_seconds(max(durations) if durations else 0.0),
        "total_retrieval_time_sec": round_seconds(total),
    }
    if query_timings is not None:
        summary["latency"] = {
            "count": len(latencies),
            "mean_latency_sec": round_seconds(
                sum(latencies) / len(latencies) if latencies else 0.0
            ),
            "p50_latency_sec": round_seconds(
                np.percentile(latencies, 50) if latencies else 0.0
            ),
            "p95_latency_sec": round_seconds(
                np.percentile(latencies, 95) if latencies else 0.0
            ),
            "min_latency_sec": round_seconds(min(latencies) if latencies else 0.0),
            "max_latency_sec": round_seconds(max(latencies) if latencies else 0.0),
        }
    return records, summary


def load_or_build_preprocessing(
    dataset_name,
    dataset_dir,
    corpus_path,
    cache_dir,
    spacy_model,
    spacy_batch_size,
    force_preprocess=False,
    normalize_spacy_entities=True,
    questions=None,
    corpus_tag_override=None,
):
    transform = load_or_transform_corpus(
        dataset_name,
        dataset_dir,
        corpus_path=corpus_path,
        corpus_tag_override=corpus_tag_override,
    )
    passages = transform["passages"]
    corpus_tag = transform["corpus_tag"]
    fingerprint = corpus_fingerprint(passages)
    cached = None
    if not force_preprocess:
        cached = load_cached_preprocessing(
            dataset_name,
            fingerprint,
            spacy_model,
            cache_dir,
            corpus_tag=corpus_tag,
            normalize_spacy_entities=normalize_spacy_entities,
        )
    if cached is None:
        cached = preprocess_dataset(
            dataset_name=dataset_name,
            dataset_dir=dataset_dir,
            corpus_path=corpus_path,
            cache_dir=cache_dir,
            spacy_model=spacy_model,
            batch_size=spacy_batch_size,
            force=True,
            passages=passages,
            questions=questions,
            corpus_tag=corpus_tag,
            normalize_spacy_entities=normalize_spacy_entities,
        )
    elif questions is not None:
        cached["question_entities"] = load_or_build_question_entities(
            dataset_name,
            questions,
            spacy_model=spacy_model,
            cache_dir=cache_dir,
            corpus_tag=corpus_tag,
            batch_size=spacy_batch_size,
            force=force_preprocess,
            normalize_spacy_entities=normalize_spacy_entities,
        )
    cached["corpus_transform_metadata"] = transform["metadata"]
    cached["rewrite_metadata"] = transform["metadata"]
    cached["passages"] = passages
    return cached


@suspend_gc_during_call
def run_entity_set_retrieval(
    dataset_path="dataset/musique.json",
    dataset_name="musique",
    dataset_dir="dataset",
    corpus_path=None,
    corpus_tag=None,
    cache_dir="cache",
    output_path="outputs/musique_entity_sets.json",
    cache_root=None,
    spacy_model=DEFAULT_SPACY_MODEL,
    embedding_model_name=DEFAULT_EMBEDDING_MODEL,
    sentence_text_mode=SENTENCE_TEXT_MODE_SENTENCE,
    sentence_entity_mode=SENTENCE_ENTITY_MODE_SENTENCE,
    deduplicate_synthetic_sentences=False,
    top_n_sentences_per_subquestion=(5,),
    dynamic_top_n_sentences_by_placeholder=False,
    normalize_placeholder_queries_for_embedding=False,
    non_retrieval_subquestion_top_n=None,
    disable_intra_subquestion_merge=False,
    enable_single_subquestion_intra_merge=False,
    use_entity_merge_budget=False,
    entity_merge_budget_base=12,
    entity_merge_budget_min=1,
    entity_merge_budget_max=12,
    max_cross_subquestion_merges_per_component=None,
    top_k_groups=3,
    prioritize_question_entity_groups=False,
    entity_title_closure_max_sentences=None,
    entity_title_closure_max_promotions=0,
    entity_title_closure_promotion_target_rank_limit=None,
    entity_title_closure_source_rank_limit=1,
    entity_title_closure_min_title_words=2,
    question_limit=None,
    spacy_batch_size=32,
    embedding_batch_size=64,
    embedding_device=None,
    prebuild_devices=None,
    embedding_torch_dtype=None,
    embedding_local_files_only=False,
    force_preprocess=False,
    force_embeddings=False,
    force_entity_expansion=False,
    entity_expansion_embedding_model=DEFAULT_EMBEDDING_MODEL,
    entity_expansion_device=None,
    entity_expansion_devices=None,
    entity_expansion_torch_dtype=None,
    entity_expansion_threshold=DEFAULT_ENTITY_EXPANSION_THRESHOLD,
    entity_expansion_margin=DEFAULT_ENTITY_EXPANSION_MARGIN,
    entity_expansion_batch_size=32,
    entity_expansion_vector_cache_shard_size=(
        DEFAULT_ENTITY_EXPANSION_VECTOR_CACHE_SHARD_SIZE
    ),
    normalize_spacy_entities=True,
    use_question_title_alias_grounding=None,
    include_full_title_entity_grounding=True,
    include_title_ner_entity_grounding=True,
    first_subquestion_query_instruction=DEFAULT_FIRST_SUBQUESTION_QUERY_INSTRUCTION,
    followup_subquestion_query_instruction=DEFAULT_FOLLOWUP_SUBQUESTION_QUERY_INSTRUCTION,
    include_supporting_title_diagnostics=False,
    question_retrieval_batch_size=1,
    question_retrieval_search_device=None,
    compress_large_group_top_n_per_subquestion=None,
    compress_large_group_min_titles=None,
    compress_large_group_min_sentences=None,
    sentence_order_mode=SENTENCE_ORDER_ORIGINAL,
    question_workers=1,
    decomposition_source=DECOMPOSITION_SOURCE_LLM,
    decomposition_llm_model=DEFAULT_DECOMPOSITION_MODEL,
    decomposition_enable_thinking=False,
    decomposition_workers=1,
    decomposition_retries=2,
    decomposition_connection_error_cooldown_threshold=0,
    decomposition_connection_error_cooldown_window=60.0,
    decomposition_connection_error_cooldown_seconds=60.0,
    force_decomposition_cache=False,
    no_decomposition_cache=False,
    max_previous_components_per_current_sentence=1,
    restrict_placeholder_merge_to_dependency_subtree=False,
    advanced_entity_merge=ADVANCED_ENTITY_MERGE_NONE,
    merge_groups_by_question_entities=False,
):
    preprocess_started = time.perf_counter()
    preprocess_timing = {
        "Spacy_time_sec": 0.0,
        "expansion_time_sec": 0.0,
        "retrieval_setup_time_sec": 0.0,
        "question_decomposition_time_sec": 0.0,
        "question_query_embeddings_time_sec": 0.0,
        "question_retrieval_search_time_sec": 0.0,
        "question_retrieval_payloads_time_sec": 0.0,
    }
    validate_sentence_text_mode(sentence_text_mode)
    validate_sentence_entity_mode(sentence_entity_mode)
    if use_question_title_alias_grounding is None:
        # Preserve legacy sentence-only workflows unless they explicitly opt in.
        use_question_title_alias_grounding = (
            sentence_entity_mode == SENTENCE_ENTITY_MODE_TITLE_SENTENCE
        )
    if (
        max_previous_components_per_current_sentence is not None
        and max_previous_components_per_current_sentence < 1
    ):
        raise ValueError(
            "max_previous_components_per_current_sentence must be >= 1 or None, "
            f"got {max_previous_components_per_current_sentence!r}"
        )
    if (
        dynamic_top_n_sentences_by_placeholder
        and len(top_n_sentences_per_subquestion) != 2
    ):
        raise ValueError(
            "dynamic_top_n_sentences_by_placeholder requires exactly two "
            "top_n_sentences_per_subquestion values: "
            "[no_placeholder_top_n, placeholder_top_n]"
        )
    if (
        non_retrieval_subquestion_top_n is not None
        and non_retrieval_subquestion_top_n < 0
    ):
        raise ValueError(
            "non_retrieval_subquestion_top_n must be >= 0 or None, "
            f"got {non_retrieval_subquestion_top_n!r}"
        )
    if question_retrieval_batch_size is not None and question_retrieval_batch_size < 1:
        raise ValueError(
            "question_retrieval_batch_size must be >= 1, "
            f"got {question_retrieval_batch_size!r}"
        )
    if decomposition_source not in DECOMPOSITION_SOURCES:
        raise ValueError(
            f"decomposition_source must be one of {sorted(DECOMPOSITION_SOURCES)}, "
            f"got {decomposition_source!r}"
        )
    advanced_entity_merge = resolve_advanced_entity_merge_mode(advanced_entity_merge)
    embedding_devices = normalize_embedding_devices(embedding_device)
    primary_device = primary_embedding_device(embedding_device)
    use_multi_device_query_embedding = len(embedding_devices) > 1

    dataset_adapter = get_dataset_adapter(dataset_name)
    all_questions = dataset_adapter.load_questions(dataset_path)
    questions = all_questions
    if question_limit is not None:
        questions = all_questions[:question_limit]
    retrieval_query_timings = initialize_retrieval_query_timings(questions)

    spacy_started = time.perf_counter()
    preprocessing = load_or_build_preprocessing(
        dataset_name,
        dataset_dir,
        corpus_path,
        cache_dir,
        spacy_model,
        spacy_batch_size,
        force_preprocess,
        normalize_spacy_entities=normalize_spacy_entities,
        questions=all_questions,
        corpus_tag_override=corpus_tag,
    )
    preprocess_timing["Spacy_time_sec"] = time.perf_counter() - spacy_started
    sentence_records = preprocessing["sentence_records"]
    entity_frequencies = preprocessing.get("entity_frequencies", {})
    entity_merge_budgets = None
    if use_entity_merge_budget:
        entity_merge_budgets = build_entity_merge_budgets(
            entity_frequencies,
            base=entity_merge_budget_base,
            min_budget=entity_merge_budget_min,
            max_budget=entity_merge_budget_max,
        )
    embedding_cache_root = Path(cache_root or preprocessing["cache_root"])
    sentence_records_path = None
    expansion_started = time.perf_counter()
    if advanced_entity_merge == ADVANCED_ENTITY_MERGE_EXPANSION and not cache_root:
        sentence_records, sentence_records_path = load_or_build_expansion_sentence_records(
            preprocessing=preprocessing,
            passages=preprocessing["passages"],
            dataset_name=dataset_name,
            dataset_dir=dataset_dir,
            cache_dir=cache_dir,
            spacy_model=spacy_model,
            embedding_model=entity_expansion_embedding_model,
            device=entity_expansion_device,
            devices=entity_expansion_devices,
            torch_dtype=entity_expansion_torch_dtype,
            threshold=entity_expansion_threshold,
            margin=entity_expansion_margin,
            batch_size=entity_expansion_batch_size,
            vector_cache_shard_size=entity_expansion_vector_cache_shard_size,
            force=force_entity_expansion,
            normalize_spacy_entities=normalize_spacy_entities,
        )
        sentence_records = copy_title_entities_from_base_records(
            sentence_records,
            preprocessing["sentence_records"],
        )
    elif cache_root:
        sentence_records_path = resolve_sentence_records_from_cache_root(
            embedding_cache_root,
            advanced_entity_merge,
        )
        sentence_records = read_json(sentence_records_path)
        sentence_records = copy_title_entities_from_base_records(
            sentence_records,
            preprocessing["sentence_records"],
        )
    preprocess_timing["expansion_time_sec"] = time.perf_counter() - expansion_started
    sentence_records = apply_sentence_entity_mode(
        sentence_records,
        sentence_entity_mode=sentence_entity_mode,
        include_full_title_entity_grounding=include_full_title_entity_grounding,
        include_title_ner_entity_grounding=include_title_ner_entity_grounding,
    )
    question_entity_merge_key_by_entity = None
    if merge_groups_by_question_entities:
        question_entity_merge_key_by_entity = {}
        for record in sentence_records:
            for entity in record.get("entities", []):
                if entity not in question_entity_merge_key_by_entity:
                    question_entity_merge_key_by_entity[entity] = (
                        normalize_question_entity_merge_key(entity)
                    )
    sentence_record_count_before_deduplication = len(sentence_records)
    if deduplicate_synthetic_sentences:
        sentence_records = deduplicate_synthetic_sentence_records(sentence_records)
    deduplicated_sentence_count = (
        sentence_record_count_before_deduplication - len(sentence_records)
    )
    if deduplicated_sentence_count:
        embedding_cache_root = (
            Path(embedding_cache_root)
            / "retrieval_views"
            / "synthetic_text_dedup_v1"
        )
        sentence_records_path = embedding_cache_root / "sentence_records.json"
        write_json(sentence_records_path, sentence_records)
    title_aliases = []
    if (
        sentence_entity_mode == SENTENCE_ENTITY_MODE_TITLE_SENTENCE
        or use_question_title_alias_grounding
    ):
        title_aliases = build_unique_title_aliases(sentence_records)

    embedding_model = None
    if not prebuild_devices and not use_multi_device_query_embedding:
        embedding_model = load_embedding_model(
            embedding_model_name,
            device=primary_device,
            torch_dtype=embedding_torch_dtype,
            local_files_only=embedding_local_files_only,
        )
    sentence_embeddings = load_or_build_sentence_embeddings(
        sentence_records,
        embedding_model_name,
        embedding_cache_root,
        batch_size=embedding_batch_size,
        device=primary_device,
        embedding_devices=prebuild_devices,
        torch_dtype=embedding_torch_dtype,
        local_files_only=embedding_local_files_only,
        force=force_embeddings,
        embedding_model=embedding_model,
        sentence_text_mode=sentence_text_mode,
    )
    if embedding_model is None and not use_multi_device_query_embedding:
        embedding_model = load_embedding_model(
            embedding_model_name,
            device=primary_device,
            torch_dtype=embedding_torch_dtype,
            local_files_only=embedding_local_files_only,
        )
    question_entities_by_id = preprocessing.get("question_entities")
    if question_entities_by_id is None:
        question_entities_by_id = load_or_build_question_entities(
            dataset_name,
            all_questions,
            spacy_model=spacy_model,
            cache_dir=cache_dir,
            corpus_tag=preprocessing["metadata"].get("corpus_tag", "raw"),
            batch_size=spacy_batch_size,
            force=force_preprocess,
            normalize_spacy_entities=normalize_spacy_entities,
        )
    if (
        sentence_entity_mode == SENTENCE_ENTITY_MODE_TITLE_SENTENCE
        and use_question_title_alias_grounding
    ):
        question_entities_by_id = augment_question_entities_with_title_aliases(
            all_questions,
            question_entities_by_id,
            title_aliases,
        )

    decomposition_started = time.perf_counter()
    decomposition_items = [
        {
            "sample_index": sample["sample_index"],
            "id": sample["id"],
            "question": sample["question"],
        }
        for sample in questions
    ]
    decomposition_results = decompose_items(
        decomposition_items,
        model=decomposition_llm_model,
        enable_thinking=decomposition_enable_thinking,
        retries=decomposition_retries,
        workers=decomposition_workers,
        save_raw_response=False,
        dataset_name=dataset_name,
        cache_dir=cache_dir,
        use_cache=not no_decomposition_cache,
        force=force_decomposition_cache,
        connection_error_cooldown_threshold=(
            decomposition_connection_error_cooldown_threshold
        ),
        connection_error_cooldown_window=(
            decomposition_connection_error_cooldown_window
        ),
        connection_error_cooldown_seconds=(
            decomposition_connection_error_cooldown_seconds
        ),
    )
    decomposition_provider = CachedLLMDecompositionProvider.from_results(
        decomposition_results
    )
    question_items = []
    for question_index, sample in enumerate(
        progress_iter(
            questions,
            desc="Question decomposition",
            unit="q",
            position=0,
        )
    ):
        question_decomposition_started = time.perf_counter()
        subquestions = decomposition_provider.get_subquestions(sample)
        question_decomposition_elapsed = (
            time.perf_counter() - question_decomposition_started
        )
        if decomposition_results:
            question_decomposition_elapsed += float(
                decomposition_results[question_index].get(
                    "_decomposition_time_sec", 0.0
                )
                or 0.0
            )
        add_retrieval_query_timing(
            retrieval_query_timings,
            question_index,
            "question_decomposition_time_sec",
            question_decomposition_elapsed,
        )
        question_items.append((sample, subquestions))
    preprocess_timing["question_decomposition_time_sec"] = (
        time.perf_counter() - decomposition_started
    )
    if title_aliases and use_question_title_alias_grounding:
        decomposed_question_texts = [
            {
                "id": sample["id"],
                "question": " ".join(
                    [sample.get("question", "")]
                    + [
                        subquestion.get("question", "")
                        for subquestion in subquestions
                    ]
                ),
            }
            for sample, subquestions in question_items
        ]
        question_entities_by_id = augment_question_entities_with_title_aliases(
            decomposed_question_texts,
            question_entities_by_id,
            title_aliases,
        )
    unique_title_representative_records = {}
    if (
        (entity_title_closure_max_sentences or 0) > 0
        or (entity_title_closure_max_promotions or 0) > 0
    ):
        unique_title_representative_records = (
            build_entity_title_closure_representative_records(
                sentence_records,
                title_aliases,
            )
        )

    retrieval_payloads_started = time.perf_counter()
    query_embeddings_time_before = preprocess_timing[
        "question_query_embeddings_time_sec"
    ]
    retrieval_search_time_before = preprocess_timing[
        "question_retrieval_search_time_sec"
    ]
    if (
        (question_retrieval_batch_size or 1) > 1
        or question_retrieval_search_device
        or use_multi_device_query_embedding
    ):
        retrieval_payloads = prepare_question_retrieval_payloads_batched(
            question_items,
            sentence_records,
            sentence_embeddings,
            embedding_model,
            embedding_model_name=embedding_model_name,
            top_n_sentences_per_subquestion=top_n_sentences_per_subquestion,
            dynamic_top_n_sentences_by_placeholder=(
                dynamic_top_n_sentences_by_placeholder
            ),
            normalize_placeholder_queries_for_embedding=(
                normalize_placeholder_queries_for_embedding
            ),
            non_retrieval_subquestion_top_n=non_retrieval_subquestion_top_n,
            first_subquestion_query_instruction=first_subquestion_query_instruction,
            followup_subquestion_query_instruction=(
                followup_subquestion_query_instruction
            ),
            query_batch_size=question_retrieval_batch_size,
            query_embedding_devices=embedding_devices,
            embedding_torch_dtype=embedding_torch_dtype,
            embedding_local_files_only=embedding_local_files_only,
            search_device=question_retrieval_search_device,
            include_supporting_title_diagnostics=(
                include_supporting_title_diagnostics
            ),
            timing=preprocess_timing,
            query_timings=retrieval_query_timings,
        )
        for question_index, ((sample, subquestions), retrieval_payload) in enumerate(
            zip(question_items, retrieval_payloads)
        ):
            closure_started = time.perf_counter()
            inject_entity_title_closure_sentences(
                retrieval_payload,
                subquestions,
                unique_title_representative_records,
                max_sentences=entity_title_closure_max_sentences,
                source_rank_limit=entity_title_closure_source_rank_limit,
                min_title_words=entity_title_closure_min_title_words,
            )
            promote_selected_entity_title_closure_sentences(
                retrieval_payload,
                subquestions,
                unique_title_representative_records,
                max_promotions=entity_title_closure_max_promotions,
                source_rank_limit=entity_title_closure_source_rank_limit,
                target_rank_limit=(
                    entity_title_closure_promotion_target_rank_limit
                ),
                min_title_words=entity_title_closure_min_title_words,
            )
            add_retrieval_query_timing(
                retrieval_query_timings,
                question_index,
                "question_retrieval_payloads_time_sec",
                time.perf_counter() - closure_started,
            )
        question_payloads = [
            (
                sample,
                subquestions,
                retrieval_payload,
                question_entities_by_id.get(str(sample["id"]), []),
            )
            for (sample, subquestions), retrieval_payload in zip(
                question_items,
                retrieval_payloads,
            )
        ]
    else:
        question_payloads = []
        for question_index, (sample, subquestions) in enumerate(
            progress_iter(
                question_items,
                desc="Question retrieval",
                unit="q",
                position=0,
            )
        ):
            question_retrieval_started = time.perf_counter()
            question_embeddings_time_before = preprocess_timing[
                "question_query_embeddings_time_sec"
            ]
            question_search_time_before = preprocess_timing[
                "question_retrieval_search_time_sec"
            ]
            retrieval_payload = prepare_question_retrieval_payload(
                subquestions,
                sentence_records,
                sentence_embeddings,
                embedding_model,
                top_n_sentences_per_subquestion=top_n_sentences_per_subquestion,
                dynamic_top_n_sentences_by_placeholder=(
                    dynamic_top_n_sentences_by_placeholder
                ),
                normalize_placeholder_queries_for_embedding=(
                    normalize_placeholder_queries_for_embedding
                ),
                non_retrieval_subquestion_top_n=non_retrieval_subquestion_top_n,
                first_subquestion_query_instruction=(
                    first_subquestion_query_instruction
                ),
                followup_subquestion_query_instruction=(
                    followup_subquestion_query_instruction
                ),
                include_supporting_title_diagnostics=(
                    include_supporting_title_diagnostics
                ),
                timing=preprocess_timing,
            )
            inject_entity_title_closure_sentences(
                retrieval_payload,
                subquestions,
                unique_title_representative_records,
                max_sentences=entity_title_closure_max_sentences,
                source_rank_limit=entity_title_closure_source_rank_limit,
                min_title_words=entity_title_closure_min_title_words,
            )
            promote_selected_entity_title_closure_sentences(
                retrieval_payload,
                subquestions,
                unique_title_representative_records,
                max_promotions=entity_title_closure_max_promotions,
                source_rank_limit=entity_title_closure_source_rank_limit,
                target_rank_limit=(
                    entity_title_closure_promotion_target_rank_limit
                ),
                min_title_words=entity_title_closure_min_title_words,
            )
            question_retrieval_elapsed = (
                time.perf_counter() - question_retrieval_started
            )
            question_embeddings_elapsed = (
                preprocess_timing["question_query_embeddings_time_sec"]
                - question_embeddings_time_before
            )
            question_search_elapsed = (
                preprocess_timing["question_retrieval_search_time_sec"]
                - question_search_time_before
            )
            add_retrieval_query_timing(
                retrieval_query_timings,
                question_index,
                "question_query_embeddings_time_sec",
                question_embeddings_elapsed,
            )
            add_retrieval_query_timing(
                retrieval_query_timings,
                question_index,
                "question_retrieval_search_time_sec",
                question_search_elapsed,
            )
            add_retrieval_query_timing(
                retrieval_query_timings,
                question_index,
                "question_retrieval_payloads_time_sec",
                question_retrieval_elapsed
                - question_embeddings_elapsed
                - question_search_elapsed,
            )
            question_payloads.append(
                (
                    sample,
                    subquestions,
                    retrieval_payload,
                    question_entities_by_id.get(str(sample["id"]), []),
                )
            )

    retrieval_payloads_elapsed = time.perf_counter() - retrieval_payloads_started
    retrieval_query_embeddings_elapsed = (
        preprocess_timing["question_query_embeddings_time_sec"]
        - query_embeddings_time_before
    )
    retrieval_search_elapsed = (
        preprocess_timing["question_retrieval_search_time_sec"]
        - retrieval_search_time_before
    )
    preprocess_timing["question_retrieval_payloads_time_sec"] = max(
        0.0,
        retrieval_payloads_elapsed
        - retrieval_query_embeddings_elapsed
        - retrieval_search_elapsed,
    )

    preprocess_time = time.perf_counter() - preprocess_started
    classified_preprocess_time = sum(
        preprocess_timing[key]
        for key in (
            "Spacy_time_sec",
            "expansion_time_sec",
            "question_decomposition_time_sec",
            "question_query_embeddings_time_sec",
            "question_retrieval_search_time_sec",
            "question_retrieval_payloads_time_sec",
        )
    )
    preprocess_timing["retrieval_setup_time_sec"] = max(
        0.0, preprocess_time - classified_preprocess_time
    )

    grouping_started = time.perf_counter()
    grouping_options = {
        "entity_frequencies": entity_frequencies,
        "disable_intra_subquestion_merge": disable_intra_subquestion_merge,
        "enable_single_subquestion_intra_merge": (
            enable_single_subquestion_intra_merge
        ),
        "use_entity_merge_budget": use_entity_merge_budget,
        "entity_merge_budget_base": entity_merge_budget_base,
        "entity_merge_budget_min": entity_merge_budget_min,
        "entity_merge_budget_max": entity_merge_budget_max,
        "entity_merge_budgets": entity_merge_budgets,
        "max_cross_subquestion_merges_per_component": (
            max_cross_subquestion_merges_per_component
        ),
        "compress_large_group_top_n_per_subquestion": (
            compress_large_group_top_n_per_subquestion
        ),
        "compress_large_group_min_titles": compress_large_group_min_titles,
        "compress_large_group_min_sentences": compress_large_group_min_sentences,
        "sentence_order_mode": sentence_order_mode,
        "top_k_groups": top_k_groups,
        "prioritize_question_entity_groups": prioritize_question_entity_groups,
        "max_previous_components_per_current_sentence": (
            max_previous_components_per_current_sentence
        ),
        "restrict_placeholder_merge_to_dependency_subtree": (
            restrict_placeholder_merge_to_dependency_subtree
        ),
        "advanced_entity_merge": advanced_entity_merge,
        "merge_groups_by_question_entities_enabled": merge_groups_by_question_entities,
        "question_entity_merge_key_by_entity": (
            question_entity_merge_key_by_entity
        ),
    }
    if question_workers <= 1:
        results = [
            build_timed_question_entity_sets(task, grouping_options)
            for task in progress_iter(
                question_payloads,
                desc="Question groups",
                unit="q",
                position=0,
            )
        ]
    else:
        context = mp.get_context("fork")
        global _QUESTION_WORKER_TASKS
        _QUESTION_WORKER_TASKS = question_payloads
        try:
            with context.Pool(
                processes=question_workers,
                initializer=init_question_worker,
                initargs=(grouping_options,),
            ) as pool:
                results = list(
                    progress_iter(
                        pool.imap(
                            build_question_entity_sets_fork_worker,
                            range(len(question_payloads)),
                        ),
                        total=len(question_payloads),
                        desc="Question groups",
                        unit="q",
                        position=0,
                    )
                )
        finally:
            _QUESTION_WORKER_TASKS = None

    if sentence_order_mode in POST_RETRIEVAL_SENTENCE_ORDER_MODES:
        results = order_retrieval_results_sentences(
            results,
            mode=sentence_order_mode,
        )
    grouping_time = time.perf_counter() - grouping_started
    retrieval_query_times, retrieval_query_timing_summary = (
        collect_retrieval_query_timings(results, retrieval_query_timings)
    )
    retrieval_timing = {
        **{
            key: round_seconds(preprocess_timing[key])
            for key in RETRIEVAL_STAGE_TIMING_KEYS
        },
        "question_grouping_time_sec": round_seconds(grouping_time),
    }
    question_count = retrieval_query_timing_summary["count"]
    avg_parallel_question_retrieval_time = (
        sum(retrieval_timing.values()) / question_count if question_count else 0.0
    )

    output = {
        "config": {
            "dataset_path": dataset_path,
            "dataset_name": dataset_adapter.name,
            "cache_root": str(cache_root) if cache_root else None,
            "sentence_records_path": str(sentence_records_path)
            if sentence_records_path
            else None,
            "spacy_model": spacy_model,
            "embedding_model": embedding_model_name,
            "sentence_text_mode": sentence_text_mode,
            "sentence_entity_mode": sentence_entity_mode,
            "deduplicate_synthetic_sentences": deduplicate_synthetic_sentences,
            "sentence_record_count_before_deduplication": (
                sentence_record_count_before_deduplication
            ),
            "deduplicated_sentence_count": deduplicated_sentence_count,
            "embedding_device": embedding_device,
            "prebuild_devices": prebuild_devices,
            "embedding_torch_dtype": embedding_torch_dtype,
            "embedding_local_files_only": embedding_local_files_only,
            "top_n_sentences_per_subquestion": list(top_n_sentences_per_subquestion),
            "dynamic_top_n_sentences_by_placeholder": (
                dynamic_top_n_sentences_by_placeholder
            ),
            "non_retrieval_subquestion_top_n": non_retrieval_subquestion_top_n,
            "question_retrieval_batch_size": question_retrieval_batch_size,
            "question_retrieval_search_device": question_retrieval_search_device,
            "disable_intra_subquestion_merge": disable_intra_subquestion_merge,
            "enable_single_subquestion_intra_merge": (
                enable_single_subquestion_intra_merge
            ),
            "use_entity_merge_budget": use_entity_merge_budget,
            "entity_merge_budget_base": entity_merge_budget_base,
            "entity_merge_budget_min": entity_merge_budget_min,
            "entity_merge_budget_max": entity_merge_budget_max,
            "max_cross_subquestion_merges_per_component": (
                max_cross_subquestion_merges_per_component
            ),
            "compress_large_group_top_n_per_subquestion": (
                compress_large_group_top_n_per_subquestion
            ),
            "compress_large_group_min_titles": compress_large_group_min_titles,
            "compress_large_group_min_sentences": compress_large_group_min_sentences,
            "sentence_order_mode": sentence_order_mode,
            "question_workers": question_workers,
            "top_k_groups": top_k_groups,
            "prioritize_question_entity_groups": prioritize_question_entity_groups,
            "entity_title_closure_max_sentences": (
                entity_title_closure_max_sentences
            ),
            "entity_title_closure_max_promotions": (
                entity_title_closure_max_promotions
            ),
            "entity_title_closure_promotion_target_rank_limit": (
                entity_title_closure_promotion_target_rank_limit
            ),
            "entity_title_closure_source_rank_limit": (
                entity_title_closure_source_rank_limit
            ),
            "entity_title_closure_min_title_words": (
                entity_title_closure_min_title_words
            ),
            "max_previous_components_per_current_sentence": (
                max_previous_components_per_current_sentence
            ),
            "restrict_placeholder_merge_to_dependency_subtree": (
                restrict_placeholder_merge_to_dependency_subtree
            ),
            "advanced_entity_merge": advanced_entity_merge,
            "merge_groups_by_question_entities": merge_groups_by_question_entities,
            "force_entity_expansion": force_entity_expansion,
            "entity_expansion_embedding_model": entity_expansion_embedding_model,
            "entity_expansion_device": entity_expansion_device,
            "entity_expansion_devices": entity_expansion_devices,
            "entity_expansion_torch_dtype": entity_expansion_torch_dtype,
            "entity_expansion_threshold": entity_expansion_threshold,
            "entity_expansion_margin": entity_expansion_margin,
            "entity_expansion_batch_size": entity_expansion_batch_size,
            "entity_expansion_vector_cache_shard_size": (
                entity_expansion_vector_cache_shard_size
            ),
            "question_limit": question_limit,
            "first_subquestion_query_instruction": first_subquestion_query_instruction,
            "followup_subquestion_query_instruction": followup_subquestion_query_instruction,
            "normalize_placeholder_queries_for_embedding": (
                normalize_placeholder_queries_for_embedding
            ),
            "include_supporting_title_diagnostics": (
                include_supporting_title_diagnostics
            ),
            "normalize_spacy_entities": normalize_spacy_entities,
            "use_question_title_alias_grounding": (
                use_question_title_alias_grounding
            ),
            "include_full_title_entity_grounding": (
                include_full_title_entity_grounding
            ),
            "include_title_ner_entity_grounding": (
                include_title_ner_entity_grounding
            ),
            "decomposition_source": decomposition_source,
            "decomposition_llm_model": decomposition_llm_model,
            "decomposition_enable_thinking": decomposition_enable_thinking,
            "decomposition_workers": decomposition_workers,
            "decomposition_retries": decomposition_retries,
            "decomposition_connection_error_cooldown_threshold": (
                decomposition_connection_error_cooldown_threshold
            ),
            "decomposition_connection_error_cooldown_window": (
                decomposition_connection_error_cooldown_window
            ),
            "decomposition_connection_error_cooldown_seconds": (
                decomposition_connection_error_cooldown_seconds
            ),
            "force_decomposition_cache": force_decomposition_cache,
            "no_decomposition_cache": no_decomposition_cache,
        },
        "preprocessing_metadata": preprocessing["metadata"],
        "rewrite_metadata": preprocessing.get("rewrite_metadata", {}),
        "timing": {
            "preprocess_time_sec": round_seconds(
                sum(preprocess_timing[key] for key in PREPROCESS_STAGE_TIMING_KEYS)
            ),
            "preprocess": {
                key: round_seconds(preprocess_timing[key])
                for key in PREPROCESS_STAGE_TIMING_KEYS
            },
            "avg_parallel_question_retrieval_time_sec": round_seconds(
                avg_parallel_question_retrieval_time
            ),
            "retrieval_query_timing_summary": retrieval_query_timing_summary,
            "retrieval_latency_summary": retrieval_query_timing_summary["latency"],
            "retrieval": retrieval_timing,
        },
        "token_usage": {
            "question_decomposition": (
                aggregate_token_usage(decomposition_results)
                if decomposition_results
                else empty_token_usage()
            ),
        },
        "retrieval_query_times": retrieval_query_times,
        "results": results,
    }
    write_json(output_path, output)
    return output


def run_musique_entity_set_retrieval(*args, **kwargs):
    return run_entity_set_retrieval(*args, **kwargs)
