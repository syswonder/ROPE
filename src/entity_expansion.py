"""Context-aware alias linking for ROPE relation interfaces.

Paper correspondence: subsection "Offline Corpus-Side Relation Organization",
paragraph "Aliases as Relation: Context-Aware Alias Linking", Eqs.
`eq:contextual-alias-score` and `eq:alias-augmented-interface`.
"""

import json
import multiprocessing as mp
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from tqdm import tqdm


EXPANDED_ENTITIES_KEY = "expanded_entities"
ENTITY_EXPANSIONS_KEY = "entity_expansions"


def normalize_entity_text(text):
    text = text.strip().lower()
    text = re.sub(r"'s\b|’s\b", "", text)
    text = re.sub(r"\([^)]*\)", " ", text)
    text = re.sub(r"[.\-_/]", " ", text)
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def entity_tokens(text):
    return [token for token in normalize_entity_text(text).split() if token]


def acronym_letter_runs(text):
    normalized = normalize_entity_text(text)
    tokens = normalized.split()
    runs = []
    current = []
    for token in tokens:
        if len(token) == 1 and token.isalpha():
            current.append(token)
        else:
            if len(current) >= 2:
                runs.append(tuple(current))
            current = []
    if len(current) >= 2:
        runs.append(tuple(current))
    return tuple(runs)


def core_tokens(text):
    tokens = entity_tokens(text)
    return [
        token
        for token in tokens
        if len(token) > 1 and token not in {"the", "a", "an", "of", "and"}
    ]


def expanded_core_tokens(text):
    return core_tokens(text)


def entity_match_features(text):
    tokens = entity_tokens(text)
    acronym_runs = acronym_letter_runs(text)
    core = tuple(
        token
        for token in tokens
        if len(token) > 1 and token not in {"the", "a", "an", "of", "and"}
    )
    return {
        "normalized": " ".join(tokens),
        "core_tokens": core,
        "core_token_set": frozenset(core),
        "core_token_count": len(core),
        "acronym_letter_runs": acronym_runs,
    }


def candidate_matches_acronym_runs(mention_features, candidate_features):
    runs = mention_features["acronym_letter_runs"]
    if not runs:
        return True
    candidate_initials = tuple(
        token[0]
        for token in candidate_features["core_tokens"]
        if token
    )
    for run in runs:
        run_length = len(run)
        joined_run = "".join(run)
        if joined_run in candidate_features["core_token_set"]:
            continue
        if not any(
            candidate_initials[start : start + run_length] == run
            for start in range(0, len(candidate_initials) - run_length + 1)
        ):
            return False
    return True


def candidate_overlaps_mention_features(mention_features, candidate_features):
    if (
        not mention_features["core_token_set"]
        or not candidate_features["core_token_set"]
    ):
        return False
    return bool(
        mention_features["core_token_set"] & candidate_features["core_token_set"]
    )


def is_equal_length_name_variant(mention_features, candidate_features):
    mention_core = mention_features["core_tokens"]
    candidate_core = candidate_features["core_tokens"]
    if len(mention_core) < 2 or len(candidate_core) < 2:
        return False
    if len(mention_core) != len(candidate_core):
        return False
    if mention_core[-1] != candidate_core[-1]:
        return False

    mention_first = mention_core[0]
    candidate_first = candidate_core[0]
    return (
        candidate_first.startswith(mention_first)
        and len(candidate_first) > len(mention_first)
    )


def is_more_specific_candidate_features(mention_features, candidate_features):
    if (
        not mention_features["normalized"]
        or mention_features["normalized"] == candidate_features["normalized"]
    ):
        return False
    if not candidate_overlaps_mention_features(mention_features, candidate_features):
        return False
    if not candidate_matches_acronym_runs(mention_features, candidate_features):
        return False
    if candidate_features["core_token_count"] > mention_features["core_token_count"]:
        return True
    if candidate_features["core_token_count"] == mention_features["core_token_count"]:
        return is_equal_length_name_variant(mention_features, candidate_features)
    return False


def candidate_overlaps_mention_core(mention, candidate):
    return candidate_overlaps_mention_features(
        entity_match_features(mention),
        entity_match_features(candidate),
    )


def candidate_contains_mention_core(mention, candidate):
    return candidate_overlaps_mention_core(mention, candidate)


def is_more_specific_candidate(mention, candidate):
    return is_more_specific_candidate_features(
        entity_match_features(mention),
        entity_match_features(candidate),
    )


def unique_in_order(values):
    seen = set()
    result = []
    for value in values:
        if value not in seen:
            seen.add(value)
            result.append(value)
    return result


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def sentence_transformer_kwargs(device=None, torch_dtype=None):
    model_kwargs = {}
    if device:
        model_kwargs["device"] = device
    if torch_dtype:
        import torch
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
        model_kwargs["model_kwargs"] = {dtype_arg_name: dtype}
    return model_kwargs


def build_candidate_entities(sentence_records, passages=None):
    candidates = set()
    for record in sentence_records:
        for entity in record.get("entities", []):
            candidates.add(entity)

    return sorted(candidates)


def build_candidate_features(candidate_names):
    return {
        candidate: entity_match_features(candidate)
        for candidate in candidate_names
    }


def build_candidate_token_index(candidate_features):
    token_index = defaultdict(set)
    for candidate, features in candidate_features.items():
        for token in features["core_token_set"]:
            token_index[token].add(candidate)
    return token_index


def mention_candidate_entities(mention, candidate_token_index, candidate_features):
    """Construct C(m) using core overlap, specificity, and abbreviation rules.

    Paper correspondence: paragraph "Aliases as Relation: Context-Aware Alias
    Linking", candidate-set construction immediately before
    Eq. `eq:contextual-alias-score`.
    """
    mention_features = entity_match_features(mention)
    candidates = set()
    for token in mention_features["core_token_set"]:
        candidates.update(candidate_token_index.get(token, ()))
    return sorted(
        candidate
        for candidate in candidates
        if is_more_specific_candidate_features(
            mention_features,
            candidate_features[candidate],
        )
    )


def mention_context_text(record, mention):
    """Construct x_m from the mention, relation sentence, and passage title.

    Paper correspondence: paragraph "Aliases as Relation: Context-Aware Alias
    Linking", Eq. `eq:contextual-alias-score`.
    """
    title_line = ""
    if record.get("passage_title") and not record.get("title_is_synthetic"):
        title_line = f"\nPassage title: {record.get('passage_title', '')}"
    return (
        "Instruct: represent the entity mention in context for entity linking.\n"
        f"Query: {mention}\n"
        f"Sentence: {record.get('text', '')}"
        f"{title_line}"
    )


def candidate_context_text(candidate, candidate_contexts):
    """Construct x_c from a canonical candidate and up to two contexts.

    Paper correspondence: paragraph "Aliases as Relation: Context-Aware Alias
    Linking", Eq. `eq:contextual-alias-score`.
    """
    contexts = candidate_contexts.get(candidate) or []
    context_text = " ".join(contexts[:2])
    return (
        f"Entity: {candidate}\n"
        f"Context: {context_text}"
    )


def build_candidate_contexts(sentence_records, candidate_names):
    candidate_set = set(candidate_names)
    contexts = defaultdict(list)
    for record in sentence_records:
        record_entities = set(record.get("entities", []))
        for entity in record_entities:
            if entity in candidate_set:
                contexts[entity].append(record.get("text", ""))
    return contexts


def vector_shard_path(cache_dir, vector_cache_prefix, shard_index):
    return cache_dir / f"{vector_cache_prefix}_shard_{shard_index:06d}.npy"


def encode_vector_shard(
    model,
    shard_texts,
    batch_size,
    desc=None,
    position=1,
):
    shard_batches = []
    total_batches = (len(shard_texts) + batch_size - 1) // batch_size
    batch_iterator = tqdm(
        range(0, len(shard_texts), batch_size),
        total=total_batches,
        desc=desc,
        leave=False,
        position=position,
    )
    for batch_start in batch_iterator:
        batch = shard_texts[batch_start : batch_start + batch_size]
        batch_vectors = model.encode(
            batch,
            normalize_embeddings=True,
            batch_size=batch_size,
            show_progress_bar=False,
        )
        shard_batches.append(np.asarray(batch_vectors))
    return np.vstack(shard_batches)


def _encode_shards_worker(
    worker_rank,
    device,
    embedding_model_name,
    torch_dtype,
    texts,
    batch_size,
    desc,
    vector_cache_dir,
    vector_cache_prefix,
    shard_size,
    shard_queue,
    missing_shard_count,
):
    from sentence_transformers import SentenceTransformer

    cache_dir = Path(vector_cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    model = SentenceTransformer(
        embedding_model_name,
        **sentence_transformer_kwargs(device=device, torch_dtype=torch_dtype),
    )
    total_shards = (len(texts) + shard_size - 1) // shard_size
    progress = tqdm(
        total=missing_shard_count,
        desc=f"{desc} {device} shards",
        position=worker_rank * 2,
    )
    while True:
        shard_index = shard_queue.get()
        if shard_index is None:
            break
        shard_path = vector_shard_path(cache_dir, vector_cache_prefix, shard_index)
        if not shard_path.exists():
            start = shard_index * shard_size
            shard_texts = texts[start : start + shard_size]
            shard_vectors = encode_vector_shard(
                model,
                shard_texts,
                batch_size,
                desc=f"{desc} {device} shard {shard_index + 1}/{total_shards} batches",
                position=worker_rank * 2 + 1,
            )
            np.save(shard_path, shard_vectors)
        progress.update(1)
    progress.close()


def _load_vector_shards(text_count, shard_size, cache_dir, vector_cache_prefix):
    vectors = []
    total_shards = (text_count + shard_size - 1) // shard_size
    for shard_index in range(total_shards):
        shard_path = vector_shard_path(cache_dir, vector_cache_prefix, shard_index)
        if not shard_path.exists():
            raise FileNotFoundError(f"Missing vector shard: {shard_path}")
        vectors.append(np.load(shard_path))
    return np.vstack(vectors) if vectors else np.empty((0, 0))


def _encode_normalized_multi_device(
    embedding_model_name,
    texts,
    batch_size,
    devices,
    torch_dtype=None,
    desc=None,
    vector_cache_dir=None,
    vector_cache_prefix=None,
    vector_cache_shard_size=4096,
):
    texts = list(texts)
    if not texts:
        return np.empty((0, 0))
    if not vector_cache_dir or not vector_cache_prefix:
        raise ValueError("Multi-device encoding requires vector_cache_dir and prefix.")

    cache_dir = Path(vector_cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    shard_size = max(int(vector_cache_shard_size or batch_size), batch_size)
    total_shards = (len(texts) + shard_size - 1) // shard_size
    missing_shards = [
        shard_index
        for shard_index in range(total_shards)
        if not vector_shard_path(cache_dir, vector_cache_prefix, shard_index).exists()
    ]
    if not missing_shards:
        return _load_vector_shards(len(texts), shard_size, cache_dir, vector_cache_prefix)

    ctx = mp.get_context("spawn")
    shard_queue = ctx.Queue()
    for shard_index in missing_shards:
        shard_queue.put(shard_index)
    for _device in devices:
        shard_queue.put(None)

    processes = []
    for worker_rank, device in enumerate(devices):
        process = ctx.Process(
            target=_encode_shards_worker,
            args=(
                worker_rank,
                device,
                embedding_model_name,
                torch_dtype,
                texts,
                batch_size,
                desc,
                str(cache_dir),
                vector_cache_prefix,
                shard_size,
                shard_queue,
                len(missing_shards),
            ),
        )
        process.start()
        processes.append(process)

    failed = []
    for process in processes:
        process.join()
        if process.exitcode:
            failed.append(process.exitcode)
    if failed:
        raise RuntimeError(f"Vector encoding worker failed with exit codes: {failed}")
    return _load_vector_shards(len(texts), shard_size, cache_dir, vector_cache_prefix)


def _encode_normalized(
    model,
    texts,
    batch_size,
    desc=None,
    vector_cache_dir=None,
    vector_cache_prefix=None,
    vector_cache_shard_size=4096,
):
    texts = list(texts)
    if not texts:
        return np.empty((0, 0))

    vectors = []
    shard_size = max(int(vector_cache_shard_size or batch_size), batch_size)
    total_shards = (len(texts) + shard_size - 1) // shard_size
    cache_dir = Path(vector_cache_dir) if vector_cache_dir else None
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
    shard_iterator = tqdm(
        range(0, len(texts), shard_size),
        total=total_shards,
        desc=f"{desc} shards" if desc else None,
        position=0,
    )
    for shard_index, start in enumerate(shard_iterator):
        shard_texts = texts[start : start + shard_size]
        shard_path = (
            cache_dir / f"{vector_cache_prefix}_shard_{shard_index:06d}.npy"
            if cache_dir is not None and vector_cache_prefix
            else None
        )
        if shard_path is not None and shard_path.exists():
            shard_vectors = np.load(shard_path)
        else:
            shard_vectors = encode_vector_shard(
                model,
                shard_texts,
                batch_size,
                desc=f"{desc} shard {shard_index + 1}/{total_shards} batches"
                if desc
                else None,
                position=1,
            )
            if shard_path is not None:
                np.save(shard_path, shard_vectors)
        vectors.append(shard_vectors)
    return np.vstack(vectors)


def expand_sentence_entities_with_contextual_embeddings(
    sentence_records,
    passages=None,
    embedding_model_name="Qwen/Qwen3-Embedding-0.6B",
    device=None,
    devices=None,
    torch_dtype=None,
    threshold=0.70,
    margin=0.02,
    batch_size=32,
    progress_callback=None,
    vector_cache_dir=None,
    vector_cache_shard_size=4096,
):
    from sentence_transformers import SentenceTransformer

    if devices and len(devices) > 1:
        model = None
    else:
        model = SentenceTransformer(
            embedding_model_name,
            **sentence_transformer_kwargs(device=device, torch_dtype=torch_dtype),
        )
    return expand_sentence_entities_with_model(
        sentence_records=sentence_records,
        model=model,
        passages=passages,
        embedding_model_name=embedding_model_name,
        devices=devices,
        torch_dtype=torch_dtype,
        threshold=threshold,
        margin=margin,
        batch_size=batch_size,
        progress_callback=progress_callback,
        vector_cache_dir=vector_cache_dir,
        vector_cache_shard_size=vector_cache_shard_size,
    )


def expand_sentence_entities_with_model(
    sentence_records,
    model,
    passages=None,
    embedding_model_name=None,
    devices=None,
    torch_dtype=None,
    threshold=0.70,
    margin=0.02,
    batch_size=32,
    progress_callback=None,
    vector_cache_dir=None,
    vector_cache_shard_size=4096,
):
    """Link contextual mentions to canonical identities and augment interfaces.

    The function builds C(m), encodes normalized x_m/x_c representations,
    computes their dot products, applies score threshold tau and margin Delta,
    then stores accepted identities in each sentence interface.

    Paper correspondence: paragraph "Aliases as Relation: Context-Aware Alias
    Linking", Eqs. `eq:contextual-alias-score` and
    `eq:alias-augmented-interface`.
    """
    vector_cache_path = Path(vector_cache_dir) if vector_cache_dir else None
    use_multi_device = bool(devices and len(devices) > 1)
    if use_multi_device and not embedding_model_name:
        raise ValueError("Multi-device expansion requires embedding_model_name.")
    candidate_names = build_candidate_entities(sentence_records, passages)
    candidate_features = build_candidate_features(candidate_names)
    candidate_token_index = build_candidate_token_index(candidate_features)
    candidate_contexts = build_candidate_contexts(sentence_records, candidate_names)
    if vector_cache_path is not None:
        write_json(
            vector_cache_path / "candidate_names.json",
            {
                "vector_prefix": "candidate",
                "vector_cache_shard_size": max(
                    int(vector_cache_shard_size or batch_size),
                    batch_size,
                ),
                "candidate_names": candidate_names,
            },
        )

    candidate_texts = {}
    for candidate in candidate_names:
        candidate_texts[candidate] = candidate_context_text(candidate, candidate_contexts)

    if candidate_names:
        candidate_inputs = [candidate_texts[candidate] for candidate in candidate_names]
        if use_multi_device:
            candidate_vectors = _encode_normalized_multi_device(
                embedding_model_name,
                candidate_inputs,
                batch_size,
                devices=devices,
                torch_dtype=torch_dtype,
                desc="candidate encoding",
                vector_cache_dir=vector_cache_dir,
                vector_cache_prefix="candidate",
                vector_cache_shard_size=vector_cache_shard_size,
            )
        else:
            candidate_vectors = _encode_normalized(
                model,
                candidate_inputs,
                batch_size,
                desc="candidate encoding",
                vector_cache_dir=vector_cache_dir,
                vector_cache_prefix="candidate",
                vector_cache_shard_size=vector_cache_shard_size,
            )
        candidate_vector_by_name = {
            candidate: candidate_vectors[idx]
            for idx, candidate in enumerate(candidate_names)
        }
    else:
        candidate_vector_by_name = {}

    mention_jobs = []
    for record_index, record in enumerate(
        tqdm(sentence_records, desc="mention job building")
    ):
        for entity_index, mention in enumerate(record.get("entities", [])):
            candidates = mention_candidate_entities(
                mention,
                candidate_token_index,
                candidate_features,
            )
            if candidates:
                mention_jobs.append((record_index, entity_index, mention, candidates))

    if vector_cache_path is not None:
        shard_size = max(int(vector_cache_shard_size or batch_size), batch_size)
        write_jsonl(
            vector_cache_path / "mention_jobs.jsonl",
            (
                {
                    "job_index": job_index,
                    "sentence_id": sentence_records[record_index]["sentence_id"],
                    "record_index": record_index,
                    "entity_index": entity_index,
                    "mention": mention,
                    "candidate_count": len(candidates),
                    "candidates": candidates,
                    "vector_prefix": "mention",
                    "vector_shard": f"mention_shard_{job_index // shard_size:06d}.npy",
                    "vector_row": job_index % shard_size,
                }
                for job_index, (record_index, entity_index, mention, candidates)
                in enumerate(mention_jobs)
            ),
        )

    mention_texts = [
        mention_context_text(sentence_records[record_index], mention)
        for record_index, _entity_index, mention, _ in mention_jobs
    ]
    if mention_texts and use_multi_device:
        mention_vectors = _encode_normalized_multi_device(
            embedding_model_name,
            mention_texts,
            batch_size,
            devices=devices,
            torch_dtype=torch_dtype,
            desc="mention encoding",
            vector_cache_dir=vector_cache_dir,
            vector_cache_prefix="mention",
            vector_cache_shard_size=vector_cache_shard_size,
        )
    elif mention_texts:
        mention_vectors = _encode_normalized(
            model,
            mention_texts,
            batch_size,
            desc="mention encoding",
            vector_cache_dir=vector_cache_dir,
            vector_cache_prefix="mention",
            vector_cache_shard_size=vector_cache_shard_size,
        )
    else:
        mention_vectors = np.empty((0, 0))

    # Paper Eq. `eq:contextual-alias-score`: normalized vectors make this dot
    # product the contextual similarity s(m,c), and argmax selects c*(m).
    expansions_by_record = defaultdict(list)
    for job_index, (record_index, _entity_index, mention, candidates) in enumerate(
        mention_jobs
    ):
        mention_vector = mention_vectors[job_index]
        scored = []
        for candidate in candidates:
            candidate_vector = candidate_vector_by_name.get(candidate)
            if candidate_vector is None:
                continue
            scored.append((candidate, float(candidate_vector @ mention_vector)))
        if not scored:
            continue
        scored.sort(key=lambda item: item[1], reverse=True)
        best_candidate, best_score = scored[0]
        second_score = scored[1][1] if len(scored) > 1 else -1.0
        # Paper Eq. `eq:alias-augmented-interface`: accept only if
        # s(m,c*) >= tau and s(m,c*) - rho(m) >= Delta.
        if best_score < threshold or best_score - second_score < margin:
            continue
        expansions_by_record[record_index].append(
            {
                "mention": mention,
                "expanded": best_candidate,
                "score": best_score,
                "runner_up_score": second_score if second_score >= 0 else None,
                "method": "contextual_embedding_core_token_overlap",
            }
        )

    # Paper Eq. `eq:alias-augmented-interface`: union accepted canonical
    # identities with the existing sentence interface and remove duplicates.
    for record_index, record in enumerate(sentence_records):
        expansions = expansions_by_record.get(record_index, [])
        expanded_entities = list(record.get("entities", []))
        for expansion in expansions:
            expanded_entities.append(expansion["expanded"])
        record[EXPANDED_ENTITIES_KEY] = unique_in_order(expanded_entities)
        record[ENTITY_EXPANSIONS_KEY] = expansions
        if progress_callback is not None:
            progress_callback(record_index, record)

    return sentence_records
