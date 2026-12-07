"""One-shot extraction of ROPE atomic relation queries and dependencies.

Paper correspondence: subsection "Question-Side Relation Organization",
paragraph "Relations at Once: One-Shot Relation-Chain Decomposition",
Eq. `eq:one-shot-relation-decomposition`.
"""

import argparse
import hashlib
import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from src.llm_retry import RetryCooldown, log_retry, run_with_retries
from src.passage_rewriter import (
    DEFAULT_REWRITE_LLM_MODEL,
    OpenAIChatLLM,
    append_jsonl,
    strip_think_blocks,
    write_json,
)
from src.run_metrics import (
    infer_with_token_usage,
    normalize_token_usage,
    unavailable_token_usage,
)


DEFAULT_DECOMPOSITION_MODEL = DEFAULT_REWRITE_LLM_MODEL
PROMPT_VERSION = "retrieval_atomic_v2"


# The prompt requests all q_k, Dep(k) (encoded by #i references), and y_k
# (`retrieval_required`) in one call. Paper: paragraph "Relations at Once:
# One-Shot Relation-Chain Decomposition", Eq.
# `eq:one-shot-relation-decomposition`.
SYSTEM_PROMPT = (
    "You are a deterministic question decomposition engine. "
    "You only output JSON. You do not answer questions. You do not explain."
)


PROMPT_TEMPLATE = """You are decomposing a complex question into a MuSiQue-style dependency chain of retrieval-friendly atomic questions.

Produce the smallest retrieval-friendly sequence of subquestions such that:
- each subquestion asks for one direct relation or one direct attribute of one known subject;
- a subquestion is not atomic if answering it requires first discovering another unknown entity;
- do not combine relation chains such as "attribute of the relation of X";
- if a question asks for an attribute of an intermediate entity, first retrieve the intermediate entity, then retrieve its attribute;
- each subquestion can be answered from evidence independently, except for explicit # references;
- every # reference points to a value obtained by an earlier subquestion;
- when #k already denotes an entity, ask "#k >> attribute"; do not ask for the same relation of #k again;
- for comparison questions, build the same retrieval chain for each candidate, retrieve comparable attributes separately, then compare those attributes in the final subquestion;
- preserve the original compared property exactly, such as date of birth, date of death, nationality, country, release date, or place of birth;
- the answer to the final subquestion is exactly the answer to the original question;
- no subquestion is redundant with another subquestion;
- no subquestion asks again for a value that a previous subquestion already returns;
- no subquestion combines two unknown intermediate values;
- if a subquestion needs an unknown value, that value is first obtained by an earlier subquestion.

For each subquestion, also label whether it needs new corpus evidence:
- use "type": "retrieve" and "retrieval_required": true when the subquestion asks
  for a new fact, relation, event, date, count, place, or entity from evidence;
- use "type": "aggregate" and "retrieval_required": false only when the
  subquestion merely combines, compares, checks equality, selects, ranks, or
  computes from values that were already explicitly retrieved by earlier
  subquestions;
- if a comparison introduces a property that was not explicitly retrieved
  earlier for every candidate, mark it as retrieval_required true. For example,
  if earlier subquestions identify two universities and the current subquestion
  asks which has more national championships, it still needs retrieval unless
  championship counts were already retrieved earlier.

Use #1, #2, ... to refer to previous answers.
Do not answer the subquestions.
Do not use external knowledge.
Preserve named entities and relation wording from the original question when possible.
Prefer explicit attributes such as date of birth, place of birth, date of death, place of death, nationality, country, director, composer, performer, spouse, father, mother, child, and educated at.
Avoid vague attributes such as born, age, lifespan, study location, or work at unless the original question is equally vague.
Output only valid JSON.

Before outputting, silently check:
1. Does each subquestion ask for exactly one direct relation or direct attribute?
2. Can each # reference be resolved from an earlier subquestion?
3. Is any subquestion redundant?
4. Does the final subquestion directly answer the original question?
5. Are there hidden unknowns inside any subquestion that should be decomposed first?
6. Does any subquestion hide a chain like "attribute of relation of entity"? If yes, split it.
7. In comparison questions, are all candidates decomposed with parallel relation chains?

Output format:
{
  "question_decomposition": [
    {
      "id": 1,
      "question": "...",
      "type": "retrieve",
      "retrieval_required": true
    }
  ]
}

Examples:

Question:
Who is the spouse of the producer of Dolores Claiborne?

Output:
{
  "question_decomposition": [
    {
      "id": 1,
      "question": "Dolores Claiborne >> producer",
      "type": "retrieve",
      "retrieval_required": true
    },
    {
      "id": 2,
      "question": "#1 >> spouse",
      "type": "retrieve",
      "retrieval_required": true
    }
  ]
}

Question:
Which item has the relation-holder with the earlier date, A or B?

Output:
{
  "question_decomposition": [
    {
      "id": 1,
      "question": "A >> relation-holder",
      "type": "retrieve",
      "retrieval_required": true
    },
    {
      "id": 2,
      "question": "B >> relation-holder",
      "type": "retrieve",
      "retrieval_required": true
    },
    {
      "id": 3,
      "question": "#1 >> date",
      "type": "retrieve",
      "retrieval_required": true
    },
    {
      "id": 4,
      "question": "#2 >> date",
      "type": "retrieve",
      "retrieval_required": true
    },
    {
      "id": 5,
      "question": "Which item has the earlier date, A or B, based on #3 and #4?",
      "type": "aggregate",
      "retrieval_required": false
    }
  ]
}

Question:
What month did the Tripartite discussions begin between Britain, France, and the country where, despite being headquartered in the nation called the nobilities commonwealth, the top-ranking Warsaw Pact operatives originated?

Output:
{
  "question_decomposition": [
    {
      "id": 1,
      "question": "What was the nobilities commonwealth?",
      "type": "retrieve",
      "retrieval_required": true
    },
    {
      "id": 2,
      "question": "Despite being headquartered in #1, the top-ranking operatives of the Warsaw Pact were from which country?",
      "type": "retrieve",
      "retrieval_required": true
    },
    {
      "id": 3,
      "question": "What month did the Tripartite discussions begin between Britain, #2 and France?",
      "type": "retrieve",
      "retrieval_required": true
    }
  ]
}

Now decompose this question.

Question:
__QUESTION__
"""


JSON_OBJECT_RE = re.compile(r"\{.*\}", re.DOTALL)
DECOMPOSITION_TYPE_RETRIEVE = "retrieve"
DECOMPOSITION_TYPE_AGGREGATE = "aggregate"
DECOMPOSITION_TYPES = {
    DECOMPOSITION_TYPE_RETRIEVE,
    DECOMPOSITION_TYPE_AGGREGATE,
}


def build_decomposition_messages(question):
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": PROMPT_TEMPLATE.replace("__QUESTION__", question)},
    ]


def prompt_fingerprint():
    digest = hashlib.sha256()
    digest.update(SYSTEM_PROMPT.encode("utf-8"))
    digest.update(b"\0")
    digest.update(PROMPT_TEMPLATE.encode("utf-8"))
    return digest.hexdigest()


def model_cache_key(model):
    return model.replace("/", "_").replace(":", "_")


def question_hash(question):
    return hashlib.sha256(question.encode("utf-8")).hexdigest()


def decomposition_cache_paths(dataset_name, model, cache_dir="cache"):
    prompt_hash = prompt_fingerprint()[:12]
    root = (
        Path(cache_dir)
        / dataset_name
        / "question_decompositions"
        / f"llm_{model_cache_key(model)}_{PROMPT_VERSION}_{prompt_hash}"
    )
    return {
        "root": root,
        "metadata": root / "metadata.json",
        "progress": root / "progress.jsonl",
    }


def cache_metadata(dataset_name, model, enable_thinking):
    return {
        "dataset_name": dataset_name,
        "model": model,
        "enable_thinking": enable_thinking,
        "prompt_version": PROMPT_VERSION,
        "prompt_fingerprint": prompt_fingerprint(),
    }


def reset_decomposition_cache(paths):
    for key in ("metadata", "progress"):
        try:
            paths[key].unlink()
        except FileNotFoundError:
            pass


def read_json(path):
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def initialize_decomposition_cache(paths, metadata, force=False):
    if force:
        reset_decomposition_cache(paths)
    if paths["metadata"].exists():
        cached_metadata = read_json(paths["metadata"])
        if cached_metadata != metadata:
            reset_decomposition_cache(paths)
    if not paths["metadata"].exists():
        write_json(paths["metadata"], metadata)


def load_decomposition_progress(paths):
    completed = {}
    if not paths["progress"].exists():
        return completed
    with paths["progress"].open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            q_hash = record.get("question_hash")
            if q_hash:
                completed[q_hash] = record
    return completed


def extract_json_object(text):
    text = strip_think_blocks(text or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = JSON_OBJECT_RE.search(text)
        if not match:
            raise
        return json.loads(match.group(0))


def normalize_decomposition(parsed):
    """Validate and normalize the returned tuples (q_k, Dep(k), y_k).

    Placeholder references inside q_k encode Dep(k); `retrieval_required`
    encodes y_k and is forced true unless the item is explicitly aggregate.

    Paper correspondence: paragraph "Relations at Once: One-Shot
    Relation-Chain Decomposition", Eq. `eq:one-shot-relation-decomposition`.
    """
    items = parsed.get("question_decomposition")
    if items is None:
        items = parsed.get("subquestions")
    if not isinstance(items, list):
        raise ValueError("LLM output must contain a question_decomposition list")

    normalized = []
    for index, item in enumerate(items, start=1):
        if isinstance(item, str):
            question = item
            item_id = index
        elif isinstance(item, dict):
            question = item.get("question")
            item_id = item.get("id", index)
        else:
            raise ValueError(f"Invalid decomposition item at index {index}: {item!r}")
        if not isinstance(question, str) or not question.strip():
            raise ValueError(f"Missing subquestion text at index {index}")
        decomposition_type = normalize_decomposition_type(item)
        retrieval_required = normalize_retrieval_required(item, decomposition_type)
        normalized_item = {
            "id": item_id,
            "question": question.strip(),
            "retrieval_required": retrieval_required,
        }
        if decomposition_type is not None:
            normalized_item["type"] = decomposition_type
        normalized.append(normalized_item)
    if not normalized:
        raise ValueError("LLM returned an empty decomposition")
    return normalized


def normalize_decomposition_type(item):
    if not isinstance(item, dict):
        return None
    value = item.get("type")
    if not isinstance(value, str):
        return None
    value = value.strip().lower()
    if value not in DECOMPOSITION_TYPES:
        return None
    return value


def normalize_retrieval_required(item, decomposition_type):
    if not isinstance(item, dict):
        return True
    value = item.get("retrieval_required")
    if not isinstance(value, bool):
        return True
    if value is False and decomposition_type != DECOMPOSITION_TYPE_AGGREGATE:
        return True
    return value


def decompose_question(question, llm):
    """Obtain the complete relation chain Q(q) with one LLM inference call.

    Paper correspondence: paragraph "Relations at Once: One-Shot
    Relation-Chain Decomposition", Eq. `eq:one-shot-relation-decomposition`.
    """
    raw_output, token_usage = infer_with_token_usage(
        llm, build_decomposition_messages(question)
    )
    parsed = extract_json_object(raw_output)
    return {
        "question": question,
        "question_decomposition": normalize_decomposition(parsed),
        "raw_response": raw_output,
        "llm_token_usage": token_usage,
    }


def decompose_question_with_retries(
    question,
    llm,
    retries=2,
    retry_sleep=1.0,
    retry_sleep_max=30.0,
    cooldown=None,
):
    return run_with_retries(
        lambda: decompose_question(question, llm),
        retries=retries,
        retry_sleep=retry_sleep,
        retry_sleep_max=retry_sleep_max,
        label="LLM decomposition",
        cooldown=cooldown,
    )


def progress_iter(iterable, **kwargs):
    try:
        from tqdm.auto import tqdm
    except ImportError:
        return iterable
    return tqdm(iterable, **kwargs)


def format_cached_result(item, record, save_raw_response=False, cache_hit=False):
    token_usage = record.get("llm_token_usage")
    if token_usage is None:
        token_usage = unavailable_token_usage(cache_hit=cache_hit)
    else:
        token_usage = normalize_token_usage(
            token_usage,
            cache_hit=cache_hit,
            logical_request=True,
        )
    result = {
        "sample_index": item["sample_index"],
        "id": item["id"],
        "question": item["question"],
        "question_decomposition": record["question_decomposition"],
        "llm_token_usage": token_usage,
    }
    if save_raw_response and record.get("raw_response") is not None:
        result["raw_response"] = record["raw_response"]
    return result


def make_cache_record(item, result, model, enable_thinking):
    return {
        "sample_index": item["sample_index"],
        "id": item["id"],
        "question": item["question"],
        "question_hash": question_hash(item["question"]),
        "model": model,
        "enable_thinking": enable_thinking,
        "question_decomposition": result["question_decomposition"],
        "raw_response": result.get("raw_response"),
        "llm_token_usage": result.get("llm_token_usage"),
    }


_thread_local = threading.local()


def get_thread_decomposition_llm(model, enable_thinking=False):
    cache_key = (model, enable_thinking)
    llm_cache = getattr(_thread_local, "decomposition_llm_cache", None)
    if llm_cache is None:
        llm_cache = {}
        _thread_local.decomposition_llm_cache = llm_cache
    if cache_key not in llm_cache:
        llm_cache[cache_key] = OpenAIChatLLM(
            model,
            enable_thinking=enable_thinking,
        )
    return llm_cache[cache_key]


def decompose_item_with_thread_client(
    item,
    model,
    enable_thinking,
    retries,
    save_raw_response,
    cooldown,
):
    decomposition_started = time.perf_counter()
    llm = get_thread_decomposition_llm(
        model,
        enable_thinking=enable_thinking,
    )
    result = decompose_question_with_retries(
        item["question"],
        llm,
        retries=retries,
        cooldown=cooldown,
    )
    if not save_raw_response:
        result.pop("raw_response", None)
    return {
        "sample_index": item["sample_index"],
        "id": item["id"],
        "_decomposition_time_sec": time.perf_counter() - decomposition_started,
        **result,
    }


def _decomposition_retry_sleep_seconds(retry_round):
    return min(30.0, 1.0 * (2 ** max(retry_round - 1, 0)))


def decompose_items(
    items,
    model,
    enable_thinking=False,
    retries=2,
    workers=1,
    save_raw_response=False,
    dataset_name="musique",
    cache_dir="cache",
    use_cache=True,
    force=False,
    connection_error_cooldown_threshold=0,
    connection_error_cooldown_window=60.0,
    connection_error_cooldown_seconds=60.0,
):
    if workers < 1:
        raise ValueError("workers must be >= 1")

    paths = decomposition_cache_paths(dataset_name, model, cache_dir)
    completed = {}
    if use_cache:
        metadata = cache_metadata(dataset_name, model, enable_thinking)
        initialize_decomposition_cache(paths, metadata, force=force)
        completed = load_decomposition_progress(paths)

    results = [None] * len(items)
    missing = []
    for index, item in enumerate(items):
        cached_lookup_started = time.perf_counter()
        q_hash = question_hash(item["question"])
        record = completed.get(q_hash)
        if record is not None:
            results[index] = format_cached_result(
                item,
                record,
                save_raw_response=save_raw_response,
                cache_hit=True,
            )
            results[index]["_decomposition_time_sec"] = (
                time.perf_counter() - cached_lookup_started
            )
        else:
            missing.append((index, item))

    if use_cache and not missing:
        for _ in progress_iter([], desc="LLM decomposition (cached)", unit="q"):
            pass
        return results

    cooldown = RetryCooldown(
        threshold=connection_error_cooldown_threshold,
        window_seconds=connection_error_cooldown_window,
        cooldown_seconds=connection_error_cooldown_seconds,
    )

    def store_success(index, result):
        item = items[index]
        record = make_cache_record(item, result, model, enable_thinking)
        if use_cache:
            append_jsonl(paths["progress"], record)
        results[index] = format_cached_result(
            item,
            record,
            save_raw_response=save_raw_response,
            cache_hit=False,
        )
        results[index]["_decomposition_time_sec"] = float(
            result.get("_decomposition_time_sec", 0.0) or 0.0
        )

    pending = [index for index, _item in missing]
    max_rounds = max(retries, 0) + 1
    worker_count = max(workers, 1)
    last_errors = {}

    for round_id in range(1, max_rounds + 1):
        if not pending:
            break
        if round_id > 1:
            log_retry(
                f"LLM decomposition retry round {round_id - 1}/{max_rounds - 1}: "
                f"pending={len(pending)}"
            )

        next_pending = []
        description = (
            "LLM decomposition"
            if round_id == 1
            else f"LLM decomposition retry round {round_id - 1}"
        )
        if worker_count <= 1:
            for index in progress_iter(
                pending,
                total=len(pending),
                desc=description,
                unit="q",
            ):
                try:
                    result = decompose_item_with_thread_client(
                        items[index],
                        model,
                        enable_thinking,
                        0,
                        True,
                        cooldown,
                    )
                    store_success(index, result)
                    last_errors.pop(index, None)
                except Exception as exc:  # noqa: BLE001
                    cooldown.record_error(exc, label="LLM decomposition")
                    last_errors[index] = exc
                    next_pending.append(index)
        else:
            with ThreadPoolExecutor(max_workers=worker_count) as executor:
                future_to_index = {
                    executor.submit(
                        decompose_item_with_thread_client,
                        items[index],
                        model,
                        enable_thinking,
                        0,
                        True,
                        cooldown,
                    ): index
                    for index in pending
                }
                completed = progress_iter(
                    as_completed(future_to_index),
                    total=len(future_to_index),
                    desc=description,
                    unit="q",
                )
                for future in completed:
                    index = future_to_index[future]
                    try:
                        store_success(index, future.result())
                        last_errors.pop(index, None)
                    except Exception as exc:  # noqa: BLE001
                        cooldown.record_error(exc, label="LLM decomposition")
                        last_errors[index] = exc
                        next_pending.append(index)

        pending = next_pending
        if pending and round_id < max_rounds:
            sleep_seconds = _decomposition_retry_sleep_seconds(round_id)
            log_retry(
                f"LLM decomposition round {round_id}/{max_rounds} finished with "
                f"{len(pending)} failures; sleeping {sleep_seconds:.1f}s before retry"
            )
            if sleep_seconds > 0:
                time.sleep(sleep_seconds)

    if pending:
        samples = []
        for index in pending[:5]:
            exc = last_errors.get(index)
            samples.append(
                f"index={index}, id={items[index].get('id')}, "
                f"error={type(exc).__name__ if exc else 'unknown'}: {exc}"
            )
        raise RuntimeError(
            f"LLM decomposition failed for {len(pending)} questions after "
            f"{max_rounds} rounds. Examples: " + " | ".join(samples)
        )
    return results


class LLMDecompositionProvider:
    """Provider compatible with entity_set_retrieval subquestion input."""

    def __init__(self, llm, retries=2):
        self.llm = llm
        self.retries = retries

    def get_subquestions(self, sample):
        result = decompose_question_with_retries(
            sample["question"],
            self.llm,
            retries=self.retries,
        )
        subquestions = []
        for sub_idx, item in enumerate(result["question_decomposition"]):
            subquestions.append(
                {
                    "subquestion_index": sub_idx,
                    "id": item.get("id"),
                    "question": item["question"],
                    "type": item.get("type"),
                    "retrieval_required": item.get("retrieval_required", True),
                    "answer": None,
                    "paragraph_support_idx": None,
                    "supporting_title": None,
                }
            )
        return subquestions


class CachedLLMDecompositionProvider:
    """Provider backed by precomputed LLM decomposition results."""

    def __init__(self, decomposition_by_question_hash):
        self.decomposition_by_question_hash = decomposition_by_question_hash

    @classmethod
    def from_results(cls, results):
        mapping = {}
        for result in results:
            mapping[question_hash(result["question"])] = result["question_decomposition"]
        return cls(mapping)

    def get_subquestions(self, sample):
        q_hash = question_hash(sample["question"])
        decomposition = self.decomposition_by_question_hash.get(q_hash)
        if decomposition is None:
            raise KeyError(f"No cached LLM decomposition for question: {sample['question']}")
        subquestions = []
        for sub_idx, item in enumerate(decomposition):
            subquestions.append(
                {
                    "subquestion_index": sub_idx,
                    "id": item.get("id"),
                    "question": item["question"],
                    "type": item.get("type"),
                    "retrieval_required": item.get("retrieval_required", True),
                    "answer": None,
                    "paragraph_support_idx": None,
                    "supporting_title": None,
                }
            )
        return subquestions


def load_question_items(dataset_path, question=None, sample_index=None, limit=5):
    if question:
        return [{"sample_index": None, "id": None, "question": question}]

    with Path(dataset_path).open("r", encoding="utf-8") as f:
        samples = json.load(f)

    if sample_index is not None:
        sample = samples[sample_index]
        return [
            {
                "sample_index": sample_index,
                "id": sample.get("id", sample.get("_id")),
                "question": sample["question"],
            }
        ]

    return [
        {
            "sample_index": sample_index,
            "id": sample.get("id", sample.get("_id")),
            "question": sample["question"],
        }
        for sample_index, sample in enumerate(samples[:limit])
    ]


def main():
    parser = argparse.ArgumentParser(
        description="Generate MuSiQue-style question decompositions with an LLM."
    )
    parser.add_argument("question", nargs="?", help="Question text to decompose.")
    parser.add_argument("--dataset_path", default="dataset/musique.json")
    parser.add_argument("--dataset_name", default="musique")
    parser.add_argument("--cache_dir", default="cache")
    parser.add_argument("--sample_index", type=int)
    parser.add_argument("--limit", type=int, default=5)
    parser.add_argument("--output_path")
    parser.add_argument("--model", default=DEFAULT_DECOMPOSITION_MODEL)
    parser.add_argument(
        "--enable_thinking",
        action="store_true",
        help=(
            "Send Qwen-style enable_thinking=true. By default, the request sends "
            "enable_thinking=false and strips <think> blocks."
        ),
    )
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument(
        "--connection_error_cooldown_threshold",
        type=int,
        default=0,
        help=(
            "Pause all decomposition workers after this many APIConnectionError "
            "failures within the cooldown window. 0 disables global cooldown."
        ),
    )
    parser.add_argument(
        "--connection_error_cooldown_window",
        type=float,
        default=60.0,
        help="Seconds used to count APIConnectionError failures for cooldown.",
    )
    parser.add_argument(
        "--connection_error_cooldown_seconds",
        type=float,
        default=60.0,
        help="Seconds to pause all decomposition workers after cooldown triggers.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Parallel LLM request workers for dataset/batch decomposition.",
    )
    parser.add_argument(
        "--save_raw_response",
        action="store_true",
        help="Keep raw LLM text in the output JSON.",
    )
    parser.add_argument(
        "--no_decomposition_cache",
        action="store_true",
        help="Disable LLM decomposition cache reads and writes.",
    )
    parser.add_argument(
        "--force_decomposition_cache",
        action="store_true",
        help="Clear and rebuild the LLM decomposition cache for this model/prompt.",
    )
    args = parser.parse_args()

    items = load_question_items(
        args.dataset_path,
        question=args.question,
        sample_index=args.sample_index,
        limit=args.limit,
    )

    results = decompose_items(
        items,
        model=args.model,
        enable_thinking=args.enable_thinking,
        retries=args.retries,
        workers=args.workers,
        save_raw_response=args.save_raw_response,
        dataset_name=args.dataset_name,
        cache_dir=args.cache_dir,
        use_cache=not args.no_decomposition_cache,
        force=args.force_decomposition_cache,
        connection_error_cooldown_threshold=(
            args.connection_error_cooldown_threshold
        ),
        connection_error_cooldown_window=args.connection_error_cooldown_window,
        connection_error_cooldown_seconds=args.connection_error_cooldown_seconds,
    )

    for result in results:
        if not args.output_path:
            print(json.dumps(result, ensure_ascii=False, indent=2))

    if args.output_path:
        write_json(args.output_path, results)
        print(f"wrote {len(results)} results to {args.output_path}")


if __name__ == "__main__":
    main()
