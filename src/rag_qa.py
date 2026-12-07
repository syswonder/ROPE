"""Format ROPE evidence groups and generate the final answer.

Paper correspondence: subsection "Relation-Driven Retrieval", paragraph
"From Evidence Groups to Answer Generation".
"""

import json
import os
import hashlib
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from src.llm_retry import log_retry, run_with_retries
from src.passage_rewriter import DEFAULT_REWRITE_LLM_MODEL, OpenAIChatLLM, write_json
from src.run_metrics import (
    aggregate_token_usage,
    infer_with_token_usage,
    normalize_token_usage,
    round_seconds,
    unavailable_token_usage,
)


DEFAULT_QA_SYSTEM_PROMPT = (
    "As an advanced reading comprehension assistant, your task is to analyze "
    "text passages and corresponding questions meticulously. Your response "
    'starts after "Thought: ", where you will methodically break down the '
    "reasoning process, illustrating how you arrive at conclusions. Conclude "
    'with "Answer: " to present a concise, definitive response, devoid of '
    "additional elaborations."
)

ONE_SHOT_QA_MESSAGES = [
    {
        "role": "user",
        "content": (
            "Wikipedia Title: The Last Horse\n"
            "The Last Horse (Spanish:El ultimo caballo) is a 1950 Spanish "
            "comedy film directed by Edgar Neville starring Fernando Fernan Gomez.\n"
            "Wikipedia Title: Southampton\n"
            "The University of Southampton, which was founded in 1862 and "
            "received its Royal Charter as a university in 1952, has over "
            "22,000 students.\n"
            "Wikipedia Title: Neville A. Stanton\n"
            "Neville A. Stanton is a British Professor of Human Factors and "
            "Ergonomics at the University of Southampton.\n\n"
            "Question: When was Neville A. Stanton's employer founded?\n"
            "Thought: "
        ),
    },
    {
        "role": "assistant",
        "content": (
            "The employer of Neville A. Stanton is University of Southampton. "
            "The University of Southampton was founded in 1862.\n"
            "Answer: 1862."
        ),
    },
]


def progress_iter(iterable, **kwargs):
    try:
        from tqdm.auto import tqdm
    except ImportError:
        return iterable
    return tqdm(iterable, **kwargs)


def read_json(path):
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def canonical_json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def qa_cache_key(messages, model_name, enable_thinking=False, base_url=None):
    payload = {
        "messages": messages,
        "model": model_name,
        "enable_thinking": enable_thinking,
        "base_url": base_url,
    }
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


class JsonlQACache:
    def __init__(self, path):
        self.path = Path(path)
        self.lock = threading.Lock()
        self.entries = {}
        if self.path.exists():
            with self.path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    entry = json.loads(line)
                    key = entry.get("key")
                    if key:
                        self.entries[key] = entry

    def get(self, key):
        entry = self.get_entry(key)
        return entry.get("raw_response") if entry is not None else None

    def get_entry(self, key):
        with self.lock:
            entry = self.entries.get(key)
            if entry is None:
                return None
            return dict(entry)

    def set(self, key, raw_response, metadata=None):
        with self.lock:
            if key in self.entries:
                return
            entry = {
                "key": key,
                "raw_response": raw_response,
                "metadata": metadata or {},
            }
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
            self.entries[key] = entry


def select_group_sentences(group, max_sentences_per_group=None):
    sentences = list(group.get("sentences", []))
    if max_sentences_per_group is None or max_sentences_per_group == -1:
        return sentences
    if max_sentences_per_group < -1:
        raise ValueError(
            "max_sentences_per_group must be -1 for all sentences, "
            "or a non-negative integer."
        )
    return sentences[:max_sentences_per_group]


def build_evidence_groups(
    result,
    top_n_groups=3,
    max_sentences_per_group=12,
    max_total_sentences=None,
):
    """Select the top-K ranked groups and their bounded sentence contents.

    Paper correspondence: paragraph "From Evidence Groups to Answer
    Generation"; the reported experiments use top K=3 (Sec. "Experimental
    Setup", paragraph "Implementation Details").
    """
    evidence_groups = []
    used_sentence_count = 0
    groups = result.get("top_entity_groups", [])[:top_n_groups]
    for group_index, group in enumerate(groups, start=1):
        selected_sentences = []
        for sentence in select_group_sentences(group, max_sentences_per_group):
            if max_total_sentences is not None and used_sentence_count >= max_total_sentences:
                break
            selected_sentences.append(
                {
                    "sentence_id": sentence.get("sentence_id"),
                    "passage_id": sentence.get("passage_id"),
                    "passage_title": sentence.get("passage_title"),
                    "sentence_index": sentence.get("sentence_index"),
                    "text": sentence.get("text", ""),
                    "retrieval_score": sentence.get("retrieval_score"),
                    "retrieval_rank": sentence.get("retrieval_rank"),
                    "retrieval_subquestion_indices": sentence.get(
                        "retrieval_subquestion_indices", []
                    ),
                }
            )
            used_sentence_count += 1
        evidence_groups.append(
            {
                "rank": group.get("rank", group_index),
                "titles": group.get("titles", []),
                "entity_count": group.get("entity_count"),
                "activated_sentence_count": group.get("activated_sentence_count"),
                "sentences": selected_sentences,
            }
        )
        if max_total_sentences is not None and used_sentence_count >= max_total_sentences:
            break
    return evidence_groups


def format_evidence_for_prompt(evidence_groups):
    """Serialize each evidence group as the paper's `[Group i]` block.

    Paper correspondence: paragraph "From Evidence Groups to Answer
    Generation".
    """
    if not evidence_groups:
        return "No evidence groups were retrieved."

    lines = []
    for group in evidence_groups:
        titles = ", ".join(group.get("titles", [])) or "unknown"
        lines.append(f"[Group {group['rank']}]")
        lines.append(f"Titles: {titles}")
        for sentence_index, sentence in enumerate(group.get("sentences", []), start=1):
            title = (
                "source"
                if sentence.get("title_is_synthetic")
                else sentence.get("passage_title") or "unknown"
            )
            text = sentence.get("text", "").strip()
            lines.append(f"{sentence_index}. ({title}) {text}")
        if not group.get("sentences"):
            lines.append("(No sentences selected from this group.)")
        lines.append("")
    return "\n".join(lines).strip()


def build_qa_messages(result, evidence_groups, system_prompt=DEFAULT_QA_SYSTEM_PROMPT):
    """Combine group blocks, Q(q), and the original question for the answer LLM.

    Paper correspondence: paragraph "From Evidence Groups to Answer
    Generation".
    """
    question = result.get("question", "")
    subquestions = [
        subquestion.get("subquestion")
        for subquestion in result.get("subquestions", [])
        if subquestion.get("subquestion")
    ]
    subquestion_text = "\n".join(
        f"{index}. {subquestion}"
        for index, subquestion in enumerate(subquestions, start=1)
    )
    if not subquestion_text:
        subquestion_text = "None provided."

    user_prompt = (
        f"{format_evidence_for_prompt(evidence_groups)}\n\n"
        f"Question decomposition:\n{subquestion_text}\n\n"
        f"Question: {question}\n"
        "Thought: "
    )
    return [
        {"role": "system", "content": system_prompt},
        *ONE_SHOT_QA_MESSAGES,
        {"role": "user", "content": user_prompt},
    ]


def parse_answer(raw_response):
    """Read the final answer after the prompt's fixed `Answer:` marker.

    Paper correspondence: paragraph "From Evidence Groups to Answer
    Generation".
    """
    if raw_response is None:
        return ""
    marker = "Answer:"
    if marker in raw_response:
        return raw_response.rsplit(marker, 1)[1].strip()
    return raw_response.strip()


def used_group_summaries(evidence_groups):
    return [
        {
            "rank": group.get("rank"),
            "titles": group.get("titles", []),
            "entity_count": group.get("entity_count"),
            "activated_sentence_count": group.get("activated_sentence_count"),
            "selected_sentence_count": len(group.get("sentences", [])),
        }
        for group in evidence_groups
    ]


def evidence_stats(evidence_groups):
    sentence_count = 0
    passage_ids = set()
    titles = set()
    for group in evidence_groups:
        for title in group.get("titles", []):
            if title:
                titles.add(title)
        for sentence in group.get("sentences", []):
            sentence_count += 1
            passage_id = sentence.get("passage_id")
            passage_title = sentence.get("passage_title")
            if passage_id:
                passage_ids.add(str(passage_id))
            if passage_title:
                titles.add(passage_title)
    return {
        "group_count": len(evidence_groups),
        "sentence_count": sentence_count,
        "passage_count": len(passage_ids),
        "title_count": len(titles),
        "passage_ids": sorted(passage_ids),
        "titles": sorted(titles),
    }


def build_qa_cache_lookup(
    result,
    model_name,
    top_n_groups=3,
    max_sentences_per_group=12,
    max_total_sentences=None,
    system_prompt=DEFAULT_QA_SYSTEM_PROMPT,
    enable_thinking=False,
    base_url=None,
):
    evidence_groups = build_evidence_groups(
        result,
        top_n_groups=top_n_groups,
        max_sentences_per_group=max_sentences_per_group,
        max_total_sentences=max_total_sentences,
    )
    messages = build_qa_messages(result, evidence_groups, system_prompt=system_prompt)
    cache_key = qa_cache_key(
        messages,
        model_name,
        enable_thinking=enable_thinking,
        base_url=base_url,
    )
    return cache_key, messages, evidence_groups


def build_qa_output(
    result,
    raw_response,
    evidence_groups,
    cache_hit=False,
    cache_key=None,
    save_prompts=False,
    messages=None,
    llm_token_usage=None,
):
    answer = parse_answer(raw_response)
    canonical_answer = result.get("answer")
    answer_aliases = list(result.get("answer_aliases") or [])
    gold_answers = []
    for gold_answer in [canonical_answer, *answer_aliases]:
        if (
            gold_answer is not None
            and str(gold_answer).strip()
            and gold_answer not in gold_answers
        ):
            gold_answers.append(gold_answer)
    output = {
        "sample_index": result.get("sample_index"),
        "id": result.get("id"),
        "question": result.get("question"),
        "gold_answer": canonical_answer,
        "answer_aliases": answer_aliases,
        "gold_answers": gold_answers,
        "predicted_answer": answer,
        "raw_response": raw_response,
        "qa_cache_hit": cache_hit,
        "qa_cache_key": cache_key,
        "llm_token_usage": normalize_token_usage(llm_token_usage),
        "used_groups": used_group_summaries(evidence_groups),
        "evidence_stats": evidence_stats(evidence_groups),
    }
    if save_prompts:
        output["messages"] = messages
        output["evidence_groups"] = evidence_groups
    return output


def answer_result_with_llm(
    result,
    llm,
    model_name=None,
    enable_thinking=False,
    qa_cache=None,
    top_n_groups=3,
    max_sentences_per_group=12,
    max_total_sentences=None,
    save_prompts=False,
    system_prompt=DEFAULT_QA_SYSTEM_PROMPT,
    retries=3,
    retry_sleep=1.0,
    retry_sleep_max=30.0,
):
    cache_key = None
    cache_hit = False
    raw_response = None
    token_usage = None
    evidence_groups = build_evidence_groups(
        result,
        top_n_groups=top_n_groups,
        max_sentences_per_group=max_sentences_per_group,
        max_total_sentences=max_total_sentences,
    )
    messages = build_qa_messages(
        result,
        evidence_groups,
        system_prompt=system_prompt,
    )
    if qa_cache is not None:
        cache_key = qa_cache_key(
            messages,
            model_name or getattr(llm, "model_name", None),
            enable_thinking=enable_thinking,
            base_url=os.getenv("OPENAI_BASE_URL"),
        )
        cache_entry = qa_cache.get_entry(cache_key)
        raw_response = cache_entry.get("raw_response") if cache_entry else None
        cache_hit = raw_response is not None
        if cache_hit:
            cached_usage = (cache_entry.get("metadata") or {}).get("llm_token_usage")
            token_usage = (
                normalize_token_usage(
                    cached_usage,
                    cache_hit=True,
                    logical_request=True,
                )
                if cached_usage is not None
                else unavailable_token_usage(cache_hit=True)
            )
    else:
        raw_response = None
    if raw_response is None:
        raw_response, token_usage = run_with_retries(
            lambda: infer_with_token_usage(llm, messages),
            retries=retries,
            retry_sleep=retry_sleep,
            retry_sleep_max=retry_sleep_max,
            label="QA generation",
        )
        if qa_cache is not None:
            qa_cache.set(
                cache_key,
                raw_response,
                metadata={
                    "id": result.get("id"),
                    "sample_index": result.get("sample_index"),
                    "model": model_name or getattr(llm, "model_name", None),
                    "enable_thinking": enable_thinking,
                    "openai_base_url": os.getenv("OPENAI_BASE_URL"),
                    "llm_token_usage": token_usage,
                },
            )
    return build_qa_output(
        result,
        raw_response,
        evidence_groups,
        cache_hit=cache_hit,
        cache_key=cache_key,
        save_prompts=save_prompts,
        messages=messages,
        llm_token_usage=token_usage,
    )


_thread_local = threading.local()


def get_thread_qa_llm(model_name, enable_thinking=False):
    cache_key = (model_name, enable_thinking)
    llm_cache = getattr(_thread_local, "qa_llm_cache", None)
    if llm_cache is None:
        llm_cache = {}
        _thread_local.qa_llm_cache = llm_cache
    if cache_key not in llm_cache:
        llm_cache[cache_key] = OpenAIChatLLM(
            model_name,
            enable_thinking=enable_thinking,
        )
    return llm_cache[cache_key]


def answer_result_with_new_client(
    result,
    model_name,
    top_n_groups,
    max_sentences_per_group,
    max_total_sentences,
    save_prompts,
    system_prompt,
    enable_thinking,
    retries,
    retry_sleep,
    retry_sleep_max,
    qa_cache,
):
    llm = get_thread_qa_llm(model_name, enable_thinking=enable_thinking)
    return answer_result_with_llm(
        result,
        llm,
        model_name=model_name,
        enable_thinking=enable_thinking,
        qa_cache=qa_cache,
        top_n_groups=top_n_groups,
        max_sentences_per_group=max_sentences_per_group,
        max_total_sentences=max_total_sentences,
        save_prompts=save_prompts,
        system_prompt=system_prompt,
        retries=retries,
        retry_sleep=retry_sleep,
        retry_sleep_max=retry_sleep_max,
    )


def _qa_retry_sleep_seconds(retry_sleep, retry_sleep_max, retry_round):
    sleep_seconds = retry_sleep * (2 ** max(retry_round - 1, 0))
    if retry_sleep_max is not None:
        sleep_seconds = min(retry_sleep_max, sleep_seconds)
    return max(sleep_seconds, 0.0)


def _run_one_qa_attempt(
    result,
    model_name,
    top_n_groups,
    max_sentences_per_group,
    max_total_sentences,
    save_prompts,
    system_prompt,
    enable_thinking,
    qa_cache,
):
    return answer_result_with_new_client(
        result,
        model_name,
        top_n_groups,
        max_sentences_per_group,
        max_total_sentences,
        save_prompts,
        system_prompt,
        enable_thinking,
        0,
        0.0,
        0.0,
        qa_cache,
    )


def _run_rag_qa_rounds(
    results,
    model_name,
    top_n_groups,
    max_sentences_per_group,
    max_total_sentences,
    workers,
    save_prompts,
    system_prompt,
    enable_thinking,
    retries,
    retry_sleep,
    retry_sleep_max,
    qa_cache,
):
    qa_results = [None] * len(results)
    pending = list(range(len(results)))
    max_rounds = max(retries, 0) + 1
    current_workers = max(workers, 1)
    last_errors = {}

    for round_id in range(1, max_rounds + 1):
        if not pending:
            break
        if round_id > 1:
            log_retry(
                f"QA generation retry round {round_id - 1}/{max_rounds - 1}: "
                f"pending={len(pending)}"
            )

        next_pending = []
        if current_workers <= 1:
            indexed_results = progress_iter(
                pending,
                total=len(pending),
                desc=(
                    "QA questions"
                    if round_id == 1
                    else f"QA retry round {round_id - 1}"
                ),
                unit="question",
            )
            for index in indexed_results:
                try:
                    qa_results[index] = _run_one_qa_attempt(
                        results[index],
                        model_name,
                        top_n_groups,
                        max_sentences_per_group,
                        max_total_sentences,
                        save_prompts,
                        system_prompt,
                        enable_thinking,
                        qa_cache,
                    )
                    last_errors.pop(index, None)
                except Exception as exc:  # noqa: BLE001
                    last_errors[index] = exc
                    next_pending.append(index)
        else:
            with ThreadPoolExecutor(max_workers=current_workers) as executor:
                futures = {
                    executor.submit(
                        _run_one_qa_attempt,
                        results[index],
                        model_name,
                        top_n_groups,
                        max_sentences_per_group,
                        max_total_sentences,
                        save_prompts,
                        system_prompt,
                        enable_thinking,
                        qa_cache,
                    ): index
                    for index in pending
                }
                completed_futures = progress_iter(
                    as_completed(futures),
                    total=len(futures),
                    desc=(
                        "QA questions"
                        if round_id == 1
                        else f"QA retry round {round_id - 1}"
                    ),
                    unit="question",
                )
                for future in completed_futures:
                    index = futures[future]
                    try:
                        qa_results[index] = future.result()
                        last_errors.pop(index, None)
                    except Exception as exc:  # noqa: BLE001
                        last_errors[index] = exc
                        next_pending.append(index)

        pending = next_pending
        if pending and round_id < max_rounds:
            sleep_seconds = _qa_retry_sleep_seconds(
                retry_sleep,
                retry_sleep_max,
                round_id,
            )
            log_retry(
                f"QA generation round {round_id}/{max_rounds} finished with "
                f"{len(pending)} failures; sleeping {sleep_seconds:.1f}s before retry"
            )
            if sleep_seconds > 0:
                time.sleep(sleep_seconds)

    if pending:
        samples = []
        for index in pending[:5]:
            exc = last_errors.get(index)
            samples.append(
                f"index={index}, id={results[index].get('id')}, "
                f"error={type(exc).__name__ if exc else 'unknown'}: {exc}"
            )
        raise RuntimeError(
            f"QA generation failed for {len(pending)} questions after "
            f"{max_rounds} rounds. Examples: " + " | ".join(samples)
        )
    return qa_results


def run_rag_qa(
    retrieval_path,
    output_path,
    model_name=DEFAULT_REWRITE_LLM_MODEL,
    top_n_groups=3,
    max_sentences_per_group=12,
    max_total_sentences=None,
    question_limit=None,
    workers=1,
    save_prompts=False,
    system_prompt=DEFAULT_QA_SYSTEM_PROMPT,
    enable_thinking=False,
    retries=3,
    retry_sleep=1.0,
    retry_sleep_max=30.0,
    qa_cache_path=None,
):
    stage_started = time.perf_counter()
    retrieval = read_json(retrieval_path)
    results = retrieval.get("results", [])
    if question_limit is not None:
        results = results[:question_limit]

    config = {
        "retrieval_path": str(retrieval_path),
        "model": model_name,
        "top_n_groups": top_n_groups,
        "max_sentences_per_group": max_sentences_per_group,
        "max_total_sentences": max_total_sentences,
        "question_limit": question_limit,
        "workers": workers,
        "retries": retries,
        "retry_sleep": retry_sleep,
        "retry_sleep_max": retry_sleep_max,
        "qa_cache_path": str(qa_cache_path) if qa_cache_path else None,
        "save_prompts": save_prompts,
        "enable_thinking": enable_thinking,
        "openai_base_url": os.getenv("OPENAI_BASE_URL"),
    }

    qa_cache = JsonlQACache(qa_cache_path) if qa_cache_path else None
    qa_results = [None] * len(results)
    pending_results = results
    pending_indices = list(range(len(results)))
    cached_qa_count = 0

    if qa_cache is not None:
        pending_results = []
        pending_indices = []
        resolved_base_url = os.getenv("OPENAI_BASE_URL")
        for index, result in enumerate(results):
            cache_key, messages, evidence_groups = build_qa_cache_lookup(
                result,
                model_name,
                top_n_groups=top_n_groups,
                max_sentences_per_group=max_sentences_per_group,
                max_total_sentences=max_total_sentences,
                system_prompt=system_prompt,
                enable_thinking=enable_thinking,
                base_url=resolved_base_url,
            )
            cache_entry = qa_cache.get_entry(cache_key)
            raw_response = cache_entry.get("raw_response") if cache_entry else None
            if raw_response is not None:
                cached_usage = (cache_entry.get("metadata") or {}).get(
                    "llm_token_usage"
                )
                qa_results[index] = build_qa_output(
                    result,
                    raw_response,
                    evidence_groups,
                    cache_hit=True,
                    cache_key=cache_key,
                    save_prompts=save_prompts,
                    messages=messages,
                    llm_token_usage=(
                        normalize_token_usage(
                            cached_usage,
                            cache_hit=True,
                            logical_request=True,
                        )
                        if cached_usage is not None
                        else unavailable_token_usage(cache_hit=True)
                    ),
                )
                cached_qa_count += 1
                continue
            pending_results.append(result)
            pending_indices.append(index)

    if cached_qa_count:
        print(f"QA cache hits: {cached_qa_count}", flush=True)

    if pending_results:
        pending_qa_results = _run_rag_qa_rounds(
            pending_results,
            model_name,
            top_n_groups,
            max_sentences_per_group,
            max_total_sentences,
            workers,
            save_prompts,
            system_prompt,
            enable_thinking,
            retries,
            retry_sleep,
            retry_sleep_max,
            qa_cache,
        )
        for index, qa_result in zip(pending_indices, pending_qa_results):
            qa_results[index] = qa_result

    token_usage = aggregate_token_usage(qa_results)
    for qa_result in qa_results:
        if isinstance(qa_result, dict):
            qa_result.pop("llm_token_usage", None)

    output = {
        "config": config,
        "retrieval_config": retrieval.get("config", {}),
        "results": qa_results,
        "timing": {
            "qa_time_sec": round_seconds(time.perf_counter() - stage_started),
        },
        "token_usage": token_usage,
    }
    write_json(output_path, output)
    return output
