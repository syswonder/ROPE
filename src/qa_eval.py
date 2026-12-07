import json
import os
import re
import string
import hashlib
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import httpx
from openai import OpenAI

from src.llm_retry import log_retry, run_with_retries
from src.passage_rewriter import DEFAULT_REWRITE_LLM_MODEL, strip_think_blocks, write_json
from src.run_metrics import (
    add_token_usage,
    infer_with_token_usage,
    normalize_token_usage,
    round_seconds,
    token_usage_from_response,
    unavailable_token_usage,
)


LLM_JUDGE_SYSTEM_PROMPT = (
    "You are a strict evaluator for QA correctness. "
    "Judge whether the predicted answer semantically matches any provided "
    "ground-truth answer aliases. For location questions, treat hierarchical "
    "geographic containment as acceptable when they clearly refer to the same "
    "place at different granularity."
)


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


def llm_judge_cache_key(
    messages,
    model_name,
    enable_thinking=False,
    base_url=None,
    temperature=0.0,
    max_tokens=220,
):
    payload = {
        "messages": messages,
        "model": model_name,
        "enable_thinking": enable_thinking,
        "base_url": base_url,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


class JsonlJudgeCache:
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
        if entry is None:
            return None
        result = entry.get("result")
        if result is None:
            return None
        cached = dict(result)
        cached["llm_judge_cache_hit"] = True
        cached["llm_judge_cache_key"] = key
        cached_usage = (entry.get("metadata") or {}).get("llm_token_usage")
        cached["llm_token_usage"] = (
            normalize_token_usage(
                cached_usage,
                cache_hit=True,
                logical_request=True,
            )
            if cached_usage is not None
            else unavailable_token_usage(cache_hit=True)
        )
        return cached

    def get_entry(self, key):
        with self.lock:
            entry = self.entries.get(key)
            if entry is None:
                return None
            return dict(entry)

    def set(self, key, result, metadata=None):
        with self.lock:
            if key in self.entries:
                return
            stored_result = dict(result)
            stored_result.pop("llm_judge_cache_hit", None)
            stored_result.pop("llm_judge_cache_key", None)
            stored_result.pop("llm_token_usage", None)
            entry = {
                "key": key,
                "result": stored_result,
                "metadata": metadata or {},
            }
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
            self.entries[key] = entry


def normalize_answer(answer):
    if answer is None:
        return ""
    if not isinstance(answer, str):
        answer = str(answer)

    def remove_articles(text):
        return re.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text):
        return " ".join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    return white_space_fix(remove_articles(remove_punc(answer.lower())))


def exact_match_score(predicted, gold_answers):
    predicted = normalize_answer(predicted)
    return max(
        (1.0 if predicted == normalize_answer(gold) else 0.0 for gold in gold_answers),
        default=0.0,
    )


def contain_score(predicted, gold_answers):
    predicted = normalize_answer(predicted)
    if not predicted:
        return 0.0
    return max(
        (
            1.0
            if normalize_answer(gold)
            and (
                normalize_answer(gold) in predicted
                or predicted in normalize_answer(gold)
            )
            else 0.0
            for gold in gold_answers
        ),
        default=0.0,
    )


def f1_score_one(predicted, gold):
    predicted_tokens = normalize_answer(predicted).split()
    gold_tokens = normalize_answer(gold).split()
    if not predicted_tokens and not gold_tokens:
        return 1.0
    if not predicted_tokens or not gold_tokens:
        return 0.0
    common = Counter(predicted_tokens) & Counter(gold_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(predicted_tokens)
    recall = num_same / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def f1_score(predicted, gold_answers):
    return max((f1_score_one(predicted, gold) for gold in gold_answers), default=0.0)


def extract_json_object(text):
    text = (text or "").strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{[\s\S]*\}", text)
    if not match:
        raise ValueError("No JSON object found in model output.")
    return json.loads(match.group(0))


def build_llm_judge_prompt(question, gold_answers, predicted_answer):
    payload = {
        "task": "semantic_answer_match",
        "question": question,
        "ground_truth_aliases": gold_answers,
        "predicted_answer": predicted_answer,
        "rules": [
            "Return is_correct=true only if predicted_answer clearly refers to the same entity/value as any ground_truth_alias.",
            "Accept aliases, paraphrases, spelling variants, and equivalent descriptions.",
            "Accept different but equivalent date formats, such as '11 September 1962' and 'September 11, 1962'.",
            "For geographic/location questions, containment at different granularity is acceptable when factually consistent and unambiguous.",
            "If prediction is a different entity, different time, different place, or too vague to confirm, return false.",
            "If prediction lists multiple candidates, return true only when at least one is clearly equivalent to ground truth.",
            "Be strict and avoid guessing.",
        ],
        "output_schema": {
            "is_correct": "boolean",
            "matched_ground_truth": "string or empty",
            "normalized_prediction": "string",
            "reason": "short string",
        },
    }
    return (
        "Evaluate the sample and respond with JSON only, no markdown.\n"
        + json.dumps(payload, ensure_ascii=False)
    )


class OpenAIJudgeLLM:
    def __init__(
        self,
        model_name=DEFAULT_REWRITE_LLM_MODEL,
        base_url=None,
        api_key=None,
        timeout=60.0,
        enable_thinking=False,
        temperature=0.0,
        max_tokens=220,
    ):
        self.client = OpenAI(
            api_key=api_key or os.getenv("OPENAI_API_KEY"),
            base_url=base_url or os.getenv("OPENAI_BASE_URL"),
            http_client=httpx.Client(timeout=timeout, trust_env=True),
        )
        self.model_name = model_name
        self.enable_thinking = enable_thinking
        self.temperature = temperature
        self.max_tokens = max_tokens

    def infer_with_token_usage(self, messages):
        kwargs = {}
        if self.enable_thinking:
            kwargs["extra_body"] = {
                "chat_template_kwargs": {"enable_thinking": self.enable_thinking}
            }
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            **kwargs,
        )
        return (
            strip_think_blocks(response.choices[0].message.content or ""),
            token_usage_from_response(response),
        )

    def infer(self, messages):
        text, _usage = self.infer_with_token_usage(messages)
        return text


_thread_local = threading.local()


def get_thread_judge_llm(
    model_name=DEFAULT_REWRITE_LLM_MODEL,
    base_url=None,
    api_key=None,
    enable_thinking=False,
    temperature=0.0,
    max_tokens=220,
):
    resolved_base_url = base_url or os.getenv("OPENAI_BASE_URL")
    resolved_api_key = api_key or os.getenv("OPENAI_API_KEY")
    cache_key = (
        model_name,
        resolved_base_url,
        resolved_api_key,
        enable_thinking,
        temperature,
        max_tokens,
    )
    llm_cache = getattr(_thread_local, "judge_llm_cache", None)
    if llm_cache is None:
        llm_cache = {}
        _thread_local.judge_llm_cache = llm_cache
    if cache_key not in llm_cache:
        llm_cache[cache_key] = OpenAIJudgeLLM(
            model_name=model_name,
            base_url=base_url,
            api_key=api_key,
            enable_thinking=enable_thinking,
            temperature=temperature,
            max_tokens=max_tokens,
        )
    return llm_cache[cache_key]


def judge_with_llm(
    question,
    gold_answers,
    predicted_answer,
    model_name=DEFAULT_REWRITE_LLM_MODEL,
    base_url=None,
    api_key=None,
    enable_thinking=False,
    retries=3,
    sleep_seconds=1.0,
    sleep_seconds_max=30.0,
    temperature=0.0,
    max_tokens=220,
    judge_cache=None,
):
    messages = [
        {"role": "system", "content": LLM_JUDGE_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": build_llm_judge_prompt(question, gold_answers, predicted_answer),
        },
    ]
    resolved_base_url = base_url or os.getenv("OPENAI_BASE_URL")
    cache_key = None
    if judge_cache is not None:
        cache_key = llm_judge_cache_key(
            messages,
            model_name,
            enable_thinking=enable_thinking,
            base_url=resolved_base_url,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        cached = judge_cache.get(cache_key)
        if cached is not None:
            return cached

    llm = get_thread_judge_llm(
        model_name=model_name,
        base_url=resolved_base_url,
        api_key=api_key,
        enable_thinking=enable_thinking,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    try:
        raw_output, token_usage = run_with_retries(
            lambda: infer_with_token_usage(llm, messages),
            retries=retries,
            retry_sleep=sleep_seconds,
            retry_sleep_max=sleep_seconds_max,
            label="LLM judge",
        )
        parsed = extract_json_object(raw_output)
        result = {
            "is_correct": bool(parsed.get("is_correct", False)),
            "matched_ground_truth": str(parsed.get("matched_ground_truth", "")),
            "normalized_prediction": str(parsed.get("normalized_prediction", "")),
            "reason": str(parsed.get("reason", "")),
            "raw_output": raw_output,
            "llm_judge_cache_hit": False,
            "llm_judge_cache_key": cache_key,
            "llm_token_usage": token_usage,
        }
        if judge_cache is not None:
            judge_cache.set(
                cache_key,
                result,
                metadata={
                    "question": question,
                    "gold_answers": gold_answers,
                    "predicted_answer": predicted_answer,
                    "model": model_name,
                    "enable_thinking": enable_thinking,
                    "openai_base_url": resolved_base_url,
                    "llm_token_usage": token_usage,
                },
            )
        return result
    except Exception as exc:
        last_error = str(exc)
    return {
        "is_correct": False,
        "matched_ground_truth": "",
        "normalized_prediction": "",
        "reason": "judge_failed",
        "raw_output": last_error,
        "llm_judge_cache_hit": False,
        "llm_judge_cache_key": cache_key,
        "llm_token_usage": unavailable_token_usage(),
    }


def finalize_eval_metrics(output, stage_started):
    usages = []
    for item in output.get("results", []):
        judge_result = item.get("evaluation", {}).get("llm_judge", {})
        usage = judge_result.get("llm_token_usage")
        if usage is not None:
            usages.append(usage)
        judge_result.pop("llm_token_usage", None)
    output["timing"] = {
        "llm_eval_time_sec": round_seconds(time.perf_counter() - stage_started),
    }
    output["token_usage"] = add_token_usage(*usages)
    return output


def get_gold_answers(result):
    answers = []
    canonical_answer = result.get("gold_answer")
    if canonical_answer is None:
        canonical_answer = result.get("answer")
    for value in (
        canonical_answer,
        result.get("gold_answers"),
        result.get("answer_aliases"),
    ):
        values = value if isinstance(value, list) else [value]
        for answer in values:
            if answer is None:
                continue
            answer = str(answer)
            if answer.strip() and answer not in answers:
                answers.append(answer)
    return answers


def evaluate_basic_result(result):
    predicted = str(
        result.get("predicted_answer", result.get("pred_answer", result.get("prediction", "")))
        or ""
    )
    gold_answers = get_gold_answers(result)
    return {
        "em": exact_match_score(predicted, gold_answers),
        "f1": f1_score(predicted, gold_answers),
        "contain": contain_score(predicted, gold_answers),
    }


def summarize_results(results):
    count = len(results)
    if count == 0:
        return {
            "count": 0,
            "exact_match": 0.0,
            "f1": 0.0,
            "contain": 0.0,
            "llm_judge_accuracy": None,
            "llm_judge_count": 0,
            "llm_judge_failed_count": 0,
        }
    em_values = [item["evaluation"]["em"] for item in results]
    f1_values = [item["evaluation"]["f1"] for item in results]
    contain_values = [item["evaluation"]["contain"] for item in results]
    judge_values = [
        item["evaluation"]["llm_judge"]["is_correct"]
        for item in results
        if "llm_judge" in item["evaluation"]
    ]
    judge_failed = [
        item
        for item in results
        if item["evaluation"].get("llm_judge", {}).get("reason") == "judge_failed"
    ]
    return {
        "count": count,
        "exact_match": sum(em_values) / count,
        "f1": sum(f1_values) / count,
        "contain": sum(contain_values) / count,
        "llm_judge_accuracy": (
            sum(1.0 if value else 0.0 for value in judge_values) / len(judge_values)
            if judge_values
            else None
        ),
        "llm_judge_count": len(judge_values),
        "llm_judge_failed_count": len(judge_failed),
    }


def _llm_judge_retry_sleep_seconds(sleep_seconds, sleep_seconds_max, retry_round):
    wait_seconds = sleep_seconds * (2 ** max(retry_round - 1, 0))
    if sleep_seconds_max is not None:
        wait_seconds = min(sleep_seconds_max, wait_seconds)
    return max(wait_seconds, 0.0)


def _judge_evaluated_index(
    evaluated_results,
    index,
    llm_judge_model=DEFAULT_REWRITE_LLM_MODEL,
    llm_judge_enable_thinking=False,
    judge_cache=None,
    api_key=None,
    base_url=None,
):
    item = evaluated_results[index]
    return index, judge_with_llm(
        question=str(item.get("question", "")),
        gold_answers=get_gold_answers(item),
        predicted_answer=str(item.get("predicted_answer", item.get("pred_answer", "")) or ""),
        model_name=llm_judge_model,
        base_url=base_url,
        api_key=api_key,
        enable_thinking=llm_judge_enable_thinking,
        retries=0,
        sleep_seconds=0.0,
        sleep_seconds_max=0.0,
        judge_cache=judge_cache,
    )


def _run_llm_judge_rounds(
    evaluated_results,
    judge_indices,
    output,
    output_path,
    llm_judge_model=DEFAULT_REWRITE_LLM_MODEL,
    llm_judge_workers=1,
    llm_judge_retries=3,
    llm_judge_sleep_seconds=1.0,
    llm_judge_sleep_seconds_max=30.0,
    llm_judge_enable_thinking=False,
    judge_cache=None,
    api_key=None,
    base_url=None,
):
    pending = list(judge_indices)
    max_rounds = max(llm_judge_retries, 0) + 1
    workers = max(llm_judge_workers, 1)

    for round_id in range(1, max_rounds + 1):
        if not pending:
            break
        if round_id > 1:
            log_retry(
                f"LLM judge retry round {round_id - 1}/{max_rounds - 1}: "
                f"pending={len(pending)}"
            )

        next_pending = []
        if workers <= 1:
            iterable = progress_iter(
                pending,
                desc="LLM judge" if round_id == 1 else f"LLM judge retry round {round_id - 1}",
                unit="sample",
            )
            for index in iterable:
                _, judge_result = _judge_evaluated_index(
                    evaluated_results,
                    index,
                    llm_judge_model=llm_judge_model,
                    llm_judge_enable_thinking=llm_judge_enable_thinking,
                    judge_cache=judge_cache,
                    api_key=api_key,
                    base_url=base_url,
                )
                evaluated_results[index]["evaluation"]["llm_judge"] = judge_result
                if judge_result.get("reason") == "judge_failed":
                    next_pending.append(index)
                output["summary"] = summarize_results(evaluated_results)
                write_json(output_path, output)
        else:
            with ThreadPoolExecutor(max_workers=workers) as executor:
                futures = {
                    executor.submit(
                        _judge_evaluated_index,
                        evaluated_results,
                        index,
                        llm_judge_model,
                        llm_judge_enable_thinking,
                        judge_cache,
                        api_key,
                        base_url,
                    ): index
                    for index in pending
                }
                completed = progress_iter(
                    as_completed(futures),
                    total=len(futures),
                    desc=(
                        "LLM judge"
                        if round_id == 1
                        else f"LLM judge retry round {round_id - 1}"
                    ),
                    unit="sample",
                )
                for future in completed:
                    index = futures[future]
                    try:
                        item_index, judge_result = future.result()
                    except Exception as exc:  # noqa: BLE001
                        item_index = index
                        judge_result = {
                            "is_correct": False,
                            "matched_ground_truth": "",
                            "normalized_prediction": "",
                            "reason": "judge_failed",
                            "raw_output": str(exc),
                            "llm_judge_cache_hit": False,
                            "llm_judge_cache_key": None,
                        }
                    evaluated_results[item_index]["evaluation"]["llm_judge"] = judge_result
                    if judge_result.get("reason") == "judge_failed":
                        next_pending.append(item_index)
                    output["summary"] = summarize_results(evaluated_results)
                    write_json(output_path, output)

        pending = next_pending
        if pending and round_id < max_rounds:
            wait_seconds = _llm_judge_retry_sleep_seconds(
                llm_judge_sleep_seconds,
                llm_judge_sleep_seconds_max,
                round_id,
            )
            log_retry(
                f"LLM judge round {round_id}/{max_rounds} finished with "
                f"{len(pending)} failures; sleeping {wait_seconds:.1f}s before retry"
            )
            if wait_seconds > 0:
                time.sleep(wait_seconds)

    if pending:
        log_retry(
            f"WARNING: LLM judge still has {len(pending)} failed samples after "
            f"{max_rounds} rounds."
        )


def evaluate_rag_qa_file(
    input_path,
    output_path,
    llm_judge=False,
    llm_judge_only_unmatched=True,
    llm_judge_model=DEFAULT_REWRITE_LLM_MODEL,
    llm_judge_workers=1,
    llm_judge_retries=3,
    llm_judge_sleep_seconds=1.0,
    llm_judge_sleep_seconds_max=30.0,
    llm_judge_enable_thinking=False,
    llm_judge_cache_path=None,
    api_key=None,
    base_url=None,
):
    stage_started = time.perf_counter()
    data = read_json(input_path)
    results = data.get("results", data if isinstance(data, list) else [])
    if not isinstance(results, list):
        raise ValueError("Input must be a QA output object with results, or a list.")

    evaluated_results = []
    for result in results:
        item = dict(result)
        item["evaluation"] = evaluate_basic_result(item)
        evaluated_results.append(item)

    output = {
        "config": {
            "input_path": str(input_path),
            "llm_judge": llm_judge,
            "llm_judge_only_unmatched": llm_judge_only_unmatched,
            "llm_judge_model": llm_judge_model,
            "llm_judge_workers": llm_judge_workers,
            "llm_judge_retries": llm_judge_retries,
            "llm_judge_sleep_seconds": llm_judge_sleep_seconds,
            "llm_judge_sleep_seconds_max": llm_judge_sleep_seconds_max,
            "llm_judge_enable_thinking": llm_judge_enable_thinking,
            "llm_judge_cache_path": (
                str(llm_judge_cache_path) if llm_judge_cache_path else None
            ),
            "openai_base_url": base_url or os.getenv("OPENAI_BASE_URL"),
        },
        "qa_config": data.get("config", {}) if isinstance(data, dict) else {},
        "summary": {},
        "results": evaluated_results,
    }
    output["summary"] = summarize_results(evaluated_results)
    write_json(output_path, output)

    if not llm_judge:
        finalize_eval_metrics(output, stage_started)
        write_json(output_path, output)
        return output
    judge_cache = JsonlJudgeCache(llm_judge_cache_path) if llm_judge_cache_path else None
    resolved_base_url = base_url or os.getenv("OPENAI_BASE_URL")

    judge_indices = []
    cached_judge_count = 0
    for index, item in enumerate(evaluated_results):
        basic_correct = item["evaluation"]["em"] == 1.0 or item["evaluation"]["contain"] == 1.0
        if llm_judge_only_unmatched and basic_correct:
            item["evaluation"]["llm_judge"] = {
                "is_correct": True,
                "matched_ground_truth": get_gold_answers(item)[0] if get_gold_answers(item) else "",
                "normalized_prediction": normalize_answer(
                    item.get("predicted_answer", item.get("pred_answer", ""))
                ),
                "reason": "skipped_basic_match",
                "raw_output": "",
            }
            continue
        if judge_cache is not None:
            messages = [
                {"role": "system", "content": LLM_JUDGE_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": build_llm_judge_prompt(
                        str(item.get("question", "")),
                        get_gold_answers(item),
                        str(
                            item.get(
                                "predicted_answer",
                                item.get("pred_answer", ""),
                            )
                            or ""
                        ),
                    ),
                },
            ]
            cache_key = llm_judge_cache_key(
                messages,
                llm_judge_model,
                enable_thinking=llm_judge_enable_thinking,
                base_url=resolved_base_url,
                temperature=0.0,
                max_tokens=220,
            )
            cached = judge_cache.get(cache_key)
            if cached is not None:
                item["evaluation"]["llm_judge"] = cached
                cached_judge_count += 1
                continue
        judge_indices.append(index)

    if cached_judge_count:
        print(f"LLM judge cache hits: {cached_judge_count}", flush=True)
    if not judge_indices:
        output["summary"] = summarize_results(evaluated_results)
        finalize_eval_metrics(output, stage_started)
        write_json(output_path, output)
        return output
    if not (api_key or os.getenv("OPENAI_API_KEY")):
        raise ValueError("Missing OPENAI_API_KEY for --llm_judge.")

    _run_llm_judge_rounds(
        evaluated_results,
        judge_indices,
        output,
        output_path,
        llm_judge_model=llm_judge_model,
        llm_judge_workers=llm_judge_workers,
        llm_judge_retries=llm_judge_retries,
        llm_judge_sleep_seconds=llm_judge_sleep_seconds,
        llm_judge_sleep_seconds_max=llm_judge_sleep_seconds_max,
        llm_judge_enable_thinking=llm_judge_enable_thinking,
        judge_cache=judge_cache,
        api_key=api_key,
        base_url=resolved_base_url,
    )

    output["summary"] = summarize_results(evaluated_results)
    finalize_eval_metrics(output, stage_started)
    write_json(output_path, output)
    return output
