from types import SimpleNamespace

import numpy as np

from src.entity_set_retrieval import (
    add_batch_retrieval_query_timing,
    collect_retrieval_query_timings,
    initialize_retrieval_query_timings,
    score_subquestion_sentences,
)
from src.qa_eval import JsonlJudgeCache
from src.rag_qa import JsonlQACache
from src.run_metrics import (
    add_token_usage,
    normalize_token_usage,
    token_usage_from_response,
)
from src.workflow_metrics import build_workflow_metrics, default_timing_output_path


def usage(prompt, completion, *, cache_hits=0, requests=1):
    return {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": prompt + completion,
        "num_requests": requests,
        "cache_hit_requests": cache_hits,
        "usage_unavailable_requests": 0,
    }


def test_token_usage_from_openai_compatible_response():
    response = SimpleNamespace(
        usage=SimpleNamespace(
            prompt_tokens=12,
            completion_tokens=5,
            total_tokens=17,
        )
    )

    assert token_usage_from_response(response) == usage(12, 5)


def test_token_usage_total_falls_back_to_prompt_plus_completion():
    normalized = normalize_token_usage(
        {"prompt_tokens": 7, "completion_tokens": 3},
        logical_request=True,
    )

    assert normalized == usage(7, 3)


def test_add_token_usage_sums_all_counters():
    assert add_token_usage(usage(10, 2), usage(5, 4, cache_hits=1)) == {
        "prompt_tokens": 15,
        "completion_tokens": 6,
        "total_tokens": 21,
        "num_requests": 2,
        "cache_hit_requests": 1,
        "usage_unavailable_requests": 0,
    }


def test_qa_cache_exposes_saved_token_usage(tmp_path):
    cache = JsonlQACache(tmp_path / "qa.jsonl")
    cache.set("key", "answer", metadata={"llm_token_usage": usage(8, 2)})

    assert cache.get_entry("key")["metadata"]["llm_token_usage"] == usage(8, 2)


def test_judge_cache_marks_saved_usage_as_cache_hit(tmp_path):
    cache = JsonlJudgeCache(tmp_path / "judge.jsonl")
    cache.set(
        "key",
        {"is_correct": True},
        metadata={"llm_token_usage": usage(9, 1)},
    )

    cached = cache.get("key")

    assert cached["llm_token_usage"] == usage(9, 1, cache_hits=1)


def test_query_embedding_timer_only_wraps_model_encoding():
    class FakeEmbeddingModel:
        def encode(self, text, **kwargs):
            assert text == "query: question"
            return np.asarray([1.0, 0.0], dtype=np.float32)

    timing = {}
    scores = score_subquestion_sentences(
        "question",
        np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
        FakeEmbeddingModel(),
        query_instruction="query: ",
        timing=timing,
    )

    assert scores.tolist() == [1.0, 0.0]
    assert timing["question_query_embeddings_time_sec"] >= 0.0


def test_collect_retrieval_query_timings_builds_serial_and_average_summary():
    results = [
        {"sample_index": 0, "id": "q0", "_grouping_time_sec": 0.1},
        {"sample_index": 1, "id": "q1", "_grouping_time_sec": 0.3},
    ]

    records, summary = collect_retrieval_query_timings(results)

    assert records == [
        {"sample_index": 0, "id": "q0", "grouping_time_sec": 0.1},
        {"sample_index": 1, "id": "q1", "grouping_time_sec": 0.3},
    ]
    assert summary == {
        "count": 2,
        "avg_retrieval_time_sec": 0.2,
        "min_retrieval_time_sec": 0.1,
        "max_retrieval_time_sec": 0.3,
        "total_retrieval_time_sec": 0.4,
    }
    assert all("_grouping_time_sec" not in result for result in results)


def test_collect_retrieval_query_timings_builds_full_latency_summary():
    query_timings = initialize_retrieval_query_timings(
        [
            {"sample_index": 0, "id": "q0"},
            {"sample_index": 1, "id": "q1"},
        ]
    )
    query_timings[0].update(
        {
            "question_decomposition_time_sec": 0.1,
            "question_retrieval_search_time_sec": 0.2,
            "question_retrieval_payloads_time_sec": 0.1,
        }
    )
    query_timings[1].update(
        {
            "question_decomposition_time_sec": 0.2,
            "question_retrieval_search_time_sec": 0.3,
            "question_retrieval_payloads_time_sec": 0.1,
        }
    )
    add_batch_retrieval_query_timing(
        query_timings,
        [
            {"question_index": 0},
            {"question_index": 0},
            {"question_index": 1},
        ],
        "question_query_embeddings_time_sec",
        0.4,
    )
    results = [
        {"sample_index": 0, "id": "q0", "_grouping_time_sec": 0.2},
        {"sample_index": 1, "id": "q1", "_grouping_time_sec": 0.5},
    ]

    records, summary = collect_retrieval_query_timings(results, query_timings)

    assert records[0] == {
        "sample_index": 0,
        "id": "q0",
        "grouping_time_sec": 0.2,
        "decomposition_time_sec": 0.1,
        "query_embeddings_time_sec": 0.4,
        "retrieval_search_time_sec": 0.2,
        "retrieval_payloads_time_sec": 0.1,
        "latency_sec": 1.0,
    }
    assert records[1]["latency_sec"] == 1.5
    assert summary["latency"] == {
        "count": 2,
        "mean_latency_sec": 1.25,
        "p50_latency_sec": 1.25,
        "p95_latency_sec": 1.475,
        "min_latency_sec": 1.0,
        "max_latency_sec": 1.5,
    }


def test_batch_query_timing_merges_overlapping_parallel_intervals():
    query_timings = initialize_retrieval_query_timings(
        [{"sample_index": 0, "id": "q0"}]
    )
    jobs = [{"question_index": 0}, {"question_index": 0}]

    add_batch_retrieval_query_timing(
        query_timings,
        jobs,
        "question_retrieval_search_time_sec",
        (10.0, 11.0),
    )
    add_batch_retrieval_query_timing(
        query_timings,
        jobs,
        "question_retrieval_search_time_sec",
        (10.5, 12.0),
    )

    assert query_timings[0]["question_retrieval_search_time_sec"] == 2.0


def test_workflow_metrics_match_requested_stage_and_token_layout():
    retrieval_output = {
        "timing": {
            "preprocess_time_sec": 3.5,
            "preprocess": {
                "Spacy_time_sec": 1.0,
                "expansion_time_sec": 2.0,
                "retrieval_setup_time_sec": 0.5,
            },
            "retrieval": {
                "question_decomposition_time_sec": 3.0,
                "question_query_embeddings_time_sec": 1.5,
                "question_retrieval_search_time_sec": 1.0,
                "question_retrieval_payloads_time_sec": 1.0,
                "question_grouping_time_sec": 4.0,
            },
            "retrieval_query_timing_summary": {
                "count": 2,
                "avg_retrieval_time_sec": 3.5,
                "min_retrieval_time_sec": 3.0,
                "max_retrieval_time_sec": 4.0,
                "total_retrieval_time_sec": 7.0,
                "latency": {
                    "count": 2,
                    "mean_latency_sec": 4.5,
                    "p50_latency_sec": 4.5,
                    "p95_latency_sec": 5.4,
                    "min_latency_sec": 3.5,
                    "max_latency_sec": 5.5,
                },
            },
            "retrieval_latency_summary": {
                "count": 2,
                "mean_latency_sec": 4.5,
                "p50_latency_sec": 4.5,
                "p95_latency_sec": 5.4,
                "min_latency_sec": 3.5,
                "max_latency_sec": 5.5,
            },
        },
        "token_usage": {"question_decomposition": usage(100, 20)},
        "retrieval_query_times": [
            {"sample_index": 0, "id": "q0", "latency_sec": 3.5},
            {"sample_index": 1, "id": "q1", "latency_sec": 5.5},
        ],
    }
    qa_output = {
        "timing": {"qa_time_sec": 5.0},
        "token_usage": usage(200, 30),
    }
    eval_output = {
        "timing": {"llm_eval_time_sec": 6.0},
        "token_usage": usage(50, 10),
    }
    config = {
        "retrieval": {
            "dataset_name": "sample",
            "output_path": "outputs/sample_entity_sets.json",
        }
    }

    metrics = build_workflow_metrics(
        config,
        retrieval_output=retrieval_output,
        qa_output=qa_output,
        eval_output=eval_output,
        total_wall_time_sec=25.5,
        executed_stages=["retrieval", "qa", "llm_eval"],
    )

    assert metrics["preprocess_time_sec"] == 3.5
    assert metrics["preprocess_timing"] == {
        "Spacy_time_sec": 1.0,
        "expansion_time_sec": 2.0,
        "retrieval_setup_time_sec": 0.5,
    }
    assert metrics["retrieval_timing"] == {
        "question_decomposition_time_sec": 3.0,
        "question_query_embeddings_time_sec": 1.5,
        "question_retrieval_search_time_sec": 1.0,
        "question_retrieval_payloads_time_sec": 1.0,
        "question_grouping_time_sec": 4.0,
    }
    assert "retrieval_time_sec" not in metrics
    assert "retrieval_serial_time_sec" not in metrics
    assert "single_question_linear_retrieval_time_sec" not in metrics
    assert "avg_single_question_retrieval_time_sec" not in metrics
    assert metrics["avg_parallel_question_retrieval_time_sec"] == 5.25
    assert metrics["retrieval_latency_summary"]["mean_latency_sec"] == 4.5
    assert [
        item["latency_sec"] for item in metrics["retrieval_query_latencies"]
    ] == [3.5, 5.5]
    assert metrics["retrieval_query_timing_summary"]["count"] == 2
    assert metrics["qa_time_sec"] == 5.0
    assert metrics["llm_eval_time_sec"] == 6.0
    assert metrics["total_time_sec"] == 25.0
    assert metrics["total_wall_time_sec"] == 25.5
    assert metrics["token_usage"]["total"] == usage(350, 60, requests=3)
    assert default_timing_output_path(config).as_posix() == "outputs/sample_timing.json"
