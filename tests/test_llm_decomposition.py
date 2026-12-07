import threading
import time

from src.llm_decomposition import decompose_items, normalize_decomposition


def test_normalize_decomposition_preserves_retrieval_required_false_for_aggregate():
    normalized = normalize_decomposition(
        {
            "question_decomposition": [
                {
                    "id": 1,
                    "question": "Which is earlier based on #1 and #2?",
                    "type": "aggregate",
                    "retrieval_required": False,
                }
            ]
        }
    )

    assert normalized == [
        {
            "id": 1,
            "question": "Which is earlier based on #1 and #2?",
            "type": "aggregate",
            "retrieval_required": False,
        }
    ]


def test_normalize_decomposition_defaults_missing_retrieval_required_to_true():
    normalized = normalize_decomposition(
        {"question_decomposition": [{"id": 1, "question": "#1 >> nationality"}]}
    )

    assert normalized[0]["retrieval_required"] is True
    assert "type" not in normalized[0]


def test_normalize_decomposition_treats_conflicting_false_label_as_true():
    normalized = normalize_decomposition(
        {
            "question_decomposition": [
                {
                    "id": 1,
                    "question": "When was the last time #1 beat #2?",
                    "type": "retrieve",
                    "retrieval_required": False,
                }
            ]
        }
    )

    assert normalized[0]["type"] == "retrieve"
    assert normalized[0]["retrieval_required"] is True


def test_parallel_decomposition_reuses_one_client_per_thread(monkeypatch):
    class ReusedClient:
        init_count = 0
        call_count = 0

        def __init__(self, model, enable_thinking=False):
            ReusedClient.init_count += 1

        def infer(self, messages):
            ReusedClient.call_count += 1
            time.sleep(0.02)
            return (
                '{"question_decomposition": [{"id": 1, '
                '"question": "atomic question"}]}'
            )

    monkeypatch.setattr("src.llm_decomposition.OpenAIChatLLM", ReusedClient)
    monkeypatch.setattr(
        "src.llm_decomposition._thread_local",
        threading.local(),
    )
    items = [
        {"sample_index": index, "id": f"q{index}", "question": f"question {index}"}
        for index in range(6)
    ]

    results = decompose_items(
        items,
        model="test-model",
        workers=2,
        retries=0,
        use_cache=False,
    )

    assert len(results) == 6
    assert ReusedClient.call_count == 6
    assert ReusedClient.init_count == 2
    assert all(result["_decomposition_time_sec"] >= 0.02 for result in results)


def test_parallel_decomposition_retries_only_failed_items_by_round(
    tmp_path, monkeypatch
):
    call_counts = {}

    def fake_attempt(item, *args, **kwargs):
        index = item["sample_index"]
        call_counts[index] = call_counts.get(index, 0) + 1
        if index == 1 and call_counts[index] == 1:
            raise RuntimeError("temporary failure")
        return {
            "sample_index": index,
            "id": item["id"],
            "question": item["question"],
            "question_decomposition": [
                {"id": 1, "question": f"atomic {index}", "retrieval_required": True}
            ],
            "raw_response": "{}",
            "llm_token_usage": {
                "prompt_tokens": 10,
                "completion_tokens": 2,
                "total_tokens": 12,
                "num_requests": 1,
            },
        }

    monkeypatch.setattr(
        "src.llm_decomposition.decompose_item_with_thread_client",
        fake_attempt,
    )
    monkeypatch.setattr(
        "src.llm_decomposition._decomposition_retry_sleep_seconds",
        lambda _round: 0.0,
    )
    items = [
        {"sample_index": index, "id": f"q{index}", "question": f"question {index}"}
        for index in range(3)
    ]

    results = decompose_items(
        items,
        model="test-model",
        workers=2,
        retries=1,
        dataset_name="test",
        cache_dir=tmp_path,
        use_cache=True,
    )

    assert [result["id"] for result in results] == ["q0", "q1", "q2"]
    assert call_counts == {0: 1, 1: 2, 2: 1}
    progress_path = next(tmp_path.glob("test/question_decompositions/*/progress.jsonl"))
    assert len(progress_path.read_text(encoding="utf-8").splitlines()) == 3
