import copy
import json

from src.rag_qa import (
    JsonlQACache,
    _run_rag_qa_rounds,
    answer_result_with_llm,
    build_qa_cache_lookup,
    build_evidence_groups,
    build_qa_messages,
    evidence_stats,
    format_evidence_for_prompt,
    parse_answer,
    run_rag_qa,
)


class FakeLLM:
    def __init__(self, answer="fake answer"):
        self.answer = answer
        self.messages = None

    def infer(self, messages):
        self.messages = messages
        return self.answer


class CountingLLM(FakeLLM):
    def __init__(self, answer="fake answer"):
        super().__init__(answer=answer)
        self.call_count = 0

    def infer(self, messages):
        self.call_count += 1
        return super().infer(messages)


def sample_result():
    return {
        "sample_index": 0,
        "id": "q1",
        "question": "Where was Alice born?",
        "answer": "Paris",
        "subquestions": [
            {"subquestion": "Who is Alice?"},
            {"subquestion": "Where was she born?"},
        ],
        "top_entity_groups": [
            {
                "rank": 1,
                "titles": ["Alice"],
                "entity_count": 2,
                "activated_sentence_count": 2,
                "sentences": [
                    {
                        "sentence_id": "0:0",
                        "passage_id": "0",
                        "passage_title": "Alice",
                        "sentence_index": 0,
                        "text": "Alice is a composer.",
                    },
                    {
                        "sentence_id": "0:1",
                        "passage_id": "0",
                        "passage_title": "Alice",
                        "sentence_index": 1,
                        "text": "Alice was born in Paris.",
                    },
                ],
            },
            {
                "rank": 2,
                "titles": ["Paris"],
                "entity_count": 1,
                "activated_sentence_count": 1,
                "sentences": [
                    {
                        "sentence_id": "1:0",
                        "passage_id": "1",
                        "passage_title": "Paris",
                        "sentence_index": 0,
                        "text": "Paris is in France.",
                    }
                ],
            },
        ],
    }


def test_build_evidence_groups_respects_group_and_sentence_limits():
    evidence_groups = build_evidence_groups(
        sample_result(),
        top_n_groups=1,
        max_sentences_per_group=1,
    )

    assert len(evidence_groups) == 1
    assert evidence_groups[0]["rank"] == 1
    assert len(evidence_groups[0]["sentences"]) == 1
    assert evidence_groups[0]["sentences"][0]["text"] == "Alice is a composer."


def test_build_evidence_groups_uses_all_group_sentences_for_minus_one_limit():
    evidence_groups = build_evidence_groups(
        sample_result(),
        top_n_groups=1,
        max_sentences_per_group=-1,
    )

    assert len(evidence_groups) == 1
    assert [
        sentence["text"]
        for sentence in evidence_groups[0]["sentences"]
    ] == [
        "Alice is a composer.",
        "Alice was born in Paris.",
    ]


def test_build_evidence_groups_respects_total_sentence_limit():
    evidence_groups = build_evidence_groups(
        sample_result(),
        top_n_groups=2,
        max_sentences_per_group=2,
        max_total_sentences=2,
    )

    assert len(evidence_groups) == 1
    assert len(evidence_groups[0]["sentences"]) == 2


def test_evidence_stats_counts_groups_sentences_passages_and_titles():
    evidence_groups = build_evidence_groups(sample_result(), top_n_groups=2)

    stats = evidence_stats(evidence_groups)

    assert stats["group_count"] == 2
    assert stats["sentence_count"] == 3
    assert stats["passage_count"] == 2
    assert stats["title_count"] == 2
    assert stats["passage_ids"] == ["0", "1"]
    assert stats["titles"] == ["Alice", "Paris"]


def test_format_evidence_for_prompt_keeps_group_titles_and_sentences():
    evidence = build_evidence_groups(sample_result(), top_n_groups=2)

    prompt_evidence = format_evidence_for_prompt(evidence)

    assert "[Group 1]" in prompt_evidence
    assert "Titles: Alice" in prompt_evidence
    assert "(Alice) Alice was born in Paris." in prompt_evidence
    assert "[Group 2]" in prompt_evidence


def test_build_qa_messages_includes_question_decomposition_and_evidence():
    evidence = build_evidence_groups(sample_result(), top_n_groups=1)

    messages = build_qa_messages(sample_result(), evidence)

    assert messages[0]["role"] == "system"
    assert messages[-1]["role"] == "user"
    assert "Where was Alice born?" in messages[-1]["content"]
    assert "1. Who is Alice?" in messages[-1]["content"]
    assert "Alice was born in Paris." in messages[-1]["content"]
    assert messages[-1]["content"].endswith("Thought: ")


def test_parse_answer_extracts_answer_marker():
    assert parse_answer("Thought: Alice was born in Paris.\nAnswer: Paris.") == "Paris."
    assert parse_answer("Paris") == "Paris"


def test_answer_result_with_llm_outputs_prediction_and_used_group_summary():
    llm = FakeLLM(answer="Thought: The evidence says Paris.\nAnswer: Paris")
    result = sample_result()
    result["answer_aliases"] = ["City of Paris", "Paris"]

    output = answer_result_with_llm(
        result,
        llm,
        top_n_groups=1,
        max_sentences_per_group=2,
        save_prompts=True,
    )

    assert output["id"] == "q1"
    assert output["gold_answer"] == "Paris"
    assert output["answer_aliases"] == ["City of Paris", "Paris"]
    assert output["gold_answers"] == ["Paris", "City of Paris"]
    assert output["predicted_answer"] == "Paris"
    assert output["raw_response"] == "Thought: The evidence says Paris.\nAnswer: Paris"
    assert output["used_groups"] == [
        {
            "rank": 1,
            "titles": ["Alice"],
            "entity_count": 2,
            "activated_sentence_count": 2,
            "selected_sentence_count": 2,
        }
    ]
    assert output["evidence_stats"] == {
        "group_count": 1,
        "sentence_count": 2,
        "passage_count": 1,
        "title_count": 1,
        "passage_ids": ["0"],
        "titles": ["Alice"],
    }
    assert output["messages"] == llm.messages
    assert "evidence_groups" in output


def test_answer_result_with_llm_reuses_qa_cache(tmp_path):
    cache = JsonlQACache(tmp_path / "qa_cache.jsonl")
    llm = CountingLLM(answer="Thought: Cached.\nAnswer: Paris")

    first = answer_result_with_llm(
        sample_result(),
        llm,
        model_name="test-model",
        qa_cache=cache,
        top_n_groups=1,
        max_sentences_per_group=2,
    )
    second = answer_result_with_llm(
        sample_result(),
        llm,
        model_name="test-model",
        qa_cache=cache,
        top_n_groups=1,
        max_sentences_per_group=2,
    )

    assert llm.call_count == 1
    assert first["qa_cache_hit"] is False
    assert second["qa_cache_hit"] is True
    assert second["predicted_answer"] == "Paris"
    assert first["qa_cache_key"] == second["qa_cache_key"]


def test_answer_result_with_llm_cache_key_changes_with_prompt(tmp_path):
    cache = JsonlQACache(tmp_path / "qa_cache.jsonl")
    llm = CountingLLM(answer="Thought: Cached.\nAnswer: Paris")

    answer_result_with_llm(
        sample_result(),
        llm,
        model_name="test-model",
        qa_cache=cache,
        top_n_groups=1,
        max_sentences_per_group=1,
    )
    answer_result_with_llm(
        sample_result(),
        llm,
        model_name="test-model",
        qa_cache=cache,
        top_n_groups=1,
        max_sentences_per_group=2,
    )

    assert llm.call_count == 2


def test_run_rag_qa_prefilters_qa_cache_hits(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    cache = JsonlQACache(tmp_path / "qa_cache.jsonl")
    cached_result = sample_result()
    cached_result["sample_index"] = 0
    cached_result["id"] = "q0"
    missed_result = copy.deepcopy(sample_result())
    missed_result["sample_index"] = 1
    missed_result["id"] = "q1"
    missed_result["question"] = "Which city is Alice from?"

    cache_key, _, _ = build_qa_cache_lookup(
        cached_result,
        "test-model",
        top_n_groups=1,
        max_sentences_per_group=2,
        max_total_sentences=None,
        system_prompt="system",
        enable_thinking=False,
        base_url=None,
    )
    cache.set(cache_key, "Thought: Cached.\nAnswer: Paris")

    retrieval_path = tmp_path / "retrieval.json"
    output_path = tmp_path / "qa.json"
    retrieval_path.write_text(
        json.dumps({"config": {}, "results": [cached_result, missed_result]}),
        encoding="utf-8",
    )

    def fake_rounds(results, *args, **kwargs):
        assert [result["id"] for result in results] == ["q1"]
        return [
            {
                "sample_index": 1,
                "id": "q1",
                "question": "Where was Alice born?",
                "gold_answer": "Paris",
                "predicted_answer": "Paris",
                "raw_response": "Thought: Fresh.\nAnswer: Paris",
                "qa_cache_hit": False,
                "qa_cache_key": None,
                "used_groups": [],
                "evidence_stats": {},
            }
        ]

    monkeypatch.setattr("src.rag_qa._run_rag_qa_rounds", fake_rounds)

    output = run_rag_qa(
        retrieval_path,
        output_path,
        model_name="test-model",
        top_n_groups=1,
        max_sentences_per_group=2,
        max_total_sentences=None,
        workers=2,
        save_prompts=False,
        system_prompt="system",
        enable_thinking=False,
        retries=1,
        retry_sleep=0.0,
        retry_sleep_max=0.0,
        qa_cache_path=tmp_path / "qa_cache.jsonl",
    )

    assert "QA cache hits: 1" in capsys.readouterr().out
    assert [item["id"] for item in output["results"]] == ["q0", "q1"]
    assert output["results"][0]["qa_cache_hit"] is True
    assert output["results"][0]["predicted_answer"] == "Paris"
    assert output["results"][1]["qa_cache_hit"] is False


def test_run_rag_qa_rounds_requeues_failed_items(monkeypatch):
    call_counts = {}

    def fake_attempt(result, *args, **kwargs):
        index = result["sample_index"]
        call_counts[index] = call_counts.get(index, 0) + 1
        if index == 1 and call_counts[index] == 1:
            raise RuntimeError("temporary connection failure")
        return {
            "sample_index": index,
            "id": result["id"],
            "predicted_answer": f"answer-{index}",
        }

    monkeypatch.setattr("src.rag_qa._run_one_qa_attempt", fake_attempt)
    results = [
        {"sample_index": 0, "id": "q0"},
        {"sample_index": 1, "id": "q1"},
        {"sample_index": 2, "id": "q2"},
    ]

    output = _run_rag_qa_rounds(
        results,
        model_name="test-model",
        top_n_groups=1,
        max_sentences_per_group=1,
        max_total_sentences=None,
        workers=2,
        save_prompts=False,
        system_prompt="system",
        enable_thinking=False,
        retries=1,
        retry_sleep=0.0,
        retry_sleep_max=0.0,
        qa_cache=None,
    )

    assert [item["id"] for item in output] == ["q0", "q1", "q2"]
    assert call_counts == {0: 1, 1: 2, 2: 1}
