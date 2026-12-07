from src.qa_eval import (
    JsonlJudgeCache,
    _run_llm_judge_rounds,
    build_llm_judge_prompt,
    contain_score,
    evaluate_rag_qa_file,
    evaluate_basic_result,
    exact_match_score,
    f1_score,
    get_gold_answers,
    judge_with_llm,
    normalize_answer,
)


class CountingJudgeLLM:
    call_count = 0

    def __init__(self, *args, **kwargs):
        pass

    def infer(self, messages):
        CountingJudgeLLM.call_count += 1
        return (
            '{"is_correct": true, "matched_ground_truth": "Paris", '
            '"normalized_prediction": "Paris", "reason": "same"}'
        )


def test_normalize_answer_matches_qa_eval_conventions():
    assert normalize_answer("The, Answer!") == "answer"
    assert normalize_answer(None) == ""


def test_exact_match_score_uses_normalized_aliases():
    assert exact_match_score("The Rockland County.", ["Rockland County"]) == 1.0
    assert exact_match_score("Rockland", ["Rockland County"]) == 0.0


def test_f1_score_uses_best_alias():
    assert f1_score("Mississippi River", ["the Mississippi River Delta"]) == 0.8
    assert f1_score("Paris", ["London"]) == 0.0


def test_contain_score_uses_normalized_bidirectional_containment():
    assert contain_score("It was built in the 15th century.", ["15th century"]) == 1.0
    assert contain_score("15th century", ["built in the 15th century"]) == 1.0
    assert contain_score("Southampton.", ["Southampton, Hampshire"]) == 1.0
    assert contain_score("August 10, 1960.", ["10 August 1960"]) == 0.0


def test_get_gold_answers_supports_single_and_list_fields():
    assert get_gold_answers({"gold_answer": "Paris"}) == ["Paris"]
    assert get_gold_answers({"gold_answers": ["Paris", "City of Paris"]}) == [
        "Paris",
        "City of Paris",
    ]
    assert get_gold_answers(
        {
            "gold_answer": "Detroit",
            "gold_answers": ["Detroit", "Motor City"],
            "answer_aliases": ["Detroit, Michigan", "Motor City"],
        }
    ) == ["Detroit", "Motor City", "Detroit, Michigan"]
    assert get_gold_answers(
        {"gold_answer": None, "answer": "Paris", "answer_aliases": ["City of Paris"]}
    ) == ["Paris", "City of Paris"]


def test_evaluate_basic_result_uses_aliases_for_bidirectional_containment():
    result = {
        "predicted_answer": "Southampton",
        "gold_answer": "City of Southampton",
        "answer_aliases": ["Southampton, Hampshire"],
    }

    evaluation = evaluate_basic_result(result)

    assert evaluation["contain"] == 1.0


def test_evaluate_basic_result_outputs_em_f1_contain():
    result = {
        "predicted_answer": "September 11, 1962",
        "gold_answer": "11 September 1962",
    }

    evaluation = evaluate_basic_result(result)

    assert evaluation["em"] == 0.0
    assert evaluation["f1"] == 1.0
    assert evaluation["contain"] == 0.0


def test_build_llm_judge_prompt_requests_json_schema():
    prompt = build_llm_judge_prompt(
        question="When was Alice born?",
        gold_answers=["11 September 1962"],
        predicted_answer="September 11, 1962",
    )

    assert "semantic_answer_match" in prompt
    assert "JSON only" in prompt
    assert "September 11, 1962" in prompt


def test_judge_with_llm_reuses_cache(tmp_path, monkeypatch):
    CountingJudgeLLM.call_count = 0
    monkeypatch.setattr("src.qa_eval.OpenAIJudgeLLM", CountingJudgeLLM)
    cache = JsonlJudgeCache(tmp_path / "judge_cache.jsonl")

    first = judge_with_llm(
        "Where was Alice born?",
        ["Paris"],
        "Paris",
        model_name="judge-model",
        judge_cache=cache,
    )
    second = judge_with_llm(
        "Where was Alice born?",
        ["Paris"],
        "Paris",
        model_name="judge-model",
        judge_cache=cache,
    )

    assert CountingJudgeLLM.call_count == 1
    assert first["llm_judge_cache_hit"] is False
    assert second["llm_judge_cache_hit"] is True
    assert second["is_correct"] is True
    assert first["llm_judge_cache_key"] == second["llm_judge_cache_key"]


def test_judge_with_llm_cache_key_changes_with_prompt(tmp_path, monkeypatch):
    CountingJudgeLLM.call_count = 0
    monkeypatch.setattr("src.qa_eval.OpenAIJudgeLLM", CountingJudgeLLM)
    cache = JsonlJudgeCache(tmp_path / "judge_cache.jsonl")

    judge_with_llm(
        "Where was Alice born?",
        ["Paris"],
        "Paris",
        model_name="judge-model",
        judge_cache=cache,
    )
    judge_with_llm(
        "Where was Alice born?",
        ["London"],
        "Paris",
        model_name="judge-model",
        judge_cache=cache,
    )

    assert CountingJudgeLLM.call_count == 2


def test_run_llm_judge_rounds_requeues_failed_items(tmp_path, monkeypatch):
    call_counts = {}

    def fake_judge(evaluated_results, index, *args, **kwargs):
        call_counts[index] = call_counts.get(index, 0) + 1
        if index == 1 and call_counts[index] == 1:
            return index, {
                "is_correct": False,
                "matched_ground_truth": "",
                "normalized_prediction": "",
                "reason": "judge_failed",
                "raw_output": "temporary connection failure",
                "llm_judge_cache_hit": False,
                "llm_judge_cache_key": None,
            }
        return index, {
            "is_correct": True,
            "matched_ground_truth": "Paris",
            "normalized_prediction": "Paris",
            "reason": "same",
            "raw_output": "{}",
            "llm_judge_cache_hit": False,
            "llm_judge_cache_key": None,
        }

    monkeypatch.setattr("src.qa_eval._judge_evaluated_index", fake_judge)
    evaluated_results = [
        {"id": "q0", "evaluation": {"em": 0.0, "f1": 0.0, "contain": 0.0}},
        {"id": "q1", "evaluation": {"em": 0.0, "f1": 0.0, "contain": 0.0}},
        {"id": "q2", "evaluation": {"em": 0.0, "f1": 0.0, "contain": 0.0}},
    ]
    output = {
        "config": {},
        "qa_config": {},
        "summary": {},
        "results": evaluated_results,
    }

    _run_llm_judge_rounds(
        evaluated_results,
        [0, 1, 2],
        output,
        tmp_path / "eval.json",
        llm_judge_workers=2,
        llm_judge_retries=1,
        llm_judge_sleep_seconds=0.0,
        llm_judge_sleep_seconds_max=0.0,
    )

    assert call_counts == {0: 1, 1: 2, 2: 1}
    assert [
        item["evaluation"]["llm_judge"]["reason"]
        for item in evaluated_results
    ] == ["same", "same", "same"]


def test_evaluate_uses_resolved_base_url_for_judge_rounds(tmp_path, monkeypatch):
    input_path = tmp_path / "qa.json"
    input_path.write_text(
        '{"results": [{"question": "Where?", "gold_answer": "Paris", '
        '"predicted_answer": "London"}]}',
        encoding="utf-8",
    )
    captured = {}

    def fake_rounds(*args, **kwargs):
        captured["base_url"] = kwargs["base_url"]
        args[0][0]["evaluation"]["llm_judge"] = {
            "is_correct": False,
            "reason": "different",
        }

    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://example.test/v1")
    monkeypatch.setattr("src.qa_eval._run_llm_judge_rounds", fake_rounds)

    evaluate_rag_qa_file(
        input_path=input_path,
        output_path=tmp_path / "eval.json",
        llm_judge=True,
    )

    assert captured["base_url"] == "https://example.test/v1"
