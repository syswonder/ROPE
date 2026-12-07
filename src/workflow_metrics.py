from pathlib import Path

from src.passage_rewriter import write_json
from src.run_metrics import add_token_usage, empty_token_usage, round_seconds


PREPROCESS_TIMING_KEYS = (
    "Spacy_time_sec",
    "expansion_time_sec",
    "retrieval_setup_time_sec",
)
RETRIEVAL_TIMING_KEYS = (
    "question_decomposition_time_sec",
    "question_query_embeddings_time_sec",
    "question_retrieval_search_time_sec",
    "question_retrieval_payloads_time_sec",
)


def _stage_timing(output, key):
    if not isinstance(output, dict):
        return 0.0
    return float(output.get("timing", {}).get(key, 0.0) or 0.0)


def _stage_token_usage(output, key=None):
    if not isinstance(output, dict):
        return empty_token_usage()
    usage = output.get("token_usage", {})
    if key is not None:
        usage = usage.get(key, {})
    return add_token_usage(usage)


def default_timing_output_path(config):
    configured = config.get("timing_output_path")
    if configured:
        return Path(configured)
    retrieval = config.get("retrieval", {})
    dataset = retrieval.get("dataset_name", "workflow")
    output_path = retrieval.get("output_path")
    output_dir = Path(output_path).parent if output_path else Path("outputs")
    return output_dir / f"{dataset}_timing.json"


def build_workflow_metrics(
    config,
    retrieval_output=None,
    qa_output=None,
    eval_output=None,
    total_wall_time_sec=0.0,
    executed_stages=None,
):
    retrieval_timing = (
        retrieval_output.get("timing", {}) if isinstance(retrieval_output, dict) else {}
    )
    preprocess_timing = retrieval_timing.get("preprocess", {})
    preprocess = {
        key: round_seconds(preprocess_timing.get(key, 0.0))
        for key in PREPROCESS_TIMING_KEYS
    }
    retrieval_breakdown = retrieval_timing.get("retrieval", {})
    retrieval = {
        key: round_seconds(
            retrieval_breakdown.get(key, preprocess_timing.get(key, 0.0))
        )
        for key in RETRIEVAL_TIMING_KEYS
    }
    grouping_time = float(
        retrieval_breakdown.get(
            "question_grouping_time_sec",
            retrieval_breakdown.get(
                "grouping_time_sec",
                retrieval_timing.get("retrieval_time_sec", 0.0),
            ),
        )
        or 0.0
    )
    retrieval["question_grouping_time_sec"] = round_seconds(grouping_time)
    query_timing_summary = dict(
        retrieval_timing.get("retrieval_query_timing_summary", {})
    )
    query_timing_summary.setdefault("count", 0)
    for key in (
        "avg_retrieval_time_sec",
        "min_retrieval_time_sec",
        "max_retrieval_time_sec",
        "total_retrieval_time_sec",
    ):
        query_timing_summary[key] = round_seconds(query_timing_summary.get(key, 0.0))
    latency_summary = dict(
        retrieval_timing.get(
            "retrieval_latency_summary",
            query_timing_summary.get("latency", {}),
        )
    )
    if latency_summary:
        latency_summary["count"] = int(latency_summary.get("count", 0) or 0)
        for key in (
            "mean_latency_sec",
            "p50_latency_sec",
            "p95_latency_sec",
            "min_latency_sec",
            "max_latency_sec",
        ):
            latency_summary[key] = round_seconds(latency_summary.get(key, 0.0))
    query_latency_records = (
        list(retrieval_output.get("retrieval_query_times", []))
        if isinstance(retrieval_output, dict)
        else []
    )
    preprocess_time = sum(preprocess.values())
    retrieval_time = sum(retrieval.values())
    question_count = int(query_timing_summary["count"] or 0)
    avg_parallel_question_retrieval_time = (
        retrieval_time / question_count if question_count else 0.0
    )
    qa_time = _stage_timing(qa_output, "qa_time_sec")
    llm_eval_time = _stage_timing(eval_output, "llm_eval_time_sec")

    decomposition_usage = _stage_token_usage(
        retrieval_output, "question_decomposition"
    )
    qa_usage = _stage_token_usage(qa_output)
    llm_eval_usage = _stage_token_usage(eval_output)
    total_usage = add_token_usage(
        decomposition_usage,
        qa_usage,
        llm_eval_usage,
    )

    dataset = config.get("retrieval", {}).get("dataset_name")
    total_time = preprocess_time + retrieval_time + qa_time + llm_eval_time
    return {
        "dataset": dataset,
        "executed_stages": list(executed_stages or []),
        "preprocess_time_sec": round_seconds(preprocess_time),
        "preprocess_timing": preprocess,
        "avg_parallel_question_retrieval_time_sec": round_seconds(
            avg_parallel_question_retrieval_time
        ),
        "retrieval_latency_summary": latency_summary,
        "retrieval_query_latencies": query_latency_records,
        "retrieval_query_timing_summary": query_timing_summary,
        "retrieval_timing": retrieval,
        "qa_time_sec": round_seconds(qa_time),
        "llm_eval_time_sec": round_seconds(llm_eval_time),
        "total_time_sec": round_seconds(total_time),
        "total_wall_time_sec": round_seconds(total_wall_time_sec),
        "token_usage": {
            "question_decomposition": decomposition_usage,
            "qa": qa_usage,
            "llm_eval": llm_eval_usage,
            "total": total_usage,
            "note": {
                "token_scope": (
                    "Token counts come from LLM response usage metadata. New cache "
                    "entries preserve logical token counts; old entries without usage "
                    "are counted in usage_unavailable_requests."
                )
            },
        },
        "timing_note": (
            "All values are wall-clock seconds. preprocess_time_sec is the sum of "
            "preprocess_timing. retrieval_setup_time_sec covers dataset, "
            "model/cache, entity, and title-index setup not included in SpaCy or expansion. "
            "question_retrieval_search_time_sec covers similarity search, device transfer, "
            "and multi-process result transport. question_retrieval_payloads_time_sec covers "
            "retrieval job construction, candidate materialization, and title-based "
            "postprocessing. question_grouping_time_sec is parallel grouping wall time. "
            "avg_parallel_question_retrieval_time_sec is the sum of retrieval_timing "
            "divided by the number of questions. retrieval_latency_summary is computed "
            "from per-question decomposition, containing-batch query encoding/search, "
            "candidate materialization, and evidence assembly durations; a parallel "
            "batch is charged once to each represented question, and overlapping batch "
            "intervals are counted by their wall-clock union."
        ),
    }


def write_workflow_metrics(config, **kwargs):
    output_path = default_timing_output_path(config)
    metrics = build_workflow_metrics(config, **kwargs)
    write_json(output_path, metrics)
    return output_path, metrics
