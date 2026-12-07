"""Run the four ROPE stages described in the paper overview.

Corpus organization is prepared or loaded inside retrieval; this entry point
then executes question organization, relation-driven retrieval and controlled
assembly, followed by answer generation and evaluation. Paper correspondence:
Sec. "Method", subsection "Overview" (`sec:method-overview`).
"""

import argparse
import inspect
import json
import sys
import time
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.entity_set_retrieval import run_entity_set_retrieval
from src.qa_eval import evaluate_rag_qa_file
from src.rag_qa import run_rag_qa
from src.workflow_metrics import write_workflow_metrics


DEFAULT_CONFIG_PATH = "configs/musique_unified_core_workflow.json"


def read_config(path):
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def print_stage(name, config):
    print(f"\n=== {name} ===")
    for key in sorted(config):
        value = config[key]
        if value and key in {"api_key", "base_url"}:
            value = "[redacted]"
        print(f"{key}: {value}")


def validate_stage_config(stage_name, config, fn):
    signature = inspect.signature(fn)
    valid_keys = set(signature.parameters)
    unknown_keys = sorted(set(config) - valid_keys)
    if unknown_keys:
        valid_text = ", ".join(sorted(valid_keys))
        unknown_text = ", ".join(unknown_keys)
        raise ValueError(
            f"Unknown {stage_name} config parameter(s): {unknown_text}. "
            f"Valid parameters are: {valid_text}"
        )
    return config


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run retrieval -> RAG QA -> evaluation from a JSON config."
    )
    parser.add_argument("--config", default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--skip_retrieval", action="store_true")
    parser.add_argument("--skip_qa", action="store_true")
    parser.add_argument("--skip_eval", action="store_true")
    return parser.parse_args()


def main():
    workflow_started = time.perf_counter()
    args = parse_args()
    config = read_config(args.config)
    retrieval_output = None
    qa_output = None
    eval_output = None
    executed_stages = []

    # Paper Overview stages 1-4: corpus/question relation organization,
    # parallel relation recall, and controlled evidence assembly.
    if not args.skip_retrieval:
        retrieval_config = validate_stage_config(
            "retrieval",
            dict(config.get("retrieval", {})),
            run_entity_set_retrieval,
        )
        print_stage("retrieval", retrieval_config)
        retrieval_output = run_entity_set_retrieval(**retrieval_config)
        executed_stages.append("retrieval")
        print(f"retrieval_output_path: {retrieval_config.get('output_path')}")
        print(f"retrieval_question_count: {len(retrieval_output['results'])}")

    # Paper: "From Evidence Groups to Answer Generation".
    if not args.skip_qa:
        qa_config = validate_stage_config(
            "qa",
            dict(config.get("qa", {})),
            run_rag_qa,
        )
        print_stage("qa", qa_config)
        qa_output = run_rag_qa(**qa_config)
        executed_stages.append("qa")
        print(f"qa_output_path: {qa_config.get('output_path')}")
        print(f"qa_question_count: {len(qa_output['results'])}")

    if not args.skip_eval:
        eval_config = validate_stage_config(
            "evaluation",
            dict(config.get("evaluation", {})),
            evaluate_rag_qa_file,
        )
        print_stage("evaluation", eval_config)
        eval_output = evaluate_rag_qa_file(**eval_config)
        executed_stages.append("llm_eval")
        summary = eval_output["summary"]
        print(f"eval_output_path: {eval_config.get('output_path')}")
        print(f"count: {summary['count']}")
        print(f"exact_match: {summary['exact_match']:.4f}")
        print(f"f1: {summary['f1']:.4f}")
        print(f"contain: {summary['contain']:.4f}")
        if summary["llm_judge_accuracy"] is not None:
            print(f"llm_judge_accuracy: {summary['llm_judge_accuracy']:.4f}")
            print(f"llm_judge_count: {summary['llm_judge_count']}")
            print(f"llm_judge_failed_count: {summary['llm_judge_failed_count']}")

    timing_path, _timing = write_workflow_metrics(
        config,
        retrieval_output=retrieval_output,
        qa_output=qa_output,
        eval_output=eval_output,
        total_wall_time_sec=time.perf_counter() - workflow_started,
        executed_stages=executed_stages,
    )
    print(f"timing_output_path: {timing_path}")


if __name__ == "__main__":
    main()
