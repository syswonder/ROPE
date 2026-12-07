# ROPE

This repository contains the implementation and experiment workflow for ROPE. The workflow runs relation-aware retrieval, RAG answer generation, and LLM-based evaluation on HotpotQA, 2WikiMultiHopQA, and MuSiQue.

## Environment

The reference environment uses Ubuntu 22.04 LTS, Python 3.9.25, and two CUDA GPUs with 11 GB of memory each.

Create the environment from the project root:

```bash
conda create -n rope python=3.9.25 -y
conda activate rope
pip install -r requirements.txt
```

The workflow uses `Qwen/Qwen3-Embedding-0.6B` with local-only loading. Download it to the Hugging Face cache once before running:

```bash
python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('Qwen/Qwen3-Embedding-0.6B')"
```

Set the API key used for question decomposition, answer generation, and LLM evaluation:

```bash
export OPENAI_API_KEY="your-api-key"
```

For an OpenAI-compatible service, also set its endpoint:

```bash
export OPENAI_BASE_URL="https://your-endpoint/v1"
```

## Datasets

The release includes the three 1,000-question experiment subsets and their corresponding corpora. The corpus files contain passages prepared from the benchmark data. The dataset sources and licenses are listed below.

| Benchmark | Question file | Corpus file | Source and license |
| --- | --- | --- | --- |
| HotpotQA | `dataset/hotpotqa.json` | `dataset/hotpotqa_corpus.json` | [HotpotQA project](https://hotpotqa.github.io/), [CC BY-SA 4.0](dataset/CC-BY-SA-4.0.txt) |
| 2WikiMultiHopQA | `dataset/2wikimultihopqa.json` | `dataset/2wikimultihopqa_corpus.json` | [2WikiMultiHopQA project](https://github.com/Alab-NII/2wikimultihop), [Apache 2.0](LICENSE) |
| MuSiQue | `dataset/musique.json` | `dataset/musique_corpus.json` | [MuSiQue project](https://github.com/StonyBrookNLP/musique), [CC BY 4.0](dataset/CC-BY-4.0.txt) |

## Reproduce the Experiments

Run each workflow from the project root.

```bash
python scripts/run_workflow.py --config configs/hotpotqa_unified_core_workflow.json
python scripts/run_workflow.py --config configs/2wikimultihopqa_unified_core_workflow.json
python scripts/run_workflow.py --config configs/musique_unified_core_workflow.json
```

To run all three sequentially with logs and system timing, use the batch script.

```bash
bash scripts/run_unified_core_workflows.sh
```

The default configurations use two GPUs. On a single-GPU machine, change `embedding_device`, `prebuild_devices`, `question_retrieval_search_device`, and `entity_expansion_devices` in the selected config to `["cuda:0"]`.

The workflow creates `cache/` for intermediate data and writes retrieval results, generated answers, evaluation results, and timing metrics to `outputs/`. To reuse an existing stage output, pass `--skip_retrieval`, `--skip_qa`, or `--skip_eval` as needed.

Run the unit tests with `python -m pytest tests/ -q`.
