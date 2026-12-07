"""Load the raw release corpus and describe its preprocessing cache."""

from src.passage_rewriter import REWRITE_NONE


CORPUS_TRANSFORM_MODES = {REWRITE_NONE}


def resolve_corpus_transform_mode(corpus_transform_mode=None):
    mode = REWRITE_NONE if corpus_transform_mode is None else corpus_transform_mode
    if mode not in CORPUS_TRANSFORM_MODES:
        raise ValueError(
            "corpus_transform_mode must be one of "
            f"{sorted(CORPUS_TRANSFORM_MODES)}, got {mode!r}"
        )
    return mode


def load_or_transform_corpus(
    dataset_name,
    dataset_dir="dataset",
    corpus_path=None,
    corpus_transform_mode=None,
    corpus_tag_override=None,
):
    from src.preprocess_graph import load_corpus

    mode = resolve_corpus_transform_mode(corpus_transform_mode)
    passages = load_corpus(dataset_name, dataset_dir, corpus_path=corpus_path)
    corpus_tag = corpus_tag_override or "raw"
    return {
        "passages": passages,
        "source_passages": passages,
        "corpus_tag": corpus_tag,
        "metadata": {
            "rewrite_mode": mode,
            "rewrite_tag": "raw",
            "corpus_transform_mode": mode,
            "corpus_transform_tag": corpus_tag,
        },
    }
