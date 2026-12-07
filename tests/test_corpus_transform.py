from src.corpus_transform import load_or_transform_corpus
from src.preprocess_graph import write_json


def test_transform_none_returns_raw_corpus(tmp_path):
    dataset_dir = tmp_path / "dataset"
    dataset_dir.mkdir()
    write_json(
        dataset_dir / "medical_corpus.json",
        [{"passage_id": "p0", "title": "T", "text": "Raw text."}],
    )

    result = load_or_transform_corpus(
        dataset_name="medical",
        dataset_dir=dataset_dir,
        corpus_transform_mode="none",
    )

    assert result["corpus_tag"] == "raw"
    assert result["passages"][0]["text"] == "Raw text."
    assert result["source_passages"] is result["passages"]
    assert result["metadata"] == {
        "rewrite_mode": "none",
        "rewrite_tag": "raw",
        "corpus_transform_mode": "none",
        "corpus_transform_tag": "raw",
    }

    tagged = load_or_transform_corpus(
        dataset_name="medical",
        dataset_dir=dataset_dir,
        corpus_tag_override="custom",
    )
    assert tagged["passages"] == result["passages"]
    assert tagged["corpus_tag"] == "custom"
    assert tagged["metadata"] == {
        **result["metadata"],
        "corpus_transform_tag": "custom",
    }
