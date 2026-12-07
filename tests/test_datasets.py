import json

from src.datasets import (
    DATASET_2WIKIMULTIHOPQA,
    DATASET_HOTPOTQA,
    DATASET_MEDICAL,
    DATASET_MUSIQUE,
    get_dataset_adapter,
    load_questions,
)


def write_json(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


def test_musique_adapter_loads_supporting_titles_and_aliases(tmp_path):
    dataset_path = tmp_path / "musique.json"
    write_json(
        dataset_path,
        [
            {
                "id": "q1",
                "question": "Final question?",
                "question_decomposition": [
                    {
                        "id": 10,
                        "question": "First hop?",
                        "answer": "A",
                        "paragraph_support_idx": 1,
                    }
                ],
                "paragraphs": [
                    {"idx": 0, "title": "Distractor", "is_supporting": False},
                    {"idx": 1, "title": "Gold", "is_supporting": True},
                ],
                "answer": "A",
                "answer_aliases": ["Alias A"],
            }
        ],
    )

    sample = load_questions(DATASET_MUSIQUE, dataset_path)[0]

    assert sample["id"] == "q1"
    assert sample["supporting_titles"] == ["Gold"]
    assert sample["answer_aliases"] == ["Alias A"]


def test_hotpotqa_adapter_loads_supporting_titles_and_metadata(tmp_path):
    dataset_path = tmp_path / "hotpotqa.json"
    write_json(
        dataset_path,
        [
            {
                "_id": "hotpot-1",
                "question": "Who?",
                "answer": "Alice",
                "supporting_facts": [["Doc B", 0], ["Doc A", 2], ["Doc B", 3]],
                "context": [],
                "type": "bridge",
                "level": "hard",
            }
        ],
    )

    sample = load_questions(DATASET_HOTPOTQA, dataset_path)[0]

    assert sample["id"] == "hotpot-1"
    assert sample["supporting_titles"] == ["Doc A", "Doc B"]
    assert sample["supporting_facts"] == [
        {"title": "Doc B", "sentence_index": 0},
        {"title": "Doc A", "sentence_index": 2},
        {"title": "Doc B", "sentence_index": 3},
    ]
    assert sample["metadata"] == {"type": "bridge", "level": "hard"}


def test_2wiki_adapter_loads_evidences_and_alias_name(tmp_path):
    dataset_path = tmp_path / "2wiki.json"
    write_json(
        dataset_path,
        [
            {
                "_id": "2wiki-1",
                "question": "When?",
                "answer": "1900",
                "supporting_facts": [["Entity A", 1], ["Entity B", 0]],
                "evidences": [["Entity A", "relation", "Entity B"]],
                "evidences_id": [["Q1", "P1", "Q2"]],
                "type": "compositional",
                "answer_id": None,
                "entity_ids": "Q1_Q2",
            }
        ],
    )

    sample = load_questions("2wiki", dataset_path)[0]

    assert sample["dataset_name"] == DATASET_2WIKIMULTIHOPQA
    assert sample["supporting_titles"] == ["Entity A", "Entity B"]
    assert sample["evidences"] == [["Entity A", "relation", "Entity B"]]
    assert sample["evidences_id"] == [["Q1", "P1", "Q2"]]
    assert sample["metadata"]["type"] == "compositional"


def test_medical_adapter_loads_sentence_evidence(tmp_path):
    dataset_path = tmp_path / "medical.json"
    write_json(
        dataset_path,
        [
            {
                "id": "Medical-1",
                "source": "Medical",
                "question": "What is BCC?",
                "answer": "Basal cell carcinoma is skin cancer.",
                "question_type": "Fact Retrieval",
                "evidence": ["Basal cell carcinoma is skin cancer."],
                "evidence_relations": "BCC is skin cancer",
            }
        ],
    )

    sample = load_questions(DATASET_MEDICAL, dataset_path)[0]
    adapter = get_dataset_adapter(DATASET_MEDICAL)

    assert adapter.evidence_level == "sentence"
    assert sample["supporting_titles"] == []
    assert sample["supporting_sentences"] == [
        "Basal cell carcinoma is skin cancer."
    ]
    assert sample["metadata"] == {
        "source": "Medical",
        "question_type": "Fact Retrieval",
    }
