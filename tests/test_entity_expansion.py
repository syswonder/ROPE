import numpy as np

from src.entity_expansion import (
    build_candidate_features,
    build_candidate_token_index,
    candidate_overlaps_mention_core,
    expand_sentence_entities_with_model,
    is_more_specific_candidate,
    mention_context_text,
    mention_candidate_entities,
)


class FakeEmbeddingModel:
    def encode(self, texts, normalize_embeddings=True, batch_size=32, show_progress_bar=False):
        vectors = []
        for text in texts:
            lower = text.lower()
            if "james watt" in lower:
                vector = np.array([1.0, 0.0, 0.0])
            elif "watt" in lower:
                vector = np.array([0.9, 0.1, 0.0])
            elif "university of glasgow" in lower:
                vector = np.array([0.0, 1.0, 0.0])
            else:
                vector = np.array([0.0, 0.0, 1.0])
            if normalize_embeddings:
                norm = np.linalg.norm(vector)
                if norm:
                    vector = vector / norm
            vectors.append(vector)
        return np.vstack(vectors)


def test_candidate_overlaps_mention_core_accepts_shared_core_tokens():
    assert candidate_overlaps_mention_core("Watt", "James Watt")
    assert candidate_overlaps_mention_core("U. S. Navy", "United States Navy")
    assert candidate_overlaps_mention_core("Adelphia", "Adelphia Communications Corporation")
    assert not candidate_overlaps_mention_core("Adelphia", "Philadelphia")
    assert not candidate_overlaps_mention_core("U. S.", "United States")


def test_mention_context_omits_synthetic_title():
    text = mention_context_text(
        {
            "text": "Basal cell carcinoma is common.",
            "passage_title": "Medical passage 0",
            "title_is_synthetic": True,
        },
        "BCC",
    )

    assert "Passage title:" not in text


def test_is_more_specific_candidate_allows_equal_length_name_variant():
    assert is_more_specific_candidate("Watt", "James Watt")
    assert is_more_specific_candidate("Alex Cox", "Alexander B. H. Cox")
    assert not is_more_specific_candidate("Alex Cox", "Brian Cox")
    assert not is_more_specific_candidate("Watt", "watt")
    assert not is_more_specific_candidate("Adelphia", "Philadelphia")


def test_mention_candidate_entities_reuses_candidate_features():
    candidates = [
        "United States Navy",
        "Adelphia Communications Corporation",
        "Philadelphia",
    ]
    candidate_features = build_candidate_features(candidates)
    token_index = build_candidate_token_index(candidate_features)

    assert mention_candidate_entities(
        "Adelphia",
        token_index,
        candidate_features,
    ) == ["Adelphia Communications Corporation"]
    assert mention_candidate_entities(
        "U. S.",
        token_index,
        candidate_features,
    ) == []


def test_mention_candidate_entities_filters_by_acronym_initials():
    candidates = [
        "Royal Navy",
        "United States Navy",
        "US Navy",
        "United States Department of the Navy",
    ]
    candidate_features = build_candidate_features(candidates)
    token_index = build_candidate_token_index(candidate_features)

    assert mention_candidate_entities(
        "U.S. Navy",
        token_index,
        candidate_features,
    ) == [
        "US Navy",
        "United States Department of the Navy",
        "United States Navy",
    ]


def test_expand_sentence_entities_adds_high_confidence_more_specific_entity():
    sentence_records = [
        {
            "sentence_id": "0:0",
            "passage_id": "0",
            "passage_title": "James Watt",
            "sentence_index": 0,
            "text": "Watt became interested in steam engines.",
            "entities": ["Watt", "University of Glasgow"],
        },
        {
            "sentence_id": "0:1",
            "passage_id": "0",
            "passage_title": "James Watt",
            "sentence_index": 1,
            "text": "James Watt later improved the steam engine.",
            "entities": ["James Watt"],
        }
    ]
    passages = [
        {
            "passage_id": "0",
            "title": "James Watt",
            "text": "Watt became interested in steam engines.",
        }
    ]

    expand_sentence_entities_with_model(
        sentence_records,
        model=FakeEmbeddingModel(),
        passages=passages,
        threshold=0.7,
        margin=0.01,
    )

    assert sentence_records[0]["expanded_entities"] == [
        "Watt",
        "University of Glasgow",
        "James Watt",
    ]
    assert sentence_records[0]["entity_expansions"][0]["mention"] == "Watt"
    assert sentence_records[0]["entity_expansions"][0]["expanded"] == "James Watt"


def test_expand_sentence_entities_uses_corpus_global_candidates():
    sentence_records = [
        {
            "sentence_id": "0:0",
            "passage_id": "0",
            "passage_title": "Navy",
            "sentence_index": 0,
            "text": "The U. S. Navy operated there.",
            "entities": ["U. S. Navy"],
        },
        {
            "sentence_id": "1:0",
            "passage_id": "1",
            "passage_title": "United States Navy",
            "sentence_index": 0,
            "text": "The United States Navy was founded earlier.",
            "entities": ["United States Navy"],
        },
    ]

    expand_sentence_entities_with_model(
        sentence_records,
        model=FakeEmbeddingModel(),
        threshold=0.0,
        margin=0.0,
    )

    assert sentence_records[0]["expanded_entities"] == [
        "U. S. Navy",
        "United States Navy",
    ]
    assert sentence_records[0]["entity_expansions"][0]["expanded"] == (
        "United States Navy"
    )
