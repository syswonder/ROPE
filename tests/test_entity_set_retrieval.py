import gc

import numpy as np
import pytest

import src.entity_set_retrieval as entity_set_retrieval
from src.entity_set_retrieval import (
    UnionFind,
    apply_sentence_entity_mode,
    build_entity_title_closure_representative_records,
    build_question_entity_sets,
    build_entity_merge_budgets,
    calculate_supporting_sentence_recall,
    calculate_supporting_title_recall,
    choose_entity_for_budgeted_merge,
    collect_sentence_group_details,
    collect_sentence_group_sort_candidate,
    collect_sentence_group_summary,
    compress_large_group_by_subquestion_top_n,
    copy_title_entities_from_base_records,
    deduplicate_synthetic_sentence_records,
    build_unique_title_aliases,
    augment_question_entities_with_title_aliases,
    group_candidate_sort_key,
    inject_entity_title_closure_sentences,
    initialize_retrieval_query_timings,
    promote_selected_entity_title_closure_sentences,
    materialize_sentence_group_details,
    resolve_subquestion_top_n,
    resolve_subquestion_query_instruction,
    normalize_placeholder_query_for_embedding,
    order_group_sentences,
    resolve_sentence_records_from_cache_root,
    stable_top_n_groups,
    load_or_build_expansion_sentence_records,
    get_sentence_texts,
    sentence_entities_for_mode,
    sentence_embedding_block_path,
    sentence_text_for_embedding,
    select_top_sentences_for_output,
    prepare_question_retrieval_payload,
    prepare_question_retrieval_payloads_batched,
    merge_groups_by_question_entities,
    build_placeholder_dependency_merge_sources,
    top_n_indices_from_torch_scores,
    top_sentence_entries_for_output,
    top_n_indices,
)


class FakeEmbeddingModel:
    def __init__(self, vectors):
        self.vectors = vectors

    def encode(
        self,
        text,
        batch_size=32,
        normalize_embeddings=True,
        show_progress_bar=False,
    ):
        if isinstance(text, list):
            return np.asarray([self.vectors[item] for item in text], dtype=np.float32)
        return self.vectors[text]


def test_selected_sentence_record_delegates_static_fields_and_keeps_overrides_local():
    base_record = {
        "sentence_id": "0:0",
        "passage_id": "0",
        "passage_title": "Document",
        "sentence_index": 0,
        "text": "Evidence.",
        "entities": ["Original"],
        "title_entities": ["Document"],
        "title_is_synthetic": False,
    }
    record = entity_set_retrieval.build_selected_sentence_record(
        base_record,
        retrieval_score=0.75,
        retrieval_rank=2,
        subquestion_index=1,
    )

    assert record == {
        "sentence_id": "0:0",
        "passage_id": "0",
        "passage_title": "Document",
        "sentence_index": 0,
        "text": "Evidence.",
        "entities": ["Original"],
        "expanded_entities": [],
        "entity_expansions": [],
        "retrieval_score": 0.75,
        "retrieval_rank": 2,
        "retrieval_subquestion_indices": [1],
    }
    record["entities"] = ["Override"]
    record.setdefault("retrieval_subquestion_indices", []).append(2)

    assert record["entities"] == ["Override"]
    assert record["retrieval_subquestion_indices"] == [1, 2]
    assert base_record["entities"] == ["Original"]


def test_payload_materialization_restores_gc_after_error(monkeypatch):
    gc_was_enabled = gc.isenabled()
    gc.enable()

    def fail_materialization(*args, **kwargs):
        raise RuntimeError("materialization failed")

    monkeypatch.setattr(
        entity_set_retrieval,
        "add_retrieval_job_results_to_payload",
        fail_materialization,
    )
    try:
        with pytest.raises(RuntimeError, match="materialization failed"):
            entity_set_retrieval.materialize_retrieval_payloads_from_batch_results(
                jobs=[{"question_index": 0}],
                batch_results=[[([], [], None)]],
                payloads=[{}],
                sentence_records=[],
                query_batch_size=1,
            )
        assert gc.isenabled()
    finally:
        if not gc_was_enabled:
            gc.disable()


def test_suspend_gc_during_call_restores_gc_after_error():
    gc_was_enabled = gc.isenabled()
    gc.enable()

    @entity_set_retrieval.suspend_gc_during_call
    def fail():
        assert not gc.isenabled()
        raise RuntimeError("retrieval failed")

    try:
        with pytest.raises(RuntimeError, match="retrieval failed"):
            fail()
        assert gc.isenabled()
    finally:
        if not gc_was_enabled:
            gc.disable()


def test_order_group_sentences_round_robins_titles_by_retrieval_rank():
    sentences = [
        {"sentence_id": "a:4", "passage_title": "A", "retrieval_rank": 4},
        {"sentence_id": "b:2", "passage_title": "B", "retrieval_rank": 2},
        {"sentence_id": "a:1", "passage_title": "A", "retrieval_rank": 1},
        {"sentence_id": "c:3", "passage_title": "C", "retrieval_rank": 3},
        {"sentence_id": "b:5", "passage_title": "B", "retrieval_rank": 5},
    ]
    group = {"sentences": sentences, "titles": ["A", "B", "C"]}

    ordered = order_group_sentences(group, mode="title_round_robin")

    assert [sentence["sentence_id"] for sentence in ordered["sentences"]] == [
        "a:1",
        "b:2",
        "c:3",
        "a:4",
        "b:5",
    ]
    assert ordered["sentence_order_mode"] == "title_round_robin"
    assert group["sentences"] is sentences


def test_order_group_sentences_rejects_unknown_mode():
    with pytest.raises(ValueError, match="Unknown sentence_order_mode"):
        order_group_sentences({"sentences": []}, mode="unknown")


def test_order_group_sentences_rejects_post_retrieval_mode():
    with pytest.raises(ValueError, match="must be applied after retrieval"):
        order_group_sentences({"sentences": []}, mode="entity_bridge_packing")


def test_entity_bridge_packing_promotes_named_next_hop_title():
    sentences = [
        {
            "sentence_id": "act:0",
            "passage_id": "act",
            "passage_title": "Industry Act",
            "sentence_index": 0,
            "text": "The Industry Act was passed by Clement Attlee.",
            "entities": ["Industry Act", "Clement Attlee"],
            "retrieval_score": 0.9,
            "retrieval_rank": 1,
        },
        {
            "sentence_id": "act:1",
            "passage_id": "act",
            "passage_title": "Industry Act",
            "sentence_index": 1,
            "text": "The Act created a planning board.",
            "entities": ["Industry Act", "Planning Board"],
            "retrieval_score": 0.8,
            "retrieval_rank": 2,
        },
        {
            "sentence_id": "attlee:0",
            "passage_id": "attlee",
            "passage_title": "Clement Attlee",
            "sentence_index": 0,
            "text": "Clement Attlee served as Prime Minister from 1945 to 1951.",
            "entities": ["Clement Attlee", "Prime Minister"],
            "retrieval_score": 0.3,
            "retrieval_rank": 12,
        },
        {
            "sentence_id": "noise:0",
            "passage_id": "noise",
            "passage_title": "Other Act",
            "sentence_index": 0,
            "text": "Another industry act was debated by Parliament.",
            "entities": ["Other Act", "Parliament"],
            "retrieval_score": 0.85,
            "retrieval_rank": 3,
        },
    ]

    ordered = entity_set_retrieval.order_group_sentences_by_entity_bridge_packing(
        {"sentences": sentences},
        "When was the Industry Act passed?",
        question_entities=["Industry Act"],
    )

    assert [sentence["sentence_id"] for sentence in ordered[:2]] == [
        "act:0",
        "attlee:0",
    ]


def test_entity_bridge_packing_only_reorders_existing_group_sentences():
    selected = [
        {
            "sentence_id": "act:2",
            "passage_id": "act",
            "passage_title": "Industry Act",
            "sentence_index": 2,
            "text": "The Industry Act was passed by Clement Attlee.",
            "entities": ["Industry Act", "Clement Attlee"],
            "retrieval_score": 0.9,
            "retrieval_rank": 1,
        },
        {
            "sentence_id": "act:3",
            "passage_id": "act",
            "passage_title": "Industry Act",
            "sentence_index": 3,
            "text": "The Act created a planning board.",
            "entities": ["Industry Act", "Planning Board"],
            "retrieval_score": 0.8,
            "retrieval_rank": 2,
        },
        {
            "sentence_id": "attlee:2",
            "passage_id": "attlee",
            "passage_title": "Clement Attlee",
            "sentence_index": 2,
            "text": "Clement Attlee served as Prime Minister from 1945 to 1951.",
            "entities": ["Clement Attlee", "Prime Minister"],
            "retrieval_score": 0.3,
            "retrieval_rank": 12,
        },
    ]
    results = [
        {
            "question": "When was the Industry Act passed?",
            "question_entities": ["Industry Act"],
            "top_entity_groups": [{"sentences": selected}],
        }
    ]

    ordered = entity_set_retrieval.order_retrieval_results_sentences(
        results,
        mode="entity_bridge_packing",
    )

    group = ordered[0]["top_entity_groups"][0]
    assert {sentence["sentence_id"] for sentence in group["sentences"]} == {
        sentence["sentence_id"] for sentence in selected
    }
    assert len(group["sentences"]) == len(selected)
    assert "act:0" not in [sentence["sentence_id"] for sentence in group["sentences"]]
    assert "act:1" not in [sentence["sentence_id"] for sentence in group["sentences"]]
    assert group["sentence_order_mode"] == "entity_bridge_packing"


def test_top_n_indices_returns_scores_descending():
    scores = np.array([0.1, 0.7, 0.3, 0.9])

    assert top_n_indices(scores, 2) == [3, 1]


def test_synthetic_title_is_ignored_by_title_sentence_modes():
    record = {
        "text": "Basal cell carcinoma is common.",
        "passage_title": "Medical passage 0",
        "title_is_synthetic": True,
        "entities": ["Basal cell carcinoma"],
        "title_entities": ["Medical passage 0"],
    }

    assert sentence_text_for_embedding(record, "title_sentence") == (
        "Basal cell carcinoma is common."
    )
    assert sentence_entities_for_mode(record, "title_sentence") == [
        "Basal cell carcinoma"
    ]


def test_deduplicate_synthetic_sentence_records_preserves_real_title_duplicates():
    records = [
        {
            "sentence_id": "0:0",
            "text": "Repeated evidence.",
            "title_is_synthetic": True,
        },
        {
            "sentence_id": "1:0",
            "text": "  repeated   EVIDENCE. ",
            "title_is_synthetic": True,
        },
        {
            "sentence_id": "2:0",
            "text": "Repeated evidence.",
            "title_is_synthetic": False,
        },
        {
            "sentence_id": "3:0",
            "text": "Unique evidence.",
            "title_is_synthetic": True,
        },
    ]

    deduplicated = deduplicate_synthetic_sentence_records(records)

    assert [record["sentence_id"] for record in deduplicated] == [
        "0:0",
        "2:0",
        "3:0",
    ]


def test_calculate_supporting_sentence_recall_matches_normalized_substrings():
    group_sentences = [
        {"text": "Basal cell carcinoma is the most common type of skin cancer."},
        {"text": "Surgery is commonly used."},
    ]

    recall = calculate_supporting_sentence_recall(
        group_sentences,
        [
            "Basal cell carcinoma is the most common type of skin cancer.",
            "Radiation therapy may be used.",
        ],
    )

    assert recall["supporting_sentence_recall"] == 0.5
    assert recall["matched_supporting_sentence_count"] == 1
    assert recall["missed_supporting_sentences"] == [
        "Radiation therapy may be used."
    ]


def test_top_n_indices_from_torch_scores_returns_empty_tuple_for_zero_top_n():
    try:
        import torch
    except ImportError:
        return

    indices, values = top_n_indices_from_torch_scores(torch.tensor([0.1, 0.2]), 0)

    assert indices == []
    assert values.tolist() == []


def test_resolve_subquestion_top_n_reuses_last_configured_value():
    assert resolve_subquestion_top_n([20, 10], 0) == 20
    assert resolve_subquestion_top_n([20, 10], 1) == 10
    assert resolve_subquestion_top_n([20, 10], 3) == 10


def test_resolve_subquestion_query_instruction_uses_followup_after_first():
    assert (
        resolve_subquestion_query_instruction(
            0,
            first_subquestion_query_instruction="qa: ",
            followup_subquestion_query_instruction="evidence: ",
        )
        == "qa: "
    )
    assert (
        resolve_subquestion_query_instruction(
            1,
            first_subquestion_query_instruction="qa: ",
            followup_subquestion_query_instruction="evidence: ",
        )
        == "evidence: "
    )


def test_normalize_placeholder_query_for_embedding_preserves_relation_semantics():
    assert (
        normalize_placeholder_query_for_embedding("#1 >> date of birth")
        == "date of birth"
    )
    assert (
        normalize_placeholder_query_for_embedding("compare #1 and #2")
        == "compare #1 and #2"
    )
    assert normalize_placeholder_query_for_embedding("Film A >> director") == (
        "Film A >> director"
    )


def test_resolve_sentence_records_from_cache_root_uses_root_records_without_expansion():
    records_path = resolve_sentence_records_from_cache_root(
        "cache/musique/en_core_web_trf",
        "none",
    )

    assert str(records_path) == "cache/musique/en_core_web_trf/sentence_records.json"


def test_resolve_sentence_records_from_cache_root_uses_single_expansion(tmp_path):
    cache_root = tmp_path / "cache" / "musique" / "en_core_web_trf"
    records_path = (
        cache_root
        / "entity_expansions"
        / "Qwen__Qwen3-Embedding-0.6B_float16_d80b721622d2"
        / "sentence_records.json"
    )
    records_path.parent.mkdir(parents=True)
    records_path.write_text("[]")

    assert (
        resolve_sentence_records_from_cache_root(cache_root, "expansion") == records_path
    )


def test_load_or_build_expansion_sentence_records_builds_missing_cache(
    tmp_path,
    monkeypatch,
):
    cache_root = tmp_path / "cache" / "medical" / "en_core_sci_scibert"
    cache_root.mkdir(parents=True)
    expansion_root = cache_root / "entity_expansions" / "fake"
    records_path = expansion_root / "sentence_records.json"
    preprocessing = {
        "cache_root": str(cache_root),
        "metadata": {"corpus_tag": "raw"},
        "sentence_records": [],
    }
    calls = {}

    def fake_build_entity_expansion_cache(**kwargs):
        calls["kwargs"] = kwargs
        expansion_root.mkdir(parents=True)
        records_path.write_text('[{"sentence_id": "s0"}]', encoding="utf-8")
        return {"cache_root": str(expansion_root)}

    monkeypatch.setattr(
        entity_set_retrieval,
        "build_entity_expansion_cache",
        fake_build_entity_expansion_cache,
    )

    records, resolved_path = load_or_build_expansion_sentence_records(
        preprocessing=preprocessing,
        passages=[{"passage_id": "p0", "title": "T", "text": "Text."}],
        dataset_name="medical",
        spacy_model="en_core_sci_scibert",
        embedding_model="emb",
        threshold=0.5,
        margin=0.05,
    )

    assert records == [{"sentence_id": "s0"}]
    assert resolved_path == records_path
    assert calls["kwargs"]["corpus_tag"] == "raw"
    assert calls["kwargs"]["embedding_model"] == "emb"


def test_sentence_embedding_block_path_is_stable():
    assert (
        str(sentence_embedding_block_path("cache/root", 7))
        == "cache/root/sentence_embeddings.block_000007.npy"
    )


def test_get_sentence_texts_can_prefix_title_for_embedding():
    records = [
        {
            "passage_title": "Film A",
            "text": "It was directed by Director A.",
        }
    ]

    assert get_sentence_texts(records, sentence_text_mode="sentence") == [
        "It was directed by Director A."
    ]
    assert get_sentence_texts(records, sentence_text_mode="title_sentence") == [
        "Film A: It was directed by Director A."
    ]


def test_apply_sentence_entity_mode_adds_title_entities_without_mutating_source():
    records = [
        {
            "sentence_id": "0:0",
            "passage_title": "Film A",
            "text": "It was directed by Director A.",
            "entities": ["Director A"],
            "title_entities": ["Film A"],
        }
    ]

    updated = apply_sentence_entity_mode(records, sentence_entity_mode="title_sentence")

    assert records[0]["entities"] == ["Director A"]
    assert updated[0]["entities"] == ["Film A", "Director A"]
    assert updated[0]["sentence_entity_mode"] == "title_sentence"


def test_apply_sentence_entity_mode_falls_back_to_normalized_full_title():
    records = [
        {
            "sentence_id": "0:0",
            "passage_title": "The Leadership",
            "text": "It is a practical skill.",
            "entities": [],
            "title_entities": [],
        }
    ]

    updated = apply_sentence_entity_mode(records, sentence_entity_mode="title_sentence")

    assert updated[0]["entities"] == ["Leadership"]


def test_apply_sentence_entity_mode_can_ablate_full_title_fallback():
    records = [
        {
            "sentence_id": "0:0",
            "passage_title": "The Leadership",
            "text": "It is a practical skill.",
            "entities": [],
            "title_entities": [],
        }
    ]

    updated = apply_sentence_entity_mode(
        records,
        sentence_entity_mode="title_sentence",
        include_full_title_entity_grounding=False,
    )

    assert updated[0]["entities"] == []


def test_apply_sentence_entity_mode_completes_partial_title_entities():
    records = [
        {
            "sentence_id": "0:0",
            "passage_title": "III (Stanton Moore album)",
            "text": "It was released in 2006.",
            "entities": ["2006"],
            "title_entities": ["Stanton Moore"],
        }
    ]

    updated = apply_sentence_entity_mode(records, sentence_entity_mode="title_sentence")

    assert updated[0]["entities"] == [
        "Stanton Moore",
        "III (Stanton Moore album)",
        "2006",
    ]


def test_apply_sentence_entity_mode_can_ablate_title_ner_entities():
    records = [
        {
            "sentence_id": "0:0",
            "passage_title": "III (Stanton Moore album)",
            "text": "It was released in 2006.",
            "entities": ["2006"],
            "title_entities": ["Stanton Moore"],
        }
    ]

    updated = apply_sentence_entity_mode(
        records,
        sentence_entity_mode="title_sentence",
        include_title_ner_entity_grounding=False,
    )

    assert updated[0]["entities"] == ["III (Stanton Moore album)", "2006"]


def test_question_entities_add_unique_exact_title_aliases():
    records = [
        {"passage_title": "Colocasia"},
        {"passage_title": "III (Stanton Moore album)"},
        {"passage_title": "Mercury (planet)"},
        {"passage_title": "Mercury (element)"},
        {"passage_title": "May"},
    ]
    aliases = build_unique_title_aliases(records)

    augmented = augment_question_entities_with_title_aliases(
        [
            {
                "id": "q1",
                "question": "Did Colocasia influence III and Mercury? It may have.",
            }
        ],
        {"q1": []},
        aliases,
    )

    assert augmented["q1"] == ["Colocasia", "III (Stanton Moore album)"]


def test_raw_title_alias_survives_a_normalized_base_alias_conflict():
    aliases = build_unique_title_aliases(
        [
            {"passage_title": "A Slave of Love"},
            {"passage_title": "Slave of Love (disambiguation)"},
        ]
    )

    assert ("A Slave of Love", "Slave of Love") in aliases
    assert ("Slave of Love", "Slave of Love") not in aliases


def test_entity_title_closure_injects_rank_one_entity_into_next_layer():
    representative = {
        "sentence_id": "1:0",
        "passage_id": "1",
        "passage_title": "Director Person",
        "sentence_index": 0,
        "text": "Director Person was born in London.",
        "entities": ["Director Person", "London"],
    }
    payload = {
        "selected_by_sentence_id": {
            "0:0": {
                "sentence_id": "0:0",
                "passage_id": "0",
                "passage_title": "Film A",
                "sentence_index": 0,
                "text": "Film A was directed by Director Person.",
                "entities": ["Film A", "Director Person"],
                "retrieval_score": 0.9,
                "retrieval_rank": 1,
                "retrieval_subquestion_indices": [0],
            }
        },
        "sentence_ids_by_subquestion": [["0:0"], []],
        "subquestion_results": [
            {
                "top_n_sentences": 50,
                "top_sentences": [
                    {
                        "rank": 1,
                        "passage_title": "Film A",
                        "entities": ["Film A", "Director Person"],
                    }
                ],
            },
            {"top_n_sentences": 50, "top_sentences": []},
        ],
    }
    subquestions = [
        {"subquestion_index": 0, "question": "Film A director"},
        {"subquestion_index": 1, "question": "#1 birthplace"},
    ]

    injected = inject_entity_title_closure_sentences(
        payload,
        subquestions,
        {"Director Person": representative},
        max_sentences=2,
        source_rank_limit=1,
        min_title_words=2,
    )

    assert injected == 1
    assert payload["sentence_ids_by_subquestion"] == [["0:0"], ["1:0"]]
    selected = payload["selected_by_sentence_id"]["1:0"]
    assert selected["retrieval_rank"] == 51
    assert selected["entity_title_closure"] is True
    assert payload["subquestion_results"][1]["entity_title_closure"][0][
        "canonical_title"
    ] == "Director Person"
    metadata = payload["subquestion_results"][1]["entity_title_closure"][0]
    assert metadata["source_position"] == 0
    assert metadata["source_rank"] == 1
    assert metadata["source_title"] == "Film A"
    assert metadata["is_alias"] is False


def test_entity_title_closure_uses_only_unambiguous_base_title_aliases():
    def record(sentence_id, title):
        return {
            "sentence_id": sentence_id,
            "passage_id": sentence_id.split(":")[0],
            "passage_title": title,
            "sentence_index": 0,
            "text": f"{title} is an article.",
            "entities": [title],
        }

    records = [
        record("0:0", "Film A"),
        record("1:0", "Lit (band)"),
        record("2:0", "Mercury"),
        record("3:0", "Mercury (planet)"),
    ]
    representatives = build_entity_title_closure_representative_records(
        records,
        build_unique_title_aliases(records),
    )
    assert representatives["Lit"]["passage_title"] == "Lit (band)"
    assert representatives["Mercury"]["passage_title"] == "Mercury"

    payload = {
        "selected_by_sentence_id": {"0:0": record("0:0", "Film A")},
        "sentence_ids_by_subquestion": [["0:0"], []],
        "subquestion_results": [
            {
                "top_n_sentences": 50,
                "top_sentences": [
                    {
                        "rank": 1,
                        "passage_title": "Film A",
                        "entities": ["Film A", "Lit"],
                    }
                ],
            },
            {"top_n_sentences": 50, "top_sentences": []},
        ],
    }
    subquestions = [
        {"subquestion_index": 0, "question": "Film A band"},
        {"subquestion_index": 1, "question": "#1 hit song"},
    ]

    injected = inject_entity_title_closure_sentences(
        payload,
        subquestions,
        representatives,
        max_sentences=1,
        source_rank_limit=1,
        min_title_words=2,
    )

    assert injected == 1
    assert payload["selected_by_sentence_id"]["1:0"]["passage_title"] == "Lit (band)"
    assert payload["selected_by_sentence_id"]["1:0"]["entities"] == [
        "Lit",
        "Lit (band)",
    ]
    metadata = payload["subquestion_results"][1]["entity_title_closure"][0]
    assert metadata["canonical_title"] == "Lit (band)"
    details = collect_sentence_group_details(
        ["1:0"],
        payload["selected_by_sentence_id"],
    )
    assert details["sentences"][0]["entity_title_closure_alias"] is True


def test_entity_title_closure_preserves_exact_candidate_budget_before_aliases():
    def record(sentence_id, title):
        return {
            "sentence_id": sentence_id,
            "passage_id": sentence_id.split(":")[0],
            "passage_title": title,
            "sentence_index": 0,
            "text": f"{title} is an article.",
            "entities": [title],
        }

    records = [
        record("0:0", "Film A"),
        record("1:0", "Lit (band)"),
        record("2:0", "Director Person"),
    ]
    representatives = build_entity_title_closure_representative_records(
        records,
        build_unique_title_aliases(records),
    )
    payload = {
        "selected_by_sentence_id": {"0:0": record("0:0", "Film A")},
        "sentence_ids_by_subquestion": [["0:0"], []],
        "subquestion_results": [
            {
                "top_n_sentences": 50,
                "top_sentences": [
                    {
                        "rank": 1,
                        "passage_title": "Film A",
                        "entities": ["Film A", "Lit"],
                    },
                    {
                        "rank": 2,
                        "passage_title": "Film A",
                        "entities": ["Film A", "Director Person"],
                    },
                ],
            },
            {"top_n_sentences": 50, "top_sentences": []},
        ],
    }
    subquestions = [
        {"subquestion_index": 0, "question": "Film A director"},
        {"subquestion_index": 1, "question": "#1 work"},
    ]

    inject_entity_title_closure_sentences(
        payload,
        subquestions,
        representatives,
        max_sentences=1,
        source_rank_limit=2,
        min_title_words=2,
    )

    assert "2:0" in payload["selected_by_sentence_id"]
    assert "1:0" not in payload["selected_by_sentence_id"]


def test_entity_title_closure_promotes_an_existing_title_to_the_next_layer():
    source = {
        "sentence_id": "0:0",
        "passage_id": "0",
        "passage_title": "Film A",
        "sentence_index": 0,
        "text": "Film A was directed by Director Person.",
        "entities": ["Film A", "Director Person"],
        "retrieval_score": 0.9,
        "retrieval_rank": 1,
        "retrieval_subquestion_indices": [0],
    }
    existing_target = {
        "sentence_id": "1:0",
        "passage_id": "1",
        "passage_title": "Director Person",
        "sentence_index": 0,
        "text": "Director Person was born in London.",
        "entities": ["Director Person", "London"],
        "retrieval_score": 0.7,
        "retrieval_rank": 5,
        "retrieval_subquestion_indices": [0],
    }
    payload = {
        "selected_by_sentence_id": {
            "0:0": source,
            "1:0": existing_target,
        },
        "sentence_ids_by_subquestion": [["0:0", "1:0"], []],
        "subquestion_results": [
            {
                "top_n_sentences": 50,
                "top_sentences": [
                    {
                        "rank": 1,
                        "sentence_id": "0:0",
                        "passage_title": "Film A",
                        "entities": ["Film A", "Director Person"],
                    }
                ],
            },
            {"top_n_sentences": 50, "top_sentences": []},
        ],
    }
    subquestions = [
        {"subquestion_index": 0, "question": "Film A director"},
        {"subquestion_index": 1, "question": "#1 birthplace"},
    ]

    blocked = promote_selected_entity_title_closure_sentences(
        payload,
        subquestions,
        {"Director Person": existing_target},
        max_promotions=2,
        source_rank_limit=1,
        target_rank_limit=4,
        min_title_words=2,
    )
    assert blocked == 0
    assert payload["sentence_ids_by_subquestion"][1] == []

    promoted = promote_selected_entity_title_closure_sentences(
        payload,
        subquestions,
        {"Director Person": existing_target},
        max_promotions=2,
        source_rank_limit=1,
        target_rank_limit=5,
        min_title_words=2,
    )

    assert promoted == 1
    assert len(payload["selected_by_sentence_id"]) == 2
    assert payload["sentence_ids_by_subquestion"][1] == ["1:0"]
    assert existing_target["retrieval_subquestion_indices"] == [0, 1]
    assert existing_target["entity_title_closure_promotion"] is True
    metadata = payload["subquestion_results"][1][
        "entity_title_closure_promotions"
    ][0]
    assert metadata["canonical_title"] == "Director Person"
    assert metadata["original_rank"] == 5
    assert metadata["source_title"] == "Film A"

    promoted_again = promote_selected_entity_title_closure_sentences(
        payload,
        subquestions,
        {"Director Person": existing_target},
        max_promotions=2,
        source_rank_limit=1,
        min_title_words=2,
    )
    assert promoted_again == 0


def test_copy_title_entities_from_base_records_fills_expansion_records():
    expansion_records = [{"sentence_id": "0:0", "entities": ["Director A"]}]
    base_records = [{"sentence_id": "0:0", "title_entities": ["Film A"]}]

    updated = copy_title_entities_from_base_records(expansion_records, base_records)

    assert "title_entities" not in expansion_records[0]
    assert updated[0]["title_entities"] == ["Film A"]


def test_build_entity_merge_budgets_penalizes_frequent_entities():
    budgets = build_entity_merge_budgets(
        {
            "Rare": {"sentence_frequency": 1},
            "Medium": {"sentence_frequency": 9},
            "Common": {"sentence_frequency": 100},
        },
        base=12,
        min_budget=1,
        max_budget=12,
    )

    assert budgets["Rare"] == 12
    assert budgets["Medium"] == 4
    assert budgets["Common"] == 2


def test_choose_entity_for_budgeted_merge_prefers_rarer_shared_entity():
    entity_frequencies = {
        "Rare": {"sentence_frequency": 1},
        "Common": {"sentence_frequency": 100},
    }
    entity_merge_budget = {"Rare": 1, "Common": 1}
    entity_merge_used = {"Rare": 0, "Common": 0}

    assert (
        choose_entity_for_budgeted_merge(
            {"Rare", "Common"},
            entity_frequencies,
            entity_merge_budget,
            entity_merge_used,
        )
        == "Rare"
    )


def test_select_top_sentences_for_output_keeps_first_ten_when_supporting_included():
    top_sentences = [
        {"rank": rank, "is_subquestion_supporting_title": rank == 3}
        for rank in range(1, 13)
    ]

    selected = select_top_sentences_for_output(top_sentences)

    assert [sentence["rank"] for sentence in selected] == list(range(1, 11))


def test_select_top_sentences_for_output_appends_all_supporting_after_top_ten():
    top_sentences = [
        {"rank": rank, "is_subquestion_supporting_title": rank in {12, 14}}
        for rank in range(1, 15)
    ]

    selected = select_top_sentences_for_output(top_sentences)

    assert [sentence["rank"] for sentence in selected] == list(range(1, 11)) + [12, 14]


def test_select_top_sentences_for_output_keeps_first_ten_without_supporting_match():
    top_sentences = [
        {"rank": rank, "is_subquestion_supporting_title": False}
        for rank in range(1, 13)
    ]

    selected = select_top_sentences_for_output(top_sentences)

    assert [sentence["rank"] for sentence in selected] == list(range(1, 11))


def test_top_sentence_entries_for_output_finds_supporting_beyond_retrieval_top_n():
    sentence_records = [
        {
            "sentence_id": f"{index}:0",
            "passage_id": str(index),
            "passage_title": f"Doc {index}",
            "sentence_index": 0,
            "text": f"Sentence {index}.",
            "entities": [f"Entity {index}"],
        }
        for index in range(12)
    ]
    sentence_records.append(
        {
            "sentence_id": "12:0",
            "passage_id": "12",
            "passage_title": "Gold Doc",
            "sentence_index": 0,
            "text": "Gold sentence.",
            "entities": ["Gold"],
        }
    )
    sentence_records.append(
        {
            "sentence_id": "13:0",
            "passage_id": "13",
            "passage_title": "Gold Doc",
            "sentence_index": 1,
            "text": "Second gold sentence.",
            "entities": ["Gold", "Second"],
        }
    )
    scores = np.array(
        [
            1.0,
            0.99,
            0.98,
            0.97,
            0.96,
            0.95,
            0.94,
            0.93,
            0.92,
            0.91,
            0.9,
            0.89,
            0.5,
            0.75,
        ],
        dtype=np.float32,
    )

    selected = top_sentence_entries_for_output(
        scores,
        sentence_records,
        subquestion_supporting_title="Gold Doc",
        include_supporting_title_diagnostics=True,
    )

    assert [sentence["rank"] for sentence in selected] == list(range(1, 11)) + [13, 14]
    assert [sentence["sentence_id"] for sentence in selected[-2:]] == ["13:0", "12:0"]
    assert selected[-1]["is_subquestion_supporting_title"] is True


def test_top_sentence_entries_for_output_skips_supporting_scan_by_default():
    sentence_records = [
        {
            "sentence_id": f"{index}:0",
            "passage_id": str(index),
            "passage_title": f"Doc {index}",
            "sentence_index": 0,
            "text": f"Sentence {index}.",
            "entities": [f"Entity {index}"],
        }
        for index in range(12)
    ]
    sentence_records.append(
        {
            "sentence_id": "12:0",
            "passage_id": "12",
            "passage_title": "Gold Doc",
            "sentence_index": 0,
            "text": "Gold sentence.",
            "entities": ["Gold"],
        }
    )
    scores = np.array(
        [
            1.0,
            0.99,
            0.98,
            0.97,
            0.96,
            0.95,
            0.94,
            0.93,
            0.92,
            0.91,
            0.9,
            0.89,
            0.5,
        ],
        dtype=np.float32,
    )

    selected = top_sentence_entries_for_output(
        scores,
        sentence_records,
        subquestion_supporting_title="Gold Doc",
    )

    assert [sentence["rank"] for sentence in selected] == list(range(1, 11))
    assert all(
        sentence["passage_title"] != "Gold Doc"
        for sentence in selected
    )

    selected_with_missing_title = top_sentence_entries_for_output(
        scores,
        sentence_records,
        subquestion_supporting_title="Missing Doc",
        include_supporting_title_diagnostics=True,
    )
    assert selected_with_missing_title == [
        {**sentence, "subquestion_supporting_title": "Missing Doc"}
        for sentence in selected
    ]


def test_union_find_groups_connected_entities():
    union_find = UnionFind()
    union_find.union("Alice", "Bob")
    union_find.union("Bob", "Carol")
    union_find.add("Dave")

    groups = [set(group) for group in union_find.groups()]

    assert {"Alice", "Bob", "Carol"} in groups
    assert {"Dave"} in groups


def test_calculate_supporting_title_recall():
    recall = calculate_supporting_title_recall(
        group_titles=["Doc A", "Doc C"],
        supporting_titles=["Doc A", "Doc B"],
    )

    assert recall == {
        "supporting_title_recall": 0.5,
        "matched_supporting_titles": ["Doc A"],
        "missed_supporting_titles": ["Doc B"],
        "supporting_title_count": 2,
        "matched_supporting_title_count": 1,
    }


def test_build_question_entity_sets_outputs_top_groups():
    sentence_records = [
        {
            "sentence_id": "0:0",
            "passage_id": "0",
            "passage_title": "Doc A",
            "sentence_index": 0,
            "text": "Alice met Bob.",
            "entities": ["Alice", "Bob"],
        },
        {
            "sentence_id": "1:0",
            "passage_id": "1",
            "passage_title": "Doc B",
            "sentence_index": 0,
            "text": "Carol met Dave.",
            "entities": ["Carol", "Dave"],
        },
    ]
    sentence_embeddings = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    embedding_model = FakeEmbeddingModel({"Who met Alice?": np.array([1.0, 0.0])})
    sample = {
        "sample_index": 0,
        "id": "q0",
        "question": "Question",
        "answer": "Answer",
        "supporting_paragraphs": [{"idx": 0, "title": "Doc A"}],
        "supporting_titles": ["Doc A"],
    }
    subquestions = [
        {
            "subquestion_index": 0,
            "question": "Who met Alice?",
            "paragraph_support_idx": 0,
            "supporting_title": "Doc A",
        }
    ]

    result = build_question_entity_sets(
        sample,
        subquestions,
        sentence_records,
        sentence_embeddings,
        embedding_model,
        top_n_sentences_per_subquestion=[1],
        top_k_groups=1,
        first_subquestion_query_instruction="",
        followup_subquestion_query_instruction="",
    )

    assert result["top_entity_groups"] == [
        {
            "entities": ["Alice", "Bob"],
            "entity_count": 2,
            "activated_sentence_count": 1,
            "titles": ["Doc A"],
            "sentences": [
                {
                    "sentence_id": "0:0",
                    "passage_id": "0",
                    "passage_title": "Doc A",
                    "sentence_index": 0,
                    "text": "Alice met Bob.",
                    "entities": ["Alice", "Bob"],
                    "retrieval_score": 1.0,
                    "retrieval_rank": 1,
                    "retrieval_subquestion_indices": [0],
                }
            ],
            "avg_retrieval_score": 1.0,
            "max_retrieval_score": 1.0,
            "min_retrieval_score": 1.0,
            "covered_subquestion_count": 1,
            "layer_rank_score": 0.6309297535714575,
            "avg_layer_score": 1.0,
            "supporting_title_recall": 1.0,
            "matched_supporting_titles": ["Doc A"],
            "missed_supporting_titles": [],
            "supporting_title_count": 1,
            "matched_supporting_title_count": 1,
        }
    ]
    assert result["subquestions"][0]["supporting_title"] == "Doc A"
    assert result["subquestions"][0]["top_sentences"][0][
        "is_subquestion_supporting_title"
    ] is True


def test_merge_groups_by_question_entities_merges_question_anchor_groups():
    groups = [
        {
            "entities": ["Film A", "Director A"],
            "entity_count": 2,
            "activated_sentence_count": 1,
            "titles": ["Film A"],
            "sentences": [
                {
                    "sentence_id": "0:0",
                    "passage_id": "0",
                    "passage_title": "Film A",
                    "sentence_index": 0,
                    "text": "Film A was directed by Director A.",
                    "entities": ["Film A", "Director A"],
                    "retrieval_score": 0.9,
                    "retrieval_rank": 1,
                    "retrieval_subquestion_indices": [0],
                }
            ],
            "avg_retrieval_score": 0.9,
            "max_retrieval_score": 0.9,
            "min_retrieval_score": 0.9,
            "covered_subquestion_count": 1,
            "layer_rank_score": 1.0,
            "avg_layer_score": 0.9,
            "supporting_title_recall": 0.5,
            "matched_supporting_titles": ["Film A"],
            "missed_supporting_titles": ["Film B"],
            "supporting_title_count": 2,
            "matched_supporting_title_count": 1,
        },
        {
            "entities": ["Film B", "Director B"],
            "entity_count": 2,
            "activated_sentence_count": 1,
            "titles": ["Film B"],
            "sentences": [
                {
                    "sentence_id": "1:0",
                    "passage_id": "1",
                    "passage_title": "Film B",
                    "sentence_index": 0,
                    "text": "Film B was directed by Director B.",
                    "entities": ["Film B", "Director B"],
                    "retrieval_score": 0.8,
                    "retrieval_rank": 1,
                    "retrieval_subquestion_indices": [1],
                }
            ],
            "avg_retrieval_score": 0.8,
            "max_retrieval_score": 0.8,
            "min_retrieval_score": 0.8,
            "covered_subquestion_count": 1,
            "layer_rank_score": 1.0,
            "avg_layer_score": 0.8,
            "supporting_title_recall": 0.5,
            "matched_supporting_titles": ["Film B"],
            "missed_supporting_titles": ["Film A"],
            "supporting_title_count": 2,
            "matched_supporting_title_count": 1,
        },
    ]

    merged_groups = merge_groups_by_question_entities(
        groups,
        ["film a", "film b"],
        supporting_titles=["Film A", "Film B"],
    )

    assert len(merged_groups) == 1
    assert merged_groups[0]["titles"] == ["Film A", "Film B"]
    assert merged_groups[0]["question_entity_matches"] == ["Film A", "Film B"]
    assert merged_groups[0]["supporting_title_recall"] == 1.0


def test_sentence_group_summary_materializes_to_full_details():
    selected_by_sentence_id = {
        "0:0": {
            "sentence_id": "0:0",
            "passage_id": "0",
            "passage_title": "Film A",
            "sentence_index": 0,
            "text": "Film A was directed by Director A.",
            "entities": ["Film A", "Director A"],
            "expanded_entities": ["Film A", "Director A"],
            "entity_expansions": [],
            "retrieval_score": 0.9,
            "retrieval_rank": 1,
            "retrieval_subquestion_indices": [0],
        },
        "1:0": {
            "sentence_id": "1:0",
            "passage_id": "1",
            "passage_title": "Film B",
            "sentence_index": 0,
            "text": "Film B starred Actor B.",
            "entities": ["Film B", "Actor B"],
            "expanded_entities": ["Film B", "Actor B"],
            "entity_expansions": [],
            "retrieval_score": 0.8,
            "retrieval_rank": 2,
            "retrieval_subquestion_indices": [1],
        },
    }
    sentence_ids = ["0:0", "1:0"]

    full = collect_sentence_group_details(
        sentence_ids,
        selected_by_sentence_id,
        supporting_titles=["Film A"],
        supporting_sentences=["Film B starred Actor B."],
    )
    summary = collect_sentence_group_summary(
        sentence_ids,
        selected_by_sentence_id,
        supporting_titles=["Film A"],
        supporting_sentences=["Film B starred Actor B."],
    )

    assert "_sentence_ids" in summary
    assert materialize_sentence_group_details(
        summary,
        selected_by_sentence_id,
        supporting_titles=["Film A"],
        supporting_sentences=["Film B starred Actor B."],
    ) == full


def test_merge_groups_by_question_entities_preserves_lazy_group_output():
    selected_by_sentence_id = {
        "0:0": {
            "sentence_id": "0:0",
            "passage_id": "0",
            "passage_title": "Film A",
            "sentence_index": 0,
            "text": "Film A was directed by Director A.",
            "entities": ["Film A", "Director A"],
            "expanded_entities": [],
            "entity_expansions": [],
            "retrieval_score": 0.9,
            "retrieval_rank": 1,
            "retrieval_subquestion_indices": [0],
        },
        "1:0": {
            "sentence_id": "1:0",
            "passage_id": "1",
            "passage_title": "Film B",
            "sentence_index": 0,
            "text": "Film B was directed by Director B.",
            "entities": ["Film B", "Director B"],
            "expanded_entities": [],
            "entity_expansions": [],
            "retrieval_score": 0.8,
            "retrieval_rank": 1,
            "retrieval_subquestion_indices": [1],
        },
    }
    full_groups = [
        collect_sentence_group_details(
            ["0:0"],
            selected_by_sentence_id,
            supporting_titles=["Film A", "Film B"],
        ),
        collect_sentence_group_details(
            ["1:0"],
            selected_by_sentence_id,
            supporting_titles=["Film A", "Film B"],
        ),
    ]
    lazy_groups = [
        collect_sentence_group_summary(
            ["0:0"],
            selected_by_sentence_id,
            supporting_titles=["Film A", "Film B"],
        ),
        collect_sentence_group_summary(
            ["1:0"],
            selected_by_sentence_id,
            supporting_titles=["Film A", "Film B"],
        ),
    ]

    full_merged = merge_groups_by_question_entities(
        full_groups,
        ["Film A", "Film B"],
        supporting_titles=["Film A", "Film B"],
    )
    lazy_merged = merge_groups_by_question_entities(
        lazy_groups,
        ["Film A", "Film B"],
        supporting_titles=["Film A", "Film B"],
        selected_by_sentence_id=selected_by_sentence_id,
    )
    materialized_lazy_merged = [
        materialize_sentence_group_details(
            group,
            selected_by_sentence_id,
            supporting_titles=["Film A", "Film B"],
        )
        for group in lazy_merged
    ]

    assert materialized_lazy_merged == full_merged


def test_merge_groups_by_question_entities_ignores_numeric_anchor():
    groups = [
        {
            "entities": ["Film A", "1982"],
            "titles": ["Film A"],
            "sentences": [
                {
                    "sentence_id": "0:0",
                    "passage_id": "0",
                    "passage_title": "Film A",
                    "sentence_index": 0,
                    "text": "Film A was released in 1982.",
                    "entities": ["Film A", "1982"],
                }
            ],
        },
        {
            "entities": ["Film B", "1982"],
            "titles": ["Film B"],
            "sentences": [
                {
                    "sentence_id": "1:0",
                    "passage_id": "1",
                    "passage_title": "Film B",
                    "sentence_index": 0,
                    "text": "Film B was released in 1982.",
                    "entities": ["Film B", "1982"],
                }
            ],
        },
    ]

    merged_groups = merge_groups_by_question_entities(groups, ["1982"])

    assert len(merged_groups) == 2
    assert all("question_entity_matches" not in group for group in merged_groups)


def test_merge_groups_by_question_entities_ignores_high_frequency_anchor():
    groups = [
        {
            "entities": ["Director A", "American"],
            "titles": ["Director A"],
            "sentences": [
                {
                    "sentence_id": "0:0",
                    "passage_id": "0",
                    "passage_title": "Director A",
                    "sentence_index": 0,
                    "text": "Director A is American.",
                    "entities": ["Director A", "American"],
                }
            ],
        },
        {
            "entities": ["Director B", "American"],
            "titles": ["Director B"],
            "sentences": [
                {
                    "sentence_id": "1:0",
                    "passage_id": "1",
                    "passage_title": "Director B",
                    "sentence_index": 0,
                    "text": "Director B is American.",
                    "entities": ["Director B", "American"],
                }
            ],
        },
    ]

    merged_groups = merge_groups_by_question_entities(
        groups,
        ["American"],
        entity_frequencies={"American": {"sentence_frequency": 51}},
    )

    assert len(merged_groups) == 2
    assert all("question_entity_matches" not in group for group in merged_groups)


def test_merge_groups_by_question_entities_ignores_too_short_anchor():
    groups = [
        {
            "entities": ["US"],
            "titles": ["Doc A"],
            "sentences": [
                {
                    "sentence_id": "0:0",
                    "passage_id": "0",
                    "passage_title": "Doc A",
                    "sentence_index": 0,
                    "text": "Doc A mentions US.",
                    "entities": ["US"],
                }
            ],
        },
        {
            "entities": ["US"],
            "titles": ["Doc B"],
            "sentences": [
                {
                    "sentence_id": "1:0",
                    "passage_id": "1",
                    "passage_title": "Doc B",
                    "sentence_index": 0,
                    "text": "Doc B mentions US.",
                    "entities": ["US"],
                }
            ],
        },
    ]

    merged_groups = merge_groups_by_question_entities(groups, ["US"])

    assert len(merged_groups) == 2
    assert all("question_entity_matches" not in group for group in merged_groups)


def test_build_question_entity_sets_applies_first_query_instruction_to_first_subquestion():
    sentence_records = [
        {
            "sentence_id": "0:0",
            "passage_id": "0",
            "passage_title": "Doc A",
            "sentence_index": 0,
            "text": "Alice met Bob.",
            "entities": ["Alice", "Bob"],
        },
        {
            "sentence_id": "1:0",
            "passage_id": "1",
            "passage_title": "Doc B",
            "sentence_index": 0,
            "text": "Carol met Dave.",
            "entities": ["Carol", "Dave"],
        },
    ]
    sentence_embeddings = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    embedding_model = FakeEmbeddingModel(
        {"query: Who met Alice?": np.array([0.0, 1.0])}
    )
    sample = {
        "sample_index": 0,
        "id": "q0",
        "question": "Question",
        "supporting_paragraphs": [],
        "supporting_titles": [],
    }
    subquestions = [
        {
            "subquestion_index": 0,
            "question": "Who met Alice?",
        }
    ]

    result = build_question_entity_sets(
        sample,
        subquestions,
        sentence_records,
        sentence_embeddings,
        embedding_model,
        top_n_sentences_per_subquestion=[1],
        top_k_groups=1,
        first_subquestion_query_instruction="query: ",
        followup_subquestion_query_instruction="followup: ",
    )

    assert result["subquestions"][0]["top_sentences"][0]["sentence_id"] == "1:0"
    assert result["subquestions"][0]["query_instruction"] == "query: "


def test_build_question_entity_sets_applies_followup_query_instruction_after_first():
    sentence_records = [
        {
            "sentence_id": f"{index}:0",
            "passage_id": str(index),
            "passage_title": f"Doc {index}",
            "sentence_index": 0,
            "text": f"Sentence {index}.",
            "entities": [f"Entity {index}"],
        }
        for index in range(3)
    ]
    sentence_embeddings = np.eye(3, dtype=np.float32)
    embedding_model = FakeEmbeddingModel(
        {
            "qa: Question 0": np.array([1.0, 0.0, 0.0], dtype=np.float32),
            "evidence: Question 1": np.array([0.0, 0.0, 1.0], dtype=np.float32),
        }
    )
    sample = {
        "sample_index": 0,
        "id": "q0",
        "question": "Question",
        "supporting_paragraphs": [],
        "supporting_titles": [],
    }
    subquestions = [
        {"subquestion_index": 0, "question": "Question 0"},
        {"subquestion_index": 1, "question": "Question 1"},
    ]

    result = build_question_entity_sets(
        sample,
        subquestions,
        sentence_records,
        sentence_embeddings,
        embedding_model,
        top_n_sentences_per_subquestion=[1],
        top_k_groups=5,
        first_subquestion_query_instruction="qa: ",
        followup_subquestion_query_instruction="evidence: ",
    )

    assert result["subquestions"][0]["top_sentences"][0]["sentence_id"] == "0:0"
    assert result["subquestions"][1]["top_sentences"][0]["sentence_id"] == "2:0"
    assert result["subquestions"][1]["query_instruction"] == "evidence: "


def test_batched_question_retrieval_matches_single_question_payloads():
    sentence_records = [
        {
            "sentence_id": f"{index}:0",
            "passage_id": str(index),
            "passage_title": f"Doc {index}",
            "sentence_index": 0,
            "text": f"Sentence {index}.",
            "entities": [f"Entity {index}"],
        }
        for index in range(4)
    ]
    sentence_embeddings = np.eye(4, dtype=np.float32)
    embedding_model = FakeEmbeddingModel(
        {
            "qa: Question 0": np.array([1.0, 0.2, 0.0, 0.0], dtype=np.float32),
            "evidence: Question #1": np.array(
                [0.0, 0.0, 0.9, 0.1],
                dtype=np.float32,
            ),
            "qa: Other 0": np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32),
        }
    )
    samples = [
        {
            "sample_index": 0,
            "id": "q0",
            "question": "Question",
            "supporting_paragraphs": [],
            "supporting_titles": [],
        },
        {
            "sample_index": 1,
            "id": "q1",
            "question": "Other",
            "supporting_paragraphs": [],
            "supporting_titles": [],
        },
    ]
    subquestions_by_sample = [
        [
            {"subquestion_index": 0, "question": "Question 0"},
            {"subquestion_index": 1, "question": "Question #1"},
        ],
        [
            {"subquestion_index": 0, "question": "Other 0"},
        ],
    ]
    expected_payloads = [
        prepare_question_retrieval_payload(
            subquestions,
            sentence_records,
            sentence_embeddings,
            embedding_model,
            top_n_sentences_per_subquestion=[1, 2],
            dynamic_top_n_sentences_by_placeholder=True,
            first_subquestion_query_instruction="qa: ",
            followup_subquestion_query_instruction="evidence: ",
        )
        for subquestions in subquestions_by_sample
    ]

    timing = {}
    batched_payloads = prepare_question_retrieval_payloads_batched(
        list(zip(samples, subquestions_by_sample)),
        sentence_records,
        sentence_embeddings,
        embedding_model,
        top_n_sentences_per_subquestion=[1, 2],
        dynamic_top_n_sentences_by_placeholder=True,
        first_subquestion_query_instruction="qa: ",
        followup_subquestion_query_instruction="evidence: ",
        query_batch_size=2,
        timing=timing,
    )

    assert batched_payloads == expected_payloads
    assert timing["question_query_embeddings_time_sec"] >= 0.0
    assert timing["question_retrieval_search_time_sec"] >= 0.0


def test_batched_question_retrieval_accepts_multi_device_query_embeddings(monkeypatch):
    sentence_records = [
        {
            "sentence_id": f"{index}:0",
            "passage_id": str(index),
            "passage_title": f"Doc {index}",
            "sentence_index": 0,
            "text": f"Sentence {index}.",
            "entities": [f"Entity {index}"],
        }
        for index in range(3)
    ]
    sentence_embeddings = np.eye(3, dtype=np.float32)
    query_vectors = {
        "qa: Question 0": np.array([1.0, 0.2, 0.0], dtype=np.float32),
        "evidence: Question #1": np.array([0.0, 0.1, 0.9], dtype=np.float32),
    }
    embedding_model = FakeEmbeddingModel(query_vectors)
    sample = {
        "sample_index": 0,
        "id": "q0",
        "question": "Question",
        "supporting_paragraphs": [],
        "supporting_titles": [],
    }
    subquestions = [
        {"subquestion_index": 0, "question": "Question 0"},
        {"subquestion_index": 1, "question": "Question #1"},
    ]
    expected_payload = prepare_question_retrieval_payload(
        subquestions,
        sentence_records,
        sentence_embeddings,
        embedding_model,
        top_n_sentences_per_subquestion=[1, 2],
        dynamic_top_n_sentences_by_placeholder=True,
        first_subquestion_query_instruction="qa: ",
        followup_subquestion_query_instruction="evidence: ",
    )

    def fake_multi_device_encode(
        query_texts,
        embedding_model_name,
        devices,
        batch_size=16,
        torch_dtype=None,
        local_files_only=False,
        return_batch_timings=False,
    ):
        assert embedding_model_name == "fake-model"
        assert devices == ["cuda:0", "cuda:1"]
        assert batch_size == 2
        assert torch_dtype == "bfloat16"
        assert local_files_only is True
        assert return_batch_timings is True
        embeddings = np.asarray(
            [query_vectors[text] for text in query_texts],
            dtype=np.float32,
        )
        return embeddings, [0.25]

    monkeypatch.setattr(
        entity_set_retrieval,
        "encode_query_embeddings_multi_device",
        fake_multi_device_encode,
    )
    query_timings = initialize_retrieval_query_timings([sample])
    payloads = prepare_question_retrieval_payloads_batched(
        [(sample, subquestions)],
        sentence_records,
        sentence_embeddings,
        embedding_model=None,
        embedding_model_name="fake-model",
        top_n_sentences_per_subquestion=[1, 2],
        dynamic_top_n_sentences_by_placeholder=True,
        first_subquestion_query_instruction="qa: ",
        followup_subquestion_query_instruction="evidence: ",
        query_batch_size=2,
        query_embedding_devices=["cuda:0", "cuda:1"],
        embedding_torch_dtype="bfloat16",
        embedding_local_files_only=True,
        query_timings=query_timings,
    )

    assert payloads == [expected_payload]
    assert query_timings[0]["question_query_embeddings_time_sec"] == 0.25
    assert query_timings[0]["question_retrieval_search_time_sec"] > 0.0


def test_batched_question_retrieval_accepts_multi_device_search(monkeypatch):
    sentence_records = [
        {
            "sentence_id": f"{index}:0",
            "passage_id": str(index),
            "passage_title": f"Doc {index}",
            "sentence_index": 0,
            "text": f"Sentence {index}.",
            "entities": [f"Entity {index}"],
        }
        for index in range(4)
    ]
    sentence_embeddings = np.eye(4, dtype=np.float32)
    embedding_model = FakeEmbeddingModel(
        {
            "qa: Question 0": np.array([1.0, 0.2, 0.0, 0.0], dtype=np.float32),
            "evidence: Question #1": np.array(
                [0.0, 0.0, 0.9, 0.1],
                dtype=np.float32,
            ),
        }
    )
    sample = {
        "sample_index": 0,
        "id": "q0",
        "question": "Question",
        "supporting_paragraphs": [],
        "supporting_titles": [],
    }
    subquestions = [
        {"subquestion_index": 0, "question": "Question 0"},
        {"subquestion_index": 1, "question": "Question #1"},
    ]
    expected_payload = prepare_question_retrieval_payload(
        subquestions,
        sentence_records,
        sentence_embeddings,
        embedding_model,
        top_n_sentences_per_subquestion=[1, 2],
        dynamic_top_n_sentences_by_placeholder=True,
        first_subquestion_query_instruction="qa: ",
        followup_subquestion_query_instruction="evidence: ",
    )

    def fake_multi_device_search(
        jobs,
        query_embeddings,
        sentence_embeddings,
        sentence_records,
        search_devices,
        query_batch_size=16,
        include_supporting_title_diagnostics=False,
        return_batch_timings=False,
    ):
        assert search_devices == ["cuda:0", "cuda:1"]
        assert query_batch_size == 2
        assert include_supporting_title_diagnostics is False
        assert return_batch_timings is True
        batch_results = []
        for start in range(0, len(jobs), query_batch_size):
            batch_jobs = jobs[start : start + query_batch_size]
            batch_query_embeddings = query_embeddings[
                start : start + query_batch_size
            ]
            batch_scores = batch_query_embeddings @ sentence_embeddings.T
            row_results = []
            for row_index, job in enumerate(batch_jobs):
                indices = top_n_indices(batch_scores[row_index], job["top_n"])
                row_results.append(
                    (
                        indices,
                        batch_scores[row_index][indices],
                        None,
                    )
                )
            batch_results.append(row_results)
        return batch_results, [0.4]

    monkeypatch.setattr(
        entity_set_retrieval,
        "run_question_retrieval_search_multi_device",
        fake_multi_device_search,
    )
    query_timings = initialize_retrieval_query_timings([sample])
    payloads = prepare_question_retrieval_payloads_batched(
        [(sample, subquestions)],
        sentence_records,
        sentence_embeddings,
        embedding_model,
        top_n_sentences_per_subquestion=[1, 2],
        dynamic_top_n_sentences_by_placeholder=True,
        first_subquestion_query_instruction="qa: ",
        followup_subquestion_query_instruction="evidence: ",
        query_batch_size=2,
        search_device=["cuda:0", "cuda:1"],
        query_timings=query_timings,
    )

    assert payloads == [expected_payload]
    assert query_timings[0]["question_query_embeddings_time_sec"] > 0.0
    assert query_timings[0]["question_retrieval_search_time_sec"] == 0.4
    assert query_timings[0]["question_retrieval_payloads_time_sec"] > 0.0


def test_torch_search_question_retrieval_matches_single_question_payloads():
    torch = pytest.importorskip("torch")
    _ = torch
    sentence_records = [
        {
            "sentence_id": f"{index}:0",
            "passage_id": str(index),
            "passage_title": "Gold Doc" if index == 3 else f"Doc {index}",
            "sentence_index": 0,
            "text": f"Sentence {index}.",
            "entities": [f"Entity {index}"],
        }
        for index in range(4)
    ]
    sentence_embeddings = np.eye(4, dtype=np.float32)
    embedding_model = FakeEmbeddingModel(
        {
            "qa: Question 0": np.array([1.0, 0.2, 0.0, 0.7], dtype=np.float32),
        }
    )
    sample = {
        "sample_index": 0,
        "id": "q0",
        "question": "Question",
        "supporting_paragraphs": [],
        "supporting_titles": ["Gold Doc"],
    }
    subquestions = [
        {
            "subquestion_index": 0,
            "question": "Question 0",
            "supporting_title": "Gold Doc",
        },
    ]
    expected_payload = prepare_question_retrieval_payload(
        subquestions,
        sentence_records,
        sentence_embeddings,
        embedding_model,
        top_n_sentences_per_subquestion=[2],
        first_subquestion_query_instruction="qa: ",
        followup_subquestion_query_instruction="evidence: ",
        include_supporting_title_diagnostics=True,
    )

    torch_payloads = prepare_question_retrieval_payloads_batched(
        [(sample, subquestions)],
        sentence_records,
        sentence_embeddings,
        embedding_model,
        top_n_sentences_per_subquestion=[2],
        first_subquestion_query_instruction="qa: ",
        followup_subquestion_query_instruction="evidence: ",
        query_batch_size=1,
        search_device="cpu",
        include_supporting_title_diagnostics=True,
    )

    assert torch_payloads == [expected_payload]


def test_build_question_entity_sets_uses_per_subquestion_top_n():
    sentence_records = [
        {
            "sentence_id": f"{index}:0",
            "passage_id": str(index),
            "passage_title": f"Doc {index}",
            "sentence_index": 0,
            "text": f"Sentence {index}.",
            "entities": [f"Entity {index}"],
        }
        for index in range(3)
    ]
    sentence_embeddings = np.eye(3, dtype=np.float32)
    embedding_model = FakeEmbeddingModel(
        {
            "Question 0": np.array([1.0, 0.5, 0.0], dtype=np.float32),
            "Question 1": np.array([0.0, 0.5, 1.0], dtype=np.float32),
        }
    )
    sample = {
        "sample_index": 0,
        "id": "q0",
        "question": "Question",
        "supporting_paragraphs": [],
        "supporting_titles": [],
    }
    subquestions = [
        {"subquestion_index": 0, "question": "Question 0"},
        {"subquestion_index": 1, "question": "Question 1"},
    ]

    result = build_question_entity_sets(
        sample,
        subquestions,
        sentence_records,
        sentence_embeddings,
        embedding_model,
        top_n_sentences_per_subquestion=[2, 1],
        top_k_groups=5,
        first_subquestion_query_instruction="",
        followup_subquestion_query_instruction="",
    )

    assert result["subquestions"][0]["top_n_sentences"] == 2
    assert [row["sentence_id"] for row in result["subquestions"][0]["top_sentences"]] == [
        "0:0",
        "1:0",
    ]
    assert result["subquestions"][1]["top_n_sentences"] == 1
    assert [row["sentence_id"] for row in result["subquestions"][1]["top_sentences"]] == [
        "2:0"
    ]


def test_disable_intra_subquestion_merge_only_merges_with_previous_subquestions():
    sentence_records = [
        {
            "sentence_id": "0:0",
            "passage_id": "0",
            "passage_title": "Subq0 A",
            "sentence_index": 0,
            "text": "Alpha met Shared.",
            "entities": ["Alpha", "Shared"],
        },
        {
            "sentence_id": "1:0",
            "passage_id": "1",
            "passage_title": "Subq0 B",
            "sentence_index": 0,
            "text": "Beta met Shared.",
            "entities": ["Beta", "Shared"],
        },
        {
            "sentence_id": "2:0",
            "passage_id": "2",
            "passage_title": "Subq1",
            "sentence_index": 0,
            "text": "Gamma met Alpha.",
            "entities": ["Gamma", "Alpha"],
        },
    ]
    sentence_embeddings = np.eye(3, dtype=np.float32)
    embedding_model = FakeEmbeddingModel(
        {
            "Question 0": np.array([1.0, 0.9, 0.0], dtype=np.float32),
            "Question 1": np.array([0.0, 0.0, 1.0], dtype=np.float32),
        }
    )
    sample = {
        "sample_index": 0,
        "id": "q0",
        "question": "Question",
        "supporting_paragraphs": [],
        "supporting_titles": [],
    }
    subquestions = [
        {"subquestion_index": 0, "question": "Question 0"},
        {"subquestion_index": 1, "question": "Question 1"},
    ]

    result = build_question_entity_sets(
        sample,
        subquestions,
        sentence_records,
        sentence_embeddings,
        embedding_model,
        top_n_sentences_per_subquestion=[2, 1],
        top_k_groups=5,
        disable_intra_subquestion_merge=True,
        first_subquestion_query_instruction="",
        followup_subquestion_query_instruction="",
    )

    group_titles = [set(group["titles"]) for group in result["top_entity_groups"]]

    assert {"Subq0 A", "Subq1"} in group_titles
    assert {"Subq0 B"} in group_titles
    assert {"Subq0 A", "Subq0 B"} not in group_titles


def test_frequency_budget_and_intra_subquestion_merge_are_independent():
    selected_by_sentence_id = {
        f"{index}:0": {
            "sentence_id": f"{index}:0",
            "passage_id": str(index),
            "passage_title": f"Source {index}",
            "sentence_index": 0,
            "text": f"Shared appears in source {index}.",
            "entities": ["Shared"],
            "retrieval_rank": index + 1,
            "retrieval_score": 1.0 - index / 10,
            "retrieval_subquestion_indices": [0],
        }
        for index in range(3)
    }
    sentence_ids_by_subquestion = [["0:0", "1:0", "2:0"]]
    common_kwargs = {
        "selected_by_sentence_id": selected_by_sentence_id,
        "sentence_ids_by_subquestion": sentence_ids_by_subquestion,
        "entity_frequencies": {"Shared": {"sentence_frequency": 3}},
        "entity_merge_budget_base": 1,
        "entity_merge_budget_min": 1,
        "entity_merge_budget_max": 1,
    }

    suppressed = entity_set_retrieval.build_cross_subquestion_sentence_groups(
        **common_kwargs,
        use_entity_merge_budget=True,
        allow_intra_subquestion_merge=False,
    )
    budgeted = entity_set_retrieval.build_cross_subquestion_sentence_groups(
        **common_kwargs,
        use_entity_merge_budget=True,
        allow_intra_subquestion_merge=True,
    )
    unrestricted = entity_set_retrieval.build_cross_subquestion_sentence_groups(
        **common_kwargs,
        use_entity_merge_budget=False,
        allow_intra_subquestion_merge=True,
    )

    assert sorted(group["activated_sentence_count"] for group in suppressed) == [1, 1, 1]
    assert sorted(group["activated_sentence_count"] for group in budgeted) == [1, 2]
    assert [group["activated_sentence_count"] for group in unrestricted] == [3]


def test_intra_subquestion_edges_do_not_change_existing_cross_layer_merge():
    selected_by_sentence_id = {
        "0:0": {
            "sentence_id": "0:0",
            "passage_id": "0",
            "passage_title": "Previous",
            "sentence_index": 0,
            "text": "Shared appears first.",
            "entities": ["Shared"],
        },
        "1:0": {
            "sentence_id": "1:0",
            "passage_id": "1",
            "passage_title": "Current A",
            "sentence_index": 0,
            "text": "Shared appears again.",
            "entities": ["Shared"],
        },
        "2:0": {
            "sentence_id": "2:0",
            "passage_id": "2",
            "passage_title": "Current B",
            "sentence_index": 0,
            "text": "Shared appears a third time.",
            "entities": ["Shared"],
        },
    }
    common_kwargs = {
        "selected_by_sentence_id": selected_by_sentence_id,
        "sentence_ids_by_subquestion": [["0:0"], ["1:0", "2:0"]],
        "entity_frequencies": {"Shared": {"sentence_frequency": 3}},
        "use_entity_merge_budget": True,
        "entity_merge_budget_base": 1,
        "entity_merge_budget_min": 1,
        "entity_merge_budget_max": 1,
    }

    suppressed = entity_set_retrieval.build_cross_subquestion_sentence_groups(
        **common_kwargs,
        allow_intra_subquestion_merge=False,
    )
    allowed = entity_set_retrieval.build_cross_subquestion_sentence_groups(
        **common_kwargs,
        allow_intra_subquestion_merge=True,
    )

    suppressed_title_groups = {frozenset(group["titles"]) for group in suppressed}
    allowed_title_groups = {frozenset(group["titles"]) for group in allowed}
    expected_cross_group = frozenset({"Previous", "Current A"})
    assert expected_cross_group in suppressed_title_groups
    assert expected_cross_group in allowed_title_groups


def test_single_subquestion_intra_merge_restores_small_retrieval_graph():
    sentence_records = [
        {
            "sentence_id": "0:0",
            "passage_id": "0",
            "passage_title": "Doc A",
            "sentence_index": 0,
            "text": "Alpha met Shared.",
            "entities": ["Alpha", "Shared"],
        },
        {
            "sentence_id": "1:0",
            "passage_id": "1",
            "passage_title": "Doc B",
            "sentence_index": 0,
            "text": "Shared met Beta.",
            "entities": ["Shared", "Beta"],
        },
    ]
    sentence_embeddings = np.eye(2, dtype=np.float32)
    embedding_model = FakeEmbeddingModel(
        {"Question": np.array([1.0, 0.9], dtype=np.float32)}
    )
    sample = {
        "sample_index": 0,
        "id": "q0",
        "question": "Question",
        "supporting_paragraphs": [],
        "supporting_titles": ["Doc A", "Doc B"],
    }

    result = build_question_entity_sets(
        sample,
        [{"subquestion_index": 0, "question": "Question"}],
        sentence_records,
        sentence_embeddings,
        embedding_model,
        top_n_sentences_per_subquestion=[2],
        top_k_groups=3,
        disable_intra_subquestion_merge=True,
        enable_single_subquestion_intra_merge=True,
        first_subquestion_query_instruction="",
        followup_subquestion_query_instruction="",
    )

    assert set(result["top_entity_groups"][0]["titles"]) == {"Doc A", "Doc B"}


def test_placeholder_dependency_subtree_restriction_blocks_sibling_merge():
    sentence_records = [
        {
            "sentence_id": "0:0",
            "passage_id": "0",
            "passage_title": "Root A",
            "sentence_index": 0,
            "text": "Root A mentions Entity A.",
            "entities": ["Entity A"],
        },
        {
            "sentence_id": "1:0",
            "passage_id": "1",
            "passage_title": "Root B",
            "sentence_index": 0,
            "text": "Root B mentions Entity B.",
            "entities": ["Entity B"],
        },
        {
            "sentence_id": "2:0",
            "passage_id": "2",
            "passage_title": "Attr A",
            "sentence_index": 0,
            "text": "Attr A mentions Entity A and Common.",
            "entities": ["Entity A", "Common"],
        },
        {
            "sentence_id": "3:0",
            "passage_id": "3",
            "passage_title": "Attr B",
            "sentence_index": 0,
            "text": "Attr B mentions Entity B and Common.",
            "entities": ["Entity B", "Common"],
        },
    ]
    sentence_embeddings = np.eye(4, dtype=np.float32)
    embedding_model = FakeEmbeddingModel(
        {
            "Root A query": np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
            "Root B query": np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32),
            "#1 attr": np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32),
            "#2 attr": np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
        }
    )
    sample = {
        "sample_index": 0,
        "id": "q0",
        "question": "Question",
        "supporting_paragraphs": [],
        "supporting_titles": [],
    }
    subquestions = [
        {"subquestion_index": 0, "question": "Root A query"},
        {"subquestion_index": 1, "question": "Root B query"},
        {"subquestion_index": 2, "question": "#1 attr"},
        {"subquestion_index": 3, "question": "#2 attr"},
    ]

    result = build_question_entity_sets(
        sample,
        subquestions,
        sentence_records,
        sentence_embeddings,
        embedding_model,
        top_n_sentences_per_subquestion=[1],
        top_k_groups=5,
        disable_intra_subquestion_merge=True,
        restrict_placeholder_merge_to_dependency_subtree=True,
        first_subquestion_query_instruction="",
        followup_subquestion_query_instruction="",
    )

    group_titles = [set(group["titles"]) for group in result["top_entity_groups"]]

    assert result["allowed_previous_subquestions_by_subquestion"] == [
        None,
        None,
        [0],
        [1],
    ]
    assert {"Root A", "Attr A"} in group_titles
    assert {"Root B", "Attr B"} in group_titles
    assert {"Root A", "Root B", "Attr A", "Attr B"} not in group_titles


def test_placeholder_dependency_merge_sources_include_ancestor_closure():
    subquestions = [
        {"subquestion_index": 0, "question": "Film A >> director"},
        {"subquestion_index": 1, "question": "Film B >> director"},
        {"subquestion_index": 2, "question": "#1 >> date of birth"},
        {"subquestion_index": 3, "question": "#2 >> date of birth"},
        {"subquestion_index": 4, "question": "compare #3 and #4"},
    ]

    allowed = build_placeholder_dependency_merge_sources(subquestions)

    assert allowed == [
        None,
        None,
        {0},
        {1},
        {0, 1, 2, 3},
    ]


def test_cross_subquestion_component_merge_limit_caps_frontier_growth():
    sentence_records = [
        {
            "sentence_id": "0:0",
            "passage_id": "0",
            "passage_title": "Seed",
            "sentence_index": 0,
            "text": "Seed mentions Shared.",
            "entities": ["Shared"],
        },
        {
            "sentence_id": "1:0",
            "passage_id": "1",
            "passage_title": "Branch A",
            "sentence_index": 0,
            "text": "Branch A mentions Shared.",
            "entities": ["Shared", "A"],
        },
        {
            "sentence_id": "2:0",
            "passage_id": "2",
            "passage_title": "Branch B",
            "sentence_index": 0,
            "text": "Branch B mentions Shared.",
            "entities": ["Shared", "B"],
        },
    ]
    sentence_embeddings = np.eye(3, dtype=np.float32)
    embedding_model = FakeEmbeddingModel(
        {
            "Question 0": np.array([1.0, 0.0, 0.0], dtype=np.float32),
            "Question 1": np.array([0.0, 1.0, 0.9], dtype=np.float32),
        }
    )
    sample = {
        "sample_index": 0,
        "id": "q0",
        "question": "Question",
        "supporting_paragraphs": [],
        "supporting_titles": [],
    }
    subquestions = [
        {"subquestion_index": 0, "question": "Question 0"},
        {"subquestion_index": 1, "question": "Question 1"},
    ]

    result = build_question_entity_sets(
        sample,
        subquestions,
        sentence_records,
        sentence_embeddings,
        embedding_model,
        top_n_sentences_per_subquestion=[1, 2],
        top_k_groups=5,
        disable_intra_subquestion_merge=True,
        max_cross_subquestion_merges_per_component=1,
        first_subquestion_query_instruction="",
        followup_subquestion_query_instruction="",
    )

    group_titles = [set(group["titles"]) for group in result["top_entity_groups"]]

    assert {"Seed", "Branch A"} in group_titles
    assert {"Branch B"} in group_titles
    assert {"Seed", "Branch A", "Branch B"} not in group_titles


def test_question_entity_merge_runs_inside_cross_subquestion_union():
    sentence_records = [
        {
            "sentence_id": "0:0",
            "passage_id": "0",
            "passage_title": "Film A",
            "sentence_index": 0,
            "text": "Film A was directed by Director A.",
            "entities": ["Film A", "Director A"],
        },
        {
            "sentence_id": "1:0",
            "passage_id": "1",
            "passage_title": "Film B",
            "sentence_index": 0,
            "text": "Film B was directed by Director B.",
            "entities": ["Film B", "Director B"],
        },
    ]
    sentence_embeddings = np.eye(2, dtype=np.float32)
    embedding_model = FakeEmbeddingModel(
        {
            "Question 0": np.array([1.0, 0.0], dtype=np.float32),
            "Question 1": np.array([0.0, 1.0], dtype=np.float32),
        }
    )
    sample = {
        "sample_index": 0,
        "id": "q0",
        "question": "Which films?",
        "supporting_paragraphs": [],
        "supporting_titles": ["Film A", "Film B"],
    }
    subquestions = [
        {"subquestion_index": 0, "question": "Question 0"},
        {"subquestion_index": 1, "question": "Question 1"},
    ]

    result = build_question_entity_sets(
        sample,
        subquestions,
        sentence_records,
        sentence_embeddings,
        embedding_model,
        question_entities=["film a", "film b"],
        top_n_sentences_per_subquestion=[1, 1],
        top_k_groups=5,
        disable_intra_subquestion_merge=True,
        merge_groups_by_question_entities_enabled=True,
        first_subquestion_query_instruction="",
        followup_subquestion_query_instruction="",
    )

    assert len(result["top_entity_groups"]) == 1
    group = result["top_entity_groups"][0]
    assert group["titles"] == ["Film A", "Film B"]
    assert group["question_entity_matches"] == ["Film A", "Film B"]
    assert group["supporting_title_recall"] == 1.0


def test_question_entity_merge_runs_inside_entity_union_when_intra_merge_enabled():
    sentence_records = [
        {
            "sentence_id": "0:0",
            "passage_id": "0",
            "passage_title": "Film A",
            "sentence_index": 0,
            "text": "Film A was directed by Director A.",
            "entities": ["Film A", "Director A"],
        },
        {
            "sentence_id": "1:0",
            "passage_id": "1",
            "passage_title": "Film B",
            "sentence_index": 0,
            "text": "Film B was directed by Director B.",
            "entities": ["Film B", "Director B"],
        },
    ]
    sentence_embeddings = np.eye(2, dtype=np.float32)
    embedding_model = FakeEmbeddingModel(
        {
            "Question 0": np.array([1.0, 0.0], dtype=np.float32),
            "Question 1": np.array([0.0, 1.0], dtype=np.float32),
        }
    )
    sample = {
        "sample_index": 0,
        "id": "q0",
        "question": "Which films?",
        "supporting_paragraphs": [],
        "supporting_titles": ["Film A", "Film B"],
    }
    subquestions = [
        {"subquestion_index": 0, "question": "Question 0"},
        {"subquestion_index": 1, "question": "Question 1"},
    ]

    result = build_question_entity_sets(
        sample,
        subquestions,
        sentence_records,
        sentence_embeddings,
        embedding_model,
        question_entities=["film a", "film b"],
        top_n_sentences_per_subquestion=[1, 1],
        top_k_groups=5,
        disable_intra_subquestion_merge=False,
        merge_groups_by_question_entities_enabled=True,
        first_subquestion_query_instruction="",
        followup_subquestion_query_instruction="",
    )

    assert len(result["top_entity_groups"]) == 1
    group = result["top_entity_groups"][0]
    assert group["titles"] == ["Film A", "Film B"]
    assert group["question_entity_matches"] == ["Film A", "Film B"]
    assert group["supporting_title_recall"] == 1.0


def test_budgeted_merge_limits_previous_components_per_current_sentence():
    sentence_records = [
        {
            "sentence_id": "0:0",
            "passage_id": "0",
            "passage_title": "Alpha Source",
            "sentence_index": 0,
            "text": "Alpha appears in the first source.",
            "entities": ["Alpha"],
        },
        {
            "sentence_id": "1:0",
            "passage_id": "1",
            "passage_title": "Watt Source",
            "sentence_index": 0,
            "text": "Beta appears in the second source.",
            "entities": ["Beta"],
        },
        {
            "sentence_id": "2:0",
            "passage_id": "2",
            "passage_title": "Bridge Source",
            "sentence_index": 0,
            "text": "The bridge sentence contains Alpha and Beta.",
            "entities": ["Alpha", "Beta"],
        },
    ]
    sentence_embeddings = np.eye(3, dtype=np.float32)
    embedding_model = FakeEmbeddingModel(
        {
            "Question 0": np.array([1.0, 0.0, 0.0], dtype=np.float32),
            "Question 1": np.array([0.0, 1.0, 0.0], dtype=np.float32),
            "Question 2": np.array([0.0, 0.0, 1.0], dtype=np.float32),
        }
    )
    sample = {
        "sample_index": 0,
        "id": "q0",
        "question": "Question",
        "supporting_paragraphs": [],
        "supporting_titles": ["Alpha Source", "Watt Source", "Bridge Source"],
    }
    subquestions = [
        {"subquestion_index": 0, "question": "Question 0"},
        {"subquestion_index": 1, "question": "Question 1"},
        {"subquestion_index": 2, "question": "Question 2"},
    ]

    default_limit = build_question_entity_sets(
        sample,
        subquestions,
        sentence_records,
        sentence_embeddings,
        embedding_model,
        entity_frequencies={
            "Alpha": {"sentence_frequency": 1},
            "Beta": {"sentence_frequency": 1},
        },
        top_n_sentences_per_subquestion=[1, 1, 1],
        top_k_groups=5,
        disable_intra_subquestion_merge=True,
        use_entity_merge_budget=True,
        first_subquestion_query_instruction="",
        followup_subquestion_query_instruction="",
    )
    bridge_two_components = build_question_entity_sets(
        sample,
        subquestions,
        sentence_records,
        sentence_embeddings,
        embedding_model,
        entity_frequencies={
            "Alpha": {"sentence_frequency": 1},
            "Beta": {"sentence_frequency": 1},
        },
        top_n_sentences_per_subquestion=[1, 1, 1],
        top_k_groups=5,
        disable_intra_subquestion_merge=True,
        use_entity_merge_budget=True,
        max_previous_components_per_current_sentence=2,
        first_subquestion_query_instruction="",
        followup_subquestion_query_instruction="",
    )

    assert max(
        group["supporting_title_recall"]
        for group in default_limit["top_entity_groups"]
    ) == 2 / 3
    assert bridge_two_components["top_entity_groups"][0]["supporting_title_recall"] == 1.0


def test_budgeted_merge_candidate_iteration_preserves_previous_position_order():
    sentence_records = [
        {
            "sentence_id": "0:0",
            "passage_id": "0",
            "passage_title": "Alpha Source",
            "sentence_index": 0,
            "text": "Alpha appears in the first source.",
            "entities": ["Alpha"],
        },
        {
            "sentence_id": "1:0",
            "passage_id": "1",
            "passage_title": "Beta Source",
            "sentence_index": 0,
            "text": "Beta appears in the second source.",
            "entities": ["Beta"],
        },
        {
            "sentence_id": "2:0",
            "passage_id": "2",
            "passage_title": "Bridge Source",
            "sentence_index": 0,
            "text": "The bridge sentence contains Beta and Alpha.",
            "entities": ["Beta", "Alpha"],
        },
    ]
    sentence_embeddings = np.eye(3, dtype=np.float32)
    embedding_model = FakeEmbeddingModel(
        {
            "Question 0": np.array([1.0, 0.0, 0.0], dtype=np.float32),
            "Question 1": np.array([0.0, 1.0, 0.0], dtype=np.float32),
            "Question 2": np.array([0.0, 0.0, 1.0], dtype=np.float32),
        }
    )
    sample = {
        "sample_index": 0,
        "id": "q0",
        "question": "Question",
        "supporting_paragraphs": [],
        "supporting_titles": ["Alpha Source", "Beta Source", "Bridge Source"],
    }
    subquestions = [
        {"subquestion_index": 0, "question": "Question 0"},
        {"subquestion_index": 1, "question": "Question 1"},
        {"subquestion_index": 2, "question": "Question 2"},
    ]

    result = build_question_entity_sets(
        sample,
        subquestions,
        sentence_records,
        sentence_embeddings,
        embedding_model,
        entity_frequencies={
            "Alpha": {"sentence_frequency": 1},
            "Beta": {"sentence_frequency": 1},
        },
        top_n_sentences_per_subquestion=[1, 1, 1],
        top_k_groups=5,
        disable_intra_subquestion_merge=True,
        use_entity_merge_budget=True,
        max_previous_components_per_current_sentence=1,
        first_subquestion_query_instruction="",
        followup_subquestion_query_instruction="",
    )

    group_titles = [set(group["titles"]) for group in result["top_entity_groups"]]

    assert {"Alpha Source", "Bridge Source"} in group_titles
    assert {"Beta Source", "Bridge Source"} not in group_titles


def test_dynamic_top_n_by_placeholder_uses_placeholder_presence():
    assert (
        resolve_subquestion_top_n(
            [100, 6000],
            0,
            question_text="Who founded Example?",
            dynamic_by_placeholder=True,
        )
        == 100
    )
    assert (
        resolve_subquestion_top_n(
            [100, 6000],
            1,
            question_text="Where was #1 founded?",
            dynamic_by_placeholder=True,
        )
        == 6000
    )
    assert (
        resolve_subquestion_top_n(
            [100, 6000],
            1,
            question_text="Where was #3 founded?",
            dynamic_by_placeholder=True,
        )
        == 100
    )


def test_non_retrieval_subquestion_top_n_overrides_aggregate_label():
    assert (
        resolve_subquestion_top_n(
            [100, 6000],
            2,
            question_text="Which is earlier, #1 or #2?",
            dynamic_by_placeholder=True,
            retrieval_required=False,
            non_retrieval_top_n=0,
        )
        == 0
    )


def test_non_retrieval_subquestion_top_n_does_not_override_missing_label():
    assert (
        resolve_subquestion_top_n(
            [100, 6000],
            2,
            question_text="Which is earlier, #1 or #2?",
            dynamic_by_placeholder=True,
            retrieval_required=True,
            non_retrieval_top_n=0,
        )
        == 6000
    )


def test_prepare_payload_uses_zero_top_n_for_labeled_aggregate():
    sentence_records = [
        {
            "sentence_id": "0:0",
            "passage_id": "0",
            "passage_title": "Doc",
            "sentence_index": 0,
            "text": "Doc text.",
            "entities": ["Doc"],
        }
    ]
    sentence_embeddings = np.array([[1.0, 0.0]], dtype=np.float32)
    embedding_model = FakeEmbeddingModel({})
    subquestions = [
        {
            "subquestion_index": 2,
            "question": "Which is earlier, #1 or #2?",
            "type": "aggregate",
            "retrieval_required": False,
        }
    ]

    payload = prepare_question_retrieval_payload(
        subquestions,
        sentence_records,
        sentence_embeddings,
        embedding_model,
        top_n_sentences_per_subquestion=[100, 6000],
        dynamic_top_n_sentences_by_placeholder=True,
        non_retrieval_subquestion_top_n=0,
        first_subquestion_query_instruction="",
        followup_subquestion_query_instruction="",
    )

    assert payload["sentence_ids_by_subquestion"] == [[]]
    assert payload["subquestion_results"][0]["top_n_sentences"] == 0
    assert payload["subquestion_results"][0]["retrieval_required"] is False


def test_prepare_batched_payload_uses_zero_top_n_for_labeled_aggregate():
    sample = {"sample_index": 0, "id": "q0", "question": "Question"}
    subquestions = [
        {
            "subquestion_index": 2,
            "question": "Which is earlier, #1 or #2?",
            "type": "aggregate",
            "retrieval_required": False,
        }
    ]
    sentence_records = [
        {
            "sentence_id": "0:0",
            "passage_id": "0",
            "passage_title": "Doc",
            "sentence_index": 0,
            "text": "Doc text.",
            "entities": ["Doc"],
        }
    ]
    sentence_embeddings = np.array([[1.0, 0.0]], dtype=np.float32)
    embedding_model = FakeEmbeddingModel({})

    payloads = prepare_question_retrieval_payloads_batched(
        [(sample, subquestions)],
        sentence_records,
        sentence_embeddings,
        embedding_model,
        top_n_sentences_per_subquestion=[100, 6000],
        dynamic_top_n_sentences_by_placeholder=True,
        non_retrieval_subquestion_top_n=0,
        first_subquestion_query_instruction="",
        followup_subquestion_query_instruction="",
        query_batch_size=1,
    )

    assert payloads[0]["sentence_ids_by_subquestion"] == [[]]
    assert payloads[0]["subquestion_results"][0]["top_n_sentences"] == 0
    assert payloads[0]["subquestion_results"][0]["retrieval_required"] is False


def test_entity_expansion_merge_connects_expanded_entity_fallback():
    sentence_records = [
        {
            "sentence_id": "0:0",
            "passage_id": "0",
            "passage_title": "James Watt",
            "sentence_index": 0,
            "text": "James Watt improved the engine.",
            "entities": ["James Watt"],
            "expanded_entities": ["James Watt"],
        },
        {
            "sentence_id": "1:0",
            "passage_id": "1",
            "passage_title": "Watt",
            "sentence_index": 0,
            "text": "Watt worked on steam power.",
            "entities": ["Watt"],
            "expanded_entities": ["Watt", "James Watt"],
            "entity_expansions": [{"mention": "Watt", "expanded": "James Watt"}],
        },
    ]
    sentence_embeddings = np.eye(2, dtype=np.float32)
    embedding_model = FakeEmbeddingModel(
        {
            "Question 0": np.array([1.0, 0.0], dtype=np.float32),
            "Question 1": np.array([0.0, 1.0], dtype=np.float32),
        }
    )
    sample = {
        "sample_index": 0,
        "id": "q0",
        "question": "Question",
        "supporting_paragraphs": [],
        "supporting_titles": ["James Watt", "Watt"],
    }
    subquestions = [
        {"subquestion_index": 0, "question": "Question 0"},
        {"subquestion_index": 1, "question": "Question 1"},
    ]

    without_expansion = build_question_entity_sets(
        sample,
        subquestions,
        sentence_records,
        sentence_embeddings,
        embedding_model,
        top_n_sentences_per_subquestion=[1, 1],
        top_k_groups=5,
        disable_intra_subquestion_merge=True,
        first_subquestion_query_instruction="",
        followup_subquestion_query_instruction="",
    )
    with_expansion = build_question_entity_sets(
        sample,
        subquestions,
        sentence_records,
        sentence_embeddings,
        embedding_model,
        top_n_sentences_per_subquestion=[1, 1],
        top_k_groups=5,
        disable_intra_subquestion_merge=True,
        advanced_entity_merge="expansion",
        first_subquestion_query_instruction="",
        followup_subquestion_query_instruction="",
    )

    assert max(
        group["supporting_title_recall"]
        for group in without_expansion["top_entity_groups"]
    ) == 0.5
    assert with_expansion["top_entity_groups"][0]["supporting_title_recall"] == 1.0


def test_entity_expansion_merge_does_not_preempt_exact_candidate():
    sentence_records = [
        {
            "sentence_id": "0:0",
            "passage_id": "0",
            "passage_title": "Expanded Previous",
            "sentence_index": 0,
            "text": "James Watt appears first.",
            "entities": ["James Watt"],
            "expanded_entities": ["James Watt"],
        },
        {
            "sentence_id": "1:0",
            "passage_id": "1",
            "passage_title": "Exact Previous",
            "sentence_index": 0,
            "text": "Alpha appears second.",
            "entities": ["Alpha"],
            "expanded_entities": ["Alpha"],
        },
        {
            "sentence_id": "2:0",
            "passage_id": "2",
            "passage_title": "Current",
            "sentence_index": 0,
            "text": "Alpha and Watt appear together.",
            "entities": ["Alpha", "Watt"],
            "expanded_entities": ["Alpha", "Watt", "James Watt"],
            "entity_expansions": [{"mention": "Watt", "expanded": "James Watt"}],
        },
    ]
    sentence_embeddings = np.eye(3, dtype=np.float32)
    embedding_model = FakeEmbeddingModel(
        {
            "Question 0": np.array([1.0, 0.0, 0.0], dtype=np.float32),
            "Question 1": np.array([0.0, 1.0, 0.0], dtype=np.float32),
            "Question 2": np.array([0.0, 0.0, 1.0], dtype=np.float32),
        }
    )
    sample = {
        "sample_index": 0,
        "id": "q0",
        "question": "Question",
        "supporting_paragraphs": [],
        "supporting_titles": ["Exact Previous", "Current"],
    }
    subquestions = [
        {"subquestion_index": 0, "question": "Question 0"},
        {"subquestion_index": 1, "question": "Question 1"},
        {"subquestion_index": 2, "question": "Question 2"},
    ]

    result = build_question_entity_sets(
        sample,
        subquestions,
        sentence_records,
        sentence_embeddings,
        embedding_model,
        top_n_sentences_per_subquestion=[1, 1, 1],
        top_k_groups=5,
        disable_intra_subquestion_merge=True,
        use_entity_merge_budget=True,
        advanced_entity_merge="expansion",
        first_subquestion_query_instruction="",
        followup_subquestion_query_instruction="",
    )

    assert result["top_entity_groups"][0]["supporting_title_recall"] == 1.0
    assert result["top_entity_groups"][0]["titles"] == ["Current", "Exact Previous"]


def test_entity_expansion_merge_fallback_when_exact_candidate_does_not_merge():
    sentence_records = [
        {
            "sentence_id": "0:0",
            "passage_id": "0",
            "passage_title": "Exact Component",
            "sentence_index": 0,
            "text": "Common appears first.",
            "entities": ["Common"],
            "expanded_entities": ["Common"],
        },
        {
            "sentence_id": "1:0",
            "passage_id": "1",
            "passage_title": "Expanded Component",
            "sentence_index": 0,
            "text": "Expanded Name appears second.",
            "entities": ["Expanded Name"],
            "expanded_entities": ["Expanded Name"],
        },
        {
            "sentence_id": "2:0",
            "passage_id": "2",
            "passage_title": "Exact Consumer",
            "sentence_index": 0,
            "text": "Common consumes the exact component merge budget.",
            "entities": ["Common"],
            "expanded_entities": ["Common"],
        },
        {
            "sentence_id": "3:0",
            "passage_id": "3",
            "passage_title": "Current",
            "sentence_index": 0,
            "text": "Common and Short appear together.",
            "entities": ["Common", "Short"],
            "expanded_entities": ["Common", "Short", "Expanded Name"],
            "entity_expansions": [{"mention": "Short", "expanded": "Expanded Name"}],
        },
    ]
    sentence_embeddings = np.eye(4, dtype=np.float32)
    embedding_model = FakeEmbeddingModel(
        {
            "Question 0": np.array([1.0, 1.0, 0.0, 0.0], dtype=np.float32),
            "Question 1": np.array([0.0, 0.0, 1.0, 1.0], dtype=np.float32),
        }
    )
    sample = {
        "sample_index": 0,
        "id": "q0",
        "question": "Question",
        "supporting_paragraphs": [],
        "supporting_titles": ["Current", "Expanded Component"],
    }
    subquestions = [
        {"subquestion_index": 0, "question": "Question 0"},
        {"subquestion_index": 1, "question": "Question 1"},
    ]

    result = build_question_entity_sets(
        sample,
        subquestions,
        sentence_records,
        sentence_embeddings,
        embedding_model,
        entity_frequencies={
            "Common": {"sentence_frequency": 3},
            "Short": {"sentence_frequency": 1},
            "Expanded Name": {"sentence_frequency": 1},
            "expanded:Expanded Name": {"sentence_frequency": 1},
        },
        top_n_sentences_per_subquestion=[2, 2],
        top_k_groups=5,
        disable_intra_subquestion_merge=True,
        use_entity_merge_budget=True,
        max_cross_subquestion_merges_per_component=1,
        advanced_entity_merge="expansion",
        first_subquestion_query_instruction="",
        followup_subquestion_query_instruction="",
    )

    matching_groups = [
        group
        for group in result["top_entity_groups"]
        if group["titles"] == ["Current", "Expanded Component"]
    ]
    assert matching_groups
    assert matching_groups[0]["supporting_title_recall"] == 1.0


def test_group_candidate_sort_key_prefers_layer_rank_over_group_size():
    compact_high_rank_group = {
        "activated_sentence_count": 2,
        "avg_retrieval_score": 0.7,
        "entity_count": 2,
        "entities": ["A"],
        "titles": ["Gold A", "Gold B"],
        "sentences": [
            {
                "sentence_id": "0",
                "retrieval_rank": 1,
                "retrieval_score": 0.9,
                "retrieval_subquestion_indices": [0],
            },
            {
                "sentence_id": "1",
                "retrieval_rank": 1,
                "retrieval_score": 0.8,
                "retrieval_subquestion_indices": [1],
            },
        ],
    }
    large_low_rank_group = {
        "activated_sentence_count": 10,
        "avg_retrieval_score": 0.8,
        "entity_count": 10,
        "entities": ["B"],
        "titles": ["Noise"],
        "sentences": [
            {
                "sentence_id": str(index),
                "retrieval_rank": 100 + index,
                "retrieval_score": 0.8,
                "retrieval_subquestion_indices": [index % 2],
            }
            for index in range(10)
        ],
    }
    missing_layer_group = {
        "activated_sentence_count": 1,
        "avg_retrieval_score": 0.95,
        "entity_count": 1,
        "entities": ["C"],
        "titles": ["One Hop"],
        "sentences": [
            {
                "sentence_id": "single",
                "retrieval_rank": 1,
                "retrieval_score": 0.95,
                "retrieval_subquestion_indices": [0],
            }
        ],
    }

    groups = [large_low_rank_group, missing_layer_group, compact_high_rank_group]
    groups.sort(key=group_candidate_sort_key)

    assert groups == [
        compact_high_rank_group,
        large_low_rank_group,
        missing_layer_group,
    ]


@pytest.mark.parametrize(
    ("rank", "score", "subquestion_indices"),
    [
        (3, 0.75, [0]),
        (3, 0.75, [0, 1, 1]),
        (None, 0.75, [0, 1]),
        (3, None, [0, 1]),
        (None, None, []),
    ],
)
def test_singleton_group_sort_candidate_matches_materialized_group_key(
    rank,
    score,
    subquestion_indices,
):
    record = {
        "sentence_id": "single",
        "passage_id": "0",
        "passage_title": "Title",
        "sentence_index": 0,
        "text": "Evidence.",
        "entities": ["Beta", "Alpha", "Beta"],
        "retrieval_rank": rank,
        "retrieval_score": score,
        "retrieval_subquestion_indices": subquestion_indices,
    }
    records = {record["sentence_id"]: record}

    candidate = collect_sentence_group_sort_candidate(["single"], records)
    materialized = collect_sentence_group_details(["single"], records)

    assert candidate["_sort_key"] == group_candidate_sort_key(materialized)


def test_question_anchored_group_sort_prioritizes_exact_question_matches():
    anchored = {
        "question_entity_matches": ["Film A"],
        "covered_subquestion_count": 1,
        "layer_rank_score": 0.5,
        "avg_layer_score": 0.5,
        "activated_sentence_count": 1,
        "avg_retrieval_score": 0.5,
        "entity_count": 1,
        "entities": ["Film A"],
        "titles": ["Film A"],
    }
    unanchored = {
        "covered_subquestion_count": 2,
        "layer_rank_score": 1.0,
        "avg_layer_score": 0.8,
        "activated_sentence_count": 2,
        "avg_retrieval_score": 0.8,
        "entity_count": 2,
        "entities": ["Other"],
        "titles": ["Other A", "Other B"],
    }

    groups = [unanchored, anchored]
    groups.sort(key=entity_set_retrieval.question_anchored_group_candidate_sort_key)

    assert groups == [anchored, unanchored]


def test_stable_top_n_groups_matches_full_sort_prefix_with_duplicate_keys():
    groups = [
        {"id": index, "rank": rank}
        for index, rank in enumerate([3, 1, 2, 1, 1, 3, 2, 1, 2, 3])
    ]

    selected = stable_top_n_groups(groups, 4, key=lambda group: group["rank"])

    assert selected == sorted(groups, key=lambda group: group["rank"])[:4]
    assert [group["id"] for group in selected] == [1, 3, 4, 7]


def test_compress_large_group_by_subquestion_top_n_keeps_top_sentences_per_layer():
    group = {
        "entities": ["A", "B", "C", "D"],
        "entity_count": 4,
        "activated_sentence_count": 4,
        "titles": ["Doc A", "Doc B", "Doc C", "Doc D"],
        "sentences": [
            {
                "sentence_id": "a",
                "passage_id": "0",
                "passage_title": "Doc A",
                "sentence_index": 0,
                "text": "Layer 0 best.",
                "entities": ["A"],
                "retrieval_rank": 1,
                "retrieval_score": 0.9,
                "retrieval_subquestion_indices": [0],
            },
            {
                "sentence_id": "b",
                "passage_id": "1",
                "passage_title": "Doc B",
                "sentence_index": 0,
                "text": "Layer 0 lower.",
                "entities": ["B"],
                "retrieval_rank": 2,
                "retrieval_score": 0.8,
                "retrieval_subquestion_indices": [0],
            },
            {
                "sentence_id": "c",
                "passage_id": "2",
                "passage_title": "Doc C",
                "sentence_index": 0,
                "text": "Layer 1 best.",
                "entities": ["C"],
                "retrieval_rank": 1,
                "retrieval_score": 0.7,
                "retrieval_subquestion_indices": [1],
            },
            {
                "sentence_id": "d",
                "passage_id": "3",
                "passage_title": "Doc D",
                "sentence_index": 0,
                "text": "Layer 1 lower.",
                "entities": ["D"],
                "retrieval_rank": 2,
                "retrieval_score": 0.6,
                "retrieval_subquestion_indices": [1],
            },
        ],
        "avg_retrieval_score": 0.75,
        "max_retrieval_score": 0.9,
        "min_retrieval_score": 0.6,
        "candidate_rank": 3,
        "rerank_rank": 1,
        "rerank_score": 0.5,
    }

    compressed = compress_large_group_by_subquestion_top_n(
        group,
        supporting_titles=["Doc A", "Doc C", "Doc D"],
        top_n_per_subquestion=1,
        min_titles=2,
    )

    assert compressed["compressed"] is True
    assert compressed["candidate_rank"] == 3
    assert compressed["rerank_rank"] == 1
    assert compressed["rerank_score"] == 0.5
    assert compressed["activated_sentence_count"] == 2
    assert compressed["titles"] == ["Doc A", "Doc C"]
    assert [sentence["sentence_id"] for sentence in compressed["sentences"]] == [
        "a",
        "c",
    ]
    assert compressed["supporting_title_recall"] == 2 / 3
    assert compressed["compression"]["original_title_count"] == 4
    assert compressed["compression"]["original_sentence_count"] == 4
    assert compressed["compression"]["selected_subquestion_indices"] == [0, 1]


def test_compress_large_group_by_subquestion_top_n_leaves_small_group_unchanged():
    group = {
        "activated_sentence_count": 1,
        "titles": ["Doc A"],
        "sentences": [],
    }

    compressed = compress_large_group_by_subquestion_top_n(
        group,
        top_n_per_subquestion=1,
        min_titles=2,
        min_sentences=10,
    )

    assert compressed is group


def test_alias_closure_does_not_alone_trigger_large_group_compression():
    sentences = [
        {
            "sentence_id": str(index),
            "passage_title": f"Doc {index}",
            "entities": [f"Entity {index}"],
            "retrieval_rank": index + 1,
            "retrieval_score": 1.0 / (index + 1),
            "retrieval_subquestion_indices": [0],
        }
        for index in range(3)
    ]
    sentences[-1]["entity_title_closure_alias"] = True
    group = {
        "activated_sentence_count": 3,
        "titles": ["Doc 0", "Doc 1", "Doc 2"],
        "sentences": sentences,
    }

    compressed = compress_large_group_by_subquestion_top_n(
        group,
        top_n_per_subquestion=1,
        min_titles=2,
        min_sentences=2,
    )

    assert compressed is group


def test_question_worker_disables_cyclic_gc(monkeypatch):
    calls = []
    config = {"worker": "config"}
    monkeypatch.setattr(entity_set_retrieval.gc, "disable", lambda: calls.append(True))
    monkeypatch.setattr(entity_set_retrieval, "_QUESTION_WORKER_CONFIG", None)

    entity_set_retrieval.init_question_worker(config)

    assert calls == [True]
    assert entity_set_retrieval._QUESTION_WORKER_CONFIG is config
