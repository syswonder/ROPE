from src.preprocess_graph import (
    build_entity_frequencies,
    cache_paths,
    corpus_fingerprint,
    extract_sentence_records,
    extract_question_entities,
    extract_title_entities,
    load_corpus,
    normalize_entity,
    preprocess_dataset,
    write_json,
)


class FakeEntity:
    def __init__(self, text, label):
        self.text = text
        self.label_ = label


class FakeDoc:
    def __init__(self, entities):
        self.ents = entities


class FakeNLP:
    def __init__(self, docs):
        self.docs = docs
        self.offset = 0

    def pipe(self, texts, batch_size=32):
        end = self.offset + len(texts)
        assert end <= len(self.docs)
        docs = self.docs[self.offset : end]
        self.offset = end
        return iter(docs)


def test_build_entity_frequencies_counts_sentence_frequency():
    sentence_records = [
        {
            "sentence_id": "0:0",
            "passage_id": "0",
            "passage_title": "A",
            "sentence_index": 0,
            "text": "Alice met Bob.",
            "entities": ["Alice", "Bob"],
        },
        {
            "sentence_id": "0:1",
            "passage_id": "0",
            "passage_title": "A",
            "sentence_index": 1,
            "text": "Alice met Carol.",
            "entities": ["Alice", "Carol"],
        },
        {
            "sentence_id": "1:0",
            "passage_id": "1",
            "passage_title": "B",
            "sentence_index": 0,
            "text": "Bob met Carol.",
            "entities": ["Bob", "Carol"],
        },
    ]

    frequencies = build_entity_frequencies(sentence_records)

    assert frequencies == {
        "Alice": {"sentence_frequency": 2, "passage_frequency": 1},
        "Bob": {"sentence_frequency": 2, "passage_frequency": 2},
        "Carol": {"sentence_frequency": 2, "passage_frequency": 2},
    }


def test_normalize_entity_removes_articles_and_possessive_only():
    assert normalize_entity("the United States Geological Survey") == (
        "United States Geological Survey"
    )
    assert normalize_entity("United States Navy's") == "United States Navy"
    assert normalize_entity("U.S. Navy’s") == "U.S. Navy"
    assert normalize_entity("Navy SEALs") == "Navy SEALs"


def test_normalize_entity_can_preserve_spacy_surface():
    assert normalize_entity("the  United States Navy's", normalize=False) == (
        "the United States Navy's"
    )


def test_extract_question_entities_filters_and_deduplicates():
    questions = [
        {
            "sample_index": 0,
            "id": "q0",
            "question": "Which film was directed earlier, The A or The B?",
        }
    ]
    nlp = FakeNLP(
        [
            FakeDoc(
                [
                    FakeEntity("The A", "WORK_OF_ART"),
                    FakeEntity("The B", "WORK_OF_ART"),
                    FakeEntity("1910", "CARDINAL"),
                    FakeEntity("The A", "WORK_OF_ART"),
                ]
            )
        ]
    )

    question_entities = extract_question_entities(questions, nlp)

    assert question_entities == {"q0": ["A", "B"]}


def test_extract_title_entities_filters_and_deduplicates():
    nlp = FakeNLP(
        [
            FakeDoc(
                [
                    FakeEntity("The Film A", "WORK_OF_ART"),
                    FakeEntity("2020", "CARDINAL"),
                    FakeEntity("The Film A", "WORK_OF_ART"),
                ]
            )
        ]
    )

    title_entities = extract_title_entities(["The Film A"], nlp)

    assert title_entities == {"The Film A": ["Film A"]}


def test_extract_sentence_records_adds_title_entities(monkeypatch):
    passages = [
        {
            "passage_id": "0",
            "title": "Film A",
            "text": "Film A was directed by Director A.",
        }
    ]
    monkeypatch.setattr(
        "src.preprocess_graph.extract_title_entities",
        lambda titles, nlp, batch_size, normalize_spacy_entities: {"Film A": ["Film A"]},
    )

    class FakeSent:
        start_char = 0
        end_char = 32
        text = "Film A was directed by Director A."

    class FakeSentenceEntity(FakeEntity):
        @property
        def sent(self):
            return FakeSent()

    class FakeSentenceDoc:
        ents = [FakeSentenceEntity("Director A", "PERSON")]
        sents = [FakeSent()]

    records, passage_entities = extract_sentence_records(
        passages,
        FakeNLP([FakeSentenceDoc()]),
    )

    assert records[0]["entities"] == ["Director A"]
    assert records[0]["title_entities"] == ["Film A"]
    assert passage_entities == {"0": ["Director A"]}


def test_load_corpus_accepts_medical_string_chunks(tmp_path):
    dataset_dir = tmp_path / "dataset"
    dataset_dir.mkdir()
    write_json(
        dataset_dir / "medical_corpus.json",
        ["0: First medical sentence. Second sentence."],
    )

    passages = load_corpus("medical", dataset_dir)

    assert passages == [
        {
            "passage_id": "0",
            "title": "Medical passage 0",
            "text": "First medical sentence. Second sentence.",
            "title_is_synthetic": True,
        }
    ]


def test_extract_sentence_records_skips_synthetic_title_entities(monkeypatch):
    passages = [
        {
            "passage_id": "0",
            "title": "Medical passage 0",
            "title_is_synthetic": True,
            "text": "Basal cell carcinoma is common.",
        }
    ]
    seen_titles = []
    monkeypatch.setattr(
        "src.preprocess_graph.extract_title_entities",
        lambda titles, nlp, batch_size, normalize_spacy_entities: seen_titles.extend(titles) or {},
    )

    class FakeSent:
        start_char = 0
        end_char = 33
        text = "Basal cell carcinoma is common."

    class FakeSentenceEntity(FakeEntity):
        @property
        def sent(self):
            return FakeSent()

    class FakeSentenceDoc:
        ents = [FakeSentenceEntity("Basal cell carcinoma", "DISEASE")]
        sents = [FakeSent()]

    records, _passage_entities = extract_sentence_records(
        passages,
        FakeNLP([FakeSentenceDoc()]),
    )

    assert seen_titles == []
    assert records[0]["title_is_synthetic"] is True
    assert records[0]["title_entities"] == []


def test_preprocess_dataset_extracts_question_entities_with_passages(tmp_path, monkeypatch):
    passages = [
        {
            "passage_id": "0",
            "title": "Film A",
            "text": "Film A was directed by Director A.",
        }
    ]
    questions = [
        {
            "sample_index": 0,
            "id": "q0",
            "question": "Which film was earlier, Film A or Film B?",
        }
    ]
    question_entities = {"q0": ["Film A", "Film B"]}
    monkeypatch.setattr(
        "src.preprocess_graph.extract_sentence_records",
        lambda passages, nlp, batch_size, normalize_spacy_entities: (
            [
                {
                    "sentence_id": "0:0",
                    "passage_id": "0",
                    "passage_title": "Film A",
                    "sentence_index": 0,
                    "text": "Film A was directed by Director A.",
                    "entities": ["Film A"],
                }
            ],
            {"0": ["Film A"]},
        ),
    )
    monkeypatch.setattr(
        "src.preprocess_graph.extract_question_entities",
        lambda questions, nlp, batch_size, normalize_spacy_entities: question_entities,
    )
    monkeypatch.setattr("src.preprocess_graph.load_spacy_model", lambda _: object())

    result = preprocess_dataset(
        dataset_name="dummy",
        cache_dir=tmp_path,
        spacy_model="fake_model",
        passages=passages,
        questions=questions,
        batch_size=8,
        force=True,
    )

    assert result["sentence_records"][0]["entities"] == ["Film A"]
    assert result["question_entities"] == question_entities


def test_preprocess_dataset_builds_question_entities_when_passage_cache_exists(
    tmp_path, monkeypatch
):
    passages = [
        {
            "passage_id": "0",
            "title": "Film A",
            "text": "Film A was directed by Director A.",
        }
    ]
    questions = [
        {
            "sample_index": 0,
            "id": "q0",
            "question": "Which film was earlier, Film A or Film B?",
        }
    ]
    paths = cache_paths("dummy", "fake_model", tmp_path, "raw")
    paths["root"].mkdir(parents=True, exist_ok=True)
    sentence_records = [
        {
            "sentence_id": "0:0",
            "passage_id": "0",
            "passage_title": "Film A",
            "sentence_index": 0,
            "text": "Film A was directed by Director A.",
            "entities": ["Film A"],
        }
    ]
    write_json(
        paths["metadata"],
        {
            "dataset_name": "dummy",
            "spacy_model": "fake_model",
            "corpus_tag": "raw",
            "corpus_fingerprint": corpus_fingerprint(passages),
            "passage_count": 1,
            "sentence_count": 1,
            "entity_count": 1,
            "normalize_spacy_entities": True,
        },
    )
    write_json(paths["sentences"], sentence_records)
    write_json(paths["entities"], {"0": ["Film A"]})
    write_json(
        paths["entity_frequencies"],
        {"Film A": {"sentence_frequency": 1, "passage_frequency": 1}},
    )
    question_entities = {"q0": ["Film A", "Film B"]}
    monkeypatch.setattr(
        "src.preprocess_graph.extract_question_entities",
        lambda questions, nlp, batch_size, normalize_spacy_entities: question_entities,
    )
    monkeypatch.setattr(
        "src.preprocess_graph.extract_title_entities",
        lambda titles, nlp, batch_size, normalize_spacy_entities: {"Film A": ["Film A"]},
    )
    monkeypatch.setattr("src.preprocess_graph.load_spacy_model", lambda _: object())

    result = preprocess_dataset(
        dataset_name="dummy",
        cache_dir=tmp_path,
        spacy_model="fake_model",
        passages=passages,
        questions=questions,
    )

    assert result["sentence_records"][0]["sentence_id"] == "0:0"
    assert result["sentence_records"][0]["entities"] == ["Film A"]
    assert result["question_entities"] == question_entities
