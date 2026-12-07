import json
from pathlib import Path


DATASET_MUSIQUE = "musique"
DATASET_HOTPOTQA = "hotpotqa"
DATASET_2WIKIMULTIHOPQA = "2wikimultihopqa"
DATASET_MEDICAL = "medical"


def read_json(path):
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def normalize_answer_aliases(sample):
    aliases = sample.get("answer_aliases") or []
    if isinstance(aliases, str):
        aliases = [aliases]
    return [alias for alias in aliases if alias]


def normalize_supporting_facts(supporting_facts):
    normalized = []
    for fact in supporting_facts or []:
        if isinstance(fact, dict):
            title = fact.get("title")
            sentence_index = fact.get("sentence_index", fact.get("sent_id"))
        elif isinstance(fact, (list, tuple)) and len(fact) >= 2:
            title, sentence_index = fact[0], fact[1]
        else:
            continue
        normalized.append(
            {
                "title": title,
                "sentence_index": sentence_index,
            }
        )
    return normalized


def titles_from_supporting_facts(supporting_facts):
    return sorted(
        {
            fact["title"]
            for fact in normalize_supporting_facts(supporting_facts)
            if fact.get("title")
        }
    )


class DatasetAdapter:
    name = None
    aliases = ()
    default_path = None
    evidence_level = "title"

    def load_questions(self, dataset_path=None):
        raise NotImplementedError


class MusiqueAdapter(DatasetAdapter):
    name = DATASET_MUSIQUE
    default_path = "dataset/musique.json"

    def load_questions(self, dataset_path=None):
        path = Path(dataset_path or self.default_path)
        if not path.exists():
            raise FileNotFoundError(f"Musique dataset file not found: {path}")

        samples = read_json(path)
        questions = []
        for sample_idx, sample in enumerate(samples):
            paragraph_idx_to_title = {
                paragraph["idx"]: paragraph["title"]
                for paragraph in sample["paragraphs"]
            }
            supporting_paragraphs = [
                {
                    "idx": paragraph["idx"],
                    "title": paragraph["title"],
                }
                for paragraph in sample["paragraphs"]
                if paragraph.get("is_supporting") is True
            ]
            questions.append(
                {
                    "dataset_name": self.name,
                    "sample_index": sample_idx,
                    "id": sample["id"],
                    "question": sample["question"],
                    "question_decomposition": sample["question_decomposition"],
                    "paragraph_idx_to_title": paragraph_idx_to_title,
                    "answer": sample.get("answer"),
                    "answer_aliases": normalize_answer_aliases(sample),
                    "supporting_paragraphs": supporting_paragraphs,
                    "supporting_facts": [],
                    "supporting_titles": sorted(
                        {paragraph["title"] for paragraph in supporting_paragraphs}
                    ),
                    "raw_sample": sample,
                }
            )
        return questions


class HotpotQAAdapter(DatasetAdapter):
    name = DATASET_HOTPOTQA
    aliases = ("hotpot",)
    default_path = "dataset/hotpotqa.json"

    def load_questions(self, dataset_path=None):
        path = Path(dataset_path or self.default_path)
        if not path.exists():
            raise FileNotFoundError(f"HotpotQA dataset file not found: {path}")

        samples = read_json(path)
        questions = []
        for sample_idx, sample in enumerate(samples):
            supporting_facts = normalize_supporting_facts(
                sample.get("supporting_facts", [])
            )
            questions.append(
                {
                    "dataset_name": self.name,
                    "sample_index": sample_idx,
                    "id": sample.get("_id", sample.get("id", str(sample_idx))),
                    "question": sample["question"],
                    "answer": sample.get("answer"),
                    "answer_aliases": normalize_answer_aliases(sample),
                    "supporting_paragraphs": [],
                    "supporting_facts": supporting_facts,
                    "supporting_titles": titles_from_supporting_facts(
                        supporting_facts
                    ),
                    "metadata": {
                        "type": sample.get("type"),
                        "level": sample.get("level"),
                    },
                    "raw_sample": sample,
                }
            )
        return questions


class TwoWikiMultihopQAAdapter(DatasetAdapter):
    name = DATASET_2WIKIMULTIHOPQA
    aliases = ("2wiki", "twowiki")
    default_path = "dataset/2wikimultihopqa.json"

    def load_questions(self, dataset_path=None):
        path = Path(dataset_path or self.default_path)
        if not path.exists():
            raise FileNotFoundError(
                f"2WikiMultiHopQA dataset file not found: {path}"
            )

        samples = read_json(path)
        questions = []
        for sample_idx, sample in enumerate(samples):
            supporting_facts = normalize_supporting_facts(
                sample.get("supporting_facts", [])
            )
            questions.append(
                {
                    "dataset_name": self.name,
                    "sample_index": sample_idx,
                    "id": sample.get("_id", sample.get("id", str(sample_idx))),
                    "question": sample["question"],
                    "answer": sample.get("answer"),
                    "answer_aliases": normalize_answer_aliases(sample),
                    "supporting_paragraphs": [],
                    "supporting_facts": supporting_facts,
                    "supporting_titles": titles_from_supporting_facts(
                        supporting_facts
                    ),
                    "evidences": sample.get("evidences", []),
                    "evidences_id": sample.get("evidences_id", []),
                    "metadata": {
                        "type": sample.get("type"),
                        "answer_id": sample.get("answer_id"),
                        "entity_ids": sample.get("entity_ids"),
                    },
                    "raw_sample": sample,
                }
            )
        return questions


class MedicalAdapter(DatasetAdapter):
    name = DATASET_MEDICAL
    default_path = "dataset/medical.json"
    evidence_level = "sentence"

    def load_questions(self, dataset_path=None):
        path = Path(dataset_path or self.default_path)
        if not path.exists():
            raise FileNotFoundError(f"Medical dataset file not found: {path}")

        samples = read_json(path)
        questions = []
        for sample_idx, sample in enumerate(samples):
            questions.append(
                {
                    "dataset_name": self.name,
                    "sample_index": sample_idx,
                    "id": sample.get("id", str(sample_idx)),
                    "question": sample["question"],
                    "answer": sample.get("answer"),
                    "answer_aliases": normalize_answer_aliases(sample),
                    "supporting_paragraphs": [],
                    "supporting_facts": [],
                    "supporting_titles": [],
                    "supporting_sentences": [
                        evidence
                        for evidence in sample.get("evidence", [])
                        if evidence
                    ],
                    "evidence_relations": sample.get("evidence_relations"),
                    "metadata": {
                        "source": sample.get("source"),
                        "question_type": sample.get("question_type"),
                    },
                    "raw_sample": sample,
                }
            )
        return questions


_ADAPTERS = [
    MusiqueAdapter(),
    HotpotQAAdapter(),
    TwoWikiMultihopQAAdapter(),
    MedicalAdapter(),
]

DATASET_ADAPTERS = {}
for adapter in _ADAPTERS:
    DATASET_ADAPTERS[adapter.name] = adapter
    for alias in adapter.aliases:
        DATASET_ADAPTERS[alias] = adapter


def get_dataset_adapter(dataset_name):
    try:
        return DATASET_ADAPTERS[dataset_name]
    except KeyError as exc:
        supported = ", ".join(sorted(DATASET_ADAPTERS))
        raise ValueError(
            f"Unsupported dataset_name {dataset_name!r}. Supported names: {supported}"
        ) from exc


def load_questions(dataset_name, dataset_path=None):
    return get_dataset_adapter(dataset_name).load_questions(dataset_path)
