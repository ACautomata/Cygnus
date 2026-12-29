import unittest
import pytest

from cygnus.adapters.datasets import (
    CommonsenseQaRowMapper,
    DatasetSpec,
    GpqaRowMapper,
    Gsm8kRowMapper,
    HotpotQaRowMapper,
    HuggingFaceDatasetLoader,
    PlainRowMapper,
    RowMapperCatalog,
    TriviaQaRowMapper,
)


class RowExamples:
    """Builds upstream rows that mirror the public benchmark schemas."""

    def gsm8k(self):
        return {
            "question": "Natalia sold clips to 48 friends in April.",
            "answer": (
                "She sold half as many in May.\n"
                "48 / 2 = 24\nTotal = 48 + 24 = 72.\n#### 72"
            ),
        }

    def gpqa(self):
        return {
            "Question": "Which particle mediates the strong force?",
            "Correct Answer": "gluon",
            "Incorrect Answer 1": "photon",
            "Incorrect Answer 2": "W boson",
            "Incorrect Answer 3": "graviton",
        }

    def commonsenseqa(self):
        return {
            "id": "q1",
            "question": "Where would you put a book?",
            "choices": {
                "label": ["A", "B", "C", "D", "E"],
                "text": ["shelf", "oven", "pool", "tree", "road"],
            },
            "answerKey": "C",
        }

    def hotpotqa(self):
        return {
            "question": "Which film did the director of Film X make next?",
            "answer": "Film Y",
            "context": {
                "title": [
                    "Support 1",
                    "Support 2",
                    "Distract 1",
                    "Distract 2",
                    "Distract 3",
                ],
                "sentences": [
                    ["Supporting sentence one."],
                    ["Supporting sentence two."],
                    ["Distractor one."],
                    ["Distractor two."],
                    ["Distractor three."],
                ],
            },
            "supporting_facts": {
                "title": ["Support 1", "Support 2"],
                "sent_id": [0, 0],
            },
        }

    def triviaqa(self, aliases):
        return {
            "question": "Who wrote the novel?",
            "answer": {"aliases": aliases, "value": aliases[0]},
        }


class TestDatasetRows(unittest.TestCase):

    def test_gsm8k_keeps_the_question_and_reads_the_final_answer(self):
        rows = RowExamples()
        example = Gsm8kRowMapper().map(rows.gsm8k(), "GSM8K:0")

        assert example is not None
        assert example.example_id == "GSM8K:0"
        assert example.question.startswith("Natalia sold clips")
        assert example.gold_answer == "72"

    def test_gpqa_formats_the_four_options_and_the_correct_option(self):
        rows = RowExamples()
        mapper = GpqaRowMapper(seed=42)
        example = mapper.map(rows.gpqa(), "GPQA:0")

        assert example is not None
        for text in ["gluon", "photon", "W boson", "graviton"]:
            assert any(
                f"{label}) {text}" in example.question for label in "ABCD"
            )
        assert example.gold_answer.startswith("Option ")
        assert "[gluon]" in example.gold_answer
        letter = example.gold_answer[len("Option ")]
        assert f"{letter}) gluon" in example.question

    def test_gpqa_shuffle_is_stable_for_the_same_example_id(self):
        rows = RowExamples()
        mapper = GpqaRowMapper(seed=42)

        first = mapper.map(rows.gpqa(), "GPQA:7")
        second = mapper.map(rows.gpqa(), "GPQA:7")

        assert first == second

    def test_commonsenseqa_formats_choices_and_maps_the_answer_key(self):
        rows = RowExamples()
        example = CommonsenseQaRowMapper().map(rows.commonsenseqa(), "CSQA:0")

        assert example is not None
        assert "Where would you put a book?" in example.question
        for label, text in zip("ABCDE", ["shelf", "oven", "pool", "tree", "road"]):
            assert f"{label}) {text}" in example.question
        assert example.gold_answer == "pool"

    def test_hotpotqa_keeps_supporting_context_and_removes_two_distractors(self):
        rows = RowExamples()
        mapper = HotpotQaRowMapper(seed=42)
        example = mapper.map(rows.hotpotqa(), "HOTPOT:0")

        assert example is not None
        assert "Supporting sentence one." in example.question
        assert "Supporting sentence two." in example.question
        assert "exact match" in example.question
        removed = [
            sentence
            for sentence in [
                "Distractor one.",
                "Distractor two.",
                "Distractor three.",
            ]
            if sentence in example.question
        ]
        assert len(removed) == 1
        assert example.gold_answer == "Film Y"

    def test_triviaqa_joins_aliases_for_the_judge(self):
        rows = RowExamples()
        example = TriviaQaRowMapper().map(
            rows.triviaqa(["Alias One", "Alias Two"]), "TRIVIA:0"
        )

        assert example is not None
        assert example.gold_answer == "Alias One | Alias Two"

    def test_triviaqa_skips_rows_with_more_than_five_aliases(self):
        rows = RowExamples()
        example = TriviaQaRowMapper().map(
            rows.triviaqa([f"alias {index}" for index in range(6)]), "TRIVIA:0"
        )

        assert example is None

    def test_plain_mapper_reads_the_configured_fields(self):
        mapper = PlainRowMapper(question_field="problem", answer_field="answer")

        example = mapper.map(
            {"problem": "What is 2 + 2?", "answer": "4"}, "SIMPLEQA:0"
        )

        assert example is not None
        assert example.question == "What is 2 + 2?"
        assert example.gold_answer == "4"

    def test_catalog_rejects_an_unknown_mapper(self):
        with pytest.raises(ValueError, match="unknown row mapper"):
            RowMapperCatalog().for_spec(
                DatasetSpec(name="x", dataset_id="org/x", mapper="mystery")
            )


class FakeDataset:
    """Ordered rows with optional shuffle, shaped like a HuggingFace dataset."""

    def __init__(self, rows):
        self.rows = list(rows)
        self.shuffled_with = None

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return self.rows[index]

    def shuffle(self, seed):
        self.shuffled_with = seed
        return self

    def filter(self, function):
        return FakeDataset([row for row in self.rows if function(row)])


class FakeDatasetLibrary:
    """Dataset-library double that records load arguments."""

    def __init__(self, dataset):
        self.dataset = dataset
        self.load_calls = []
        self.disk_calls = []

    def load_dataset(self, dataset_id, name=None, split=None):
        self.load_calls.append((dataset_id, name, split))
        return self.dataset

    def load_from_disk(self, path):
        self.disk_calls.append(path)
        return self.dataset


class TestDatasetRows2(unittest.TestCase):

    def test_loader_passes_config_split_and_filters_before_the_limit(self):
        rows = RowExamples()
        dataset = FakeDataset(
            [
                rows.triviaqa([f"alias {index}" for index in range(6)]),
                rows.triviaqa(["first"]),
                rows.triviaqa(["second"]),
            ]
        )
        library = FakeDatasetLibrary(dataset)
        loader = HuggingFaceDatasetLoader(library=library)
        spec = DatasetSpec(
            name="TriviaQA",
            dataset_id="mandarjoshi/trivia_qa",
            config_name="rc.nocontext",
            split="validation",
            question_field="question",
            answer_field="answer",
            mapper="triviaqa",
            shuffle_seed=42,
        )

        examples = loader.load(spec, limit=2)

        assert library.load_calls == [
            ("mandarjoshi/trivia_qa", "rc.nocontext", "validation")
        ]
        assert [example.gold_answer for example in examples] == [
            "first",
            "second",
        ]
        assert dataset.shuffled_with == 42
