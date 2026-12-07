"""Evaluation dataset schemas, row adapters, and the HuggingFace loader.

Each benchmark exposes a different upstream schema. A ``RowMapper`` turns one
upstream row into the evaluation ``EvalExample``; the loader owns the external
``datasets`` library and applies the paper's shuffle and limit rules. This
keeps the evaluation use case independent of any particular benchmark schema.
"""

from __future__ import annotations

import importlib
import random
import re
from dataclasses import dataclass
from typing import Mapping, Protocol, Sequence


@dataclass(frozen=True)
class EvalExample:
    """One evaluation problem with a stable, run-independent identifier."""

    example_id: str
    question: str
    gold_answer: str


@dataclass(frozen=True)
class DatasetSpec:
    """Where one benchmark comes from and how its rows become examples.

    ``mapper`` selects a row adapter from ``RowMapperCatalog``. ``correctness``
    selects the judge mode: ``math`` for math-verify, ``exact`` for the paper's
    normalized exact match, and ``llm`` for the Llama judge. ``domain`` is
    ``id`` for the in-distribution math benchmarks and ``ood`` otherwise.
    """

    name: str
    dataset_id: str
    split: str = "test"
    question_field: str = "problem"
    answer_field: str = "answer"
    config_name: str | None = None
    mapper: str = "plain"
    correctness: str = "math"
    domain: str = "id"
    shuffle_seed: int | None = None
    local_path: str | None = None
    limit: int | None = None


class RowMapper(Protocol):
    """Boundary implemented by every benchmark row adapter."""

    def map(
        self, row: Mapping[str, object], example_id: str
    ) -> EvalExample | None:
        """Return one example, or None when the row is filtered out."""


class PlainRowMapper:
    """Reads the question and answer from two top-level fields."""

    def __init__(
        self,
        question_field: str = "problem",
        answer_field: str = "answer",
    ) -> None:
        self.question_field = question_field
        self.answer_field = answer_field

    def map(
        self, row: Mapping[str, object], example_id: str
    ) -> EvalExample:
        return EvalExample(
            example_id=example_id,
            question=str(row[self.question_field]),
            gold_answer=str(row[self.answer_field]),
        )


class Gsm8kRowMapper:
    """Keeps the question and reads the final ``####`` answer."""

    FINAL_ANSWER_PATTERN = re.compile(r"####\s*(.+?)\s*$")

    def __init__(
        self,
        question_field: str = "question",
        answer_field: str = "answer",
    ) -> None:
        self.question_field = question_field
        self.answer_field = answer_field

    def map(
        self, row: Mapping[str, object], example_id: str
    ) -> EvalExample:
        answer = str(row[self.answer_field])
        match = self.FINAL_ANSWER_PATTERN.search(answer)
        return EvalExample(
            example_id=example_id,
            question=str(row[self.question_field]),
            gold_answer=match.group(1) if match is not None else answer,
        )


class GpqaRowMapper:
    """Formats the four GPQA options and records the correct option label."""

    OPTION_LABELS = ("A", "B", "C", "D")

    def __init__(
        self,
        question_field: str = "Question",
        correct_field: str = "Correct Answer",
        incorrect_fields: Sequence[str] = (
            "Incorrect Answer 1",
            "Incorrect Answer 2",
            "Incorrect Answer 3",
        ),
        seed: int = 42,
    ) -> None:
        self.question_field = question_field
        self.correct_field = correct_field
        self.incorrect_fields = tuple(incorrect_fields)
        self.seed = seed

    def map(
        self, row: Mapping[str, object], example_id: str
    ) -> EvalExample:
        correct = str(row[self.correct_field])
        options = [correct] + [
            str(row[field]) for field in self.incorrect_fields
        ]
        random.Random(f"{self.seed}:{example_id}").shuffle(options)
        correct_index = options.index(correct)
        label = self.OPTION_LABELS[correct_index]
        problem = f"{row[self.question_field]}\n" + "".join(
            f"{option_label}) {option}\n"
            for option_label, option in zip(self.OPTION_LABELS, options)
        )
        return EvalExample(
            example_id=example_id,
            question=problem,
            gold_answer=f"Option {label} which is [{correct}]",
        )


class CommonsenseQaRowMapper:
    """Formats the five choices and maps the answer key to the choice text."""

    def __init__(
        self,
        question_field: str = "question",
        choices_field: str = "choices",
        answer_key_field: str = "answerKey",
    ) -> None:
        self.question_field = question_field
        self.choices_field = choices_field
        self.answer_key_field = answer_key_field

    def map(
        self, row: Mapping[str, object], example_id: str
    ) -> EvalExample:
        choices = row[self.choices_field]
        labels = [str(label) for label in choices["label"]]
        texts = [str(text) for text in choices["text"]]
        problem = f"{row[self.question_field]}\n" + "".join(
            f"{label}) {text}\n" for label, text in zip(labels, texts)
        )
        answer_key = str(row[self.answer_key_field])
        if answer_key not in labels:
            raise ValueError(
                f"answer key {answer_key!r} not in labels {labels!r}"
            )
        gold_answer = texts[labels.index(answer_key)]
        return EvalExample(
            example_id=example_id,
            question=problem,
            gold_answer=gold_answer,
        )


class HotpotQaRowMapper:
    """Builds the paper's HotPotQA-vanilla prompt from a distractor row.

    The paper removes two non-supporting paragraphs from each question. The
    removal is seeded per example so a rerun reproduces the same prompt.
    """

    INSTRUCTION = (
        " Your answer will be verified with exact match score. To ensure "
        "correct verification, only provide the answer within the <answer> "
        "</answer> tags. Do not put any sentences or reasoning process "
        "within the <answer> </answer> tags."
    )

    def __init__(
        self,
        question_field: str = "question",
        answer_field: str = "answer",
        context_field: str = "context",
        supporting_field: str = "supporting_facts",
        seed: int = 42,
        removal_count: int = 2,
    ) -> None:
        self.question_field = question_field
        self.answer_field = answer_field
        self.context_field = context_field
        self.supporting_field = supporting_field
        self.seed = seed
        self.removal_count = removal_count

    def map(
        self, row: Mapping[str, object], example_id: str
    ) -> EvalExample:
        context = row[self.context_field]
        titles = [str(title) for title in context["title"]]
        sentences = [list(cluster) for cluster in context["sentences"]]
        supporting_titles = {
            str(title)
            for title in row[self.supporting_field]["title"]
        }
        candidates = [
            title for title in titles if title not in supporting_titles
        ]
        remove_count = min(self.removal_count, len(candidates))
        removed = set(
            random.Random(f"{self.seed}:{example_id}").sample(
                candidates, remove_count
            )
        )
        information = ""
        paragraph_index = 0
        for title, cluster in zip(titles, sentences):
            if title in removed:
                continue
            paragraph = "\n".join(str(sentence) for sentence in cluster)
            information += (
                f"Paragraph {paragraph_index} \n\n {paragraph} \n\n"
            )
            paragraph_index += 1
            information += "--------------------------------\n\n"
        problem = (
            f"Question: {row[self.question_field]} \n\n"
            f"{self.INSTRUCTION} \n\n"
            f"Supporting Information: {information} \n\n"
        )
        return EvalExample(
            example_id=example_id,
            question=problem,
            gold_answer=str(row[self.answer_field]),
        )


class TriviaQaRowMapper:
    """Joins the answer aliases and drops rows with more than five aliases."""

    def __init__(
        self,
        question_field: str = "question",
        answer_field: str = "answer",
        max_aliases: int = 5,
    ) -> None:
        self.question_field = question_field
        self.answer_field = answer_field
        self.max_aliases = max_aliases

    def map(
        self, row: Mapping[str, object], example_id: str
    ) -> EvalExample | None:
        answer = row[self.answer_field]
        aliases = [str(alias) for alias in answer["aliases"]]
        if len(aliases) > self.max_aliases:
            return None
        return EvalExample(
            example_id=example_id,
            question=str(row[self.question_field]),
            gold_answer=" | ".join(aliases),
        )


class RowMapperCatalog:
    """Selects the row adapter named by a ``DatasetSpec``."""

    def for_spec(self, spec: DatasetSpec) -> RowMapper:
        if spec.mapper == "plain":
            return PlainRowMapper(spec.question_field, spec.answer_field)
        if spec.mapper == "gsm8k":
            return Gsm8kRowMapper(spec.question_field, spec.answer_field)
        if spec.mapper == "gpqa":
            return GpqaRowMapper(seed=spec.shuffle_seed or 42)
        if spec.mapper == "commonsenseqa":
            return CommonsenseQaRowMapper()
        if spec.mapper == "hotpotqa":
            return HotpotQaRowMapper(seed=spec.shuffle_seed or 42)
        if spec.mapper == "triviaqa":
            return TriviaQaRowMapper(
                spec.question_field, spec.answer_field
            )
        raise ValueError(f"unknown row mapper: {spec.mapper!r}")


class DatasetLibrary(Protocol):
    """Boundary implemented by the HuggingFace library and by test doubles."""

    def load_dataset(
        self,
        dataset_id: str,
        name: str | None = None,
        split: str | None = None,
    ) -> object:
        """Load one dataset split from a hub id."""

    def load_from_disk(self, path: str) -> object:
        """Load a local ``save_to_disk`` dataset or dataset dict."""


class HuggingFaceDatasetLibrary:
    """Loads through the HuggingFace ``datasets`` package, imported lazily."""

    def load_dataset(
        self,
        dataset_id: str,
        name: str | None = None,
        split: str | None = None,
    ) -> object:
        datasets = importlib.import_module("datasets")
        return datasets.load_dataset(dataset_id, name, split=split)

    def load_from_disk(self, path: str) -> object:
        datasets = importlib.import_module("datasets")
        return datasets.load_from_disk(path)


class DatasetLoader(Protocol):
    """Boundary implemented by the HuggingFace loader and by test doubles."""

    def load(
        self, spec: DatasetSpec, limit: int | None = None
    ) -> list[EvalExample]:
        """Return the examples for one benchmark, in configured order."""


class HuggingFaceDatasetLoader:
    """Loads a benchmark, applies the paper's shuffle, and maps each row."""

    def __init__(
        self,
        library: DatasetLibrary | None = None,
        mapper_catalog: RowMapperCatalog | None = None,
    ) -> None:
        self.library = library
        self.mapper_catalog = mapper_catalog or RowMapperCatalog()

    def load(
        self, spec: DatasetSpec, limit: int | None = None
    ) -> list[EvalExample]:
        library = self.library or HuggingFaceDatasetLibrary()
        if spec.local_path is not None:
            stored = library.load_from_disk(spec.local_path)
            dataset = (
                stored[spec.split] if hasattr(stored, "keys") else stored
            )
        else:
            dataset = library.load_dataset(
                spec.dataset_id,
                name=spec.config_name,
                split=spec.split,
            )
        if spec.shuffle_seed is not None:
            dataset = dataset.shuffle(seed=spec.shuffle_seed)

        effective_limit = spec.limit if limit is None else limit
        mapper = self.mapper_catalog.for_spec(spec)
        examples: list[EvalExample] = []
        for index in range(len(dataset)):
            if (
                effective_limit is not None
                and len(examples) >= effective_limit
            ):
                break
            example = mapper.map(
                dataset[index], f"{spec.name}:{index}"
            )
            if example is not None:
                examples.append(example)
        return examples
