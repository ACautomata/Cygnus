"""Evaluation datasets and the loader port.

``datasets`` is imported lazily through ``importlib`` so the adapter package
and its tests import on a machine without the HuggingFace datasets stack.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class EvalExample:
    """One evaluation problem with a stable, run-independent identifier."""

    example_id: str
    question: str
    gold_answer: str


@dataclass(frozen=True)
class DatasetSpec:
    """Where one benchmark comes from and which columns hold its fields."""

    name: str
    dataset_id: str
    split: str = "test"
    question_field: str = "problem"
    answer_field: str = "answer"
    local_path: str | None = None
    limit: int | None = None


class DatasetLoader(Protocol):
    """Boundary implemented by the HuggingFace loader and by test doubles."""

    def load(
        self, spec: DatasetSpec, limit: int | None = None
    ) -> list[EvalExample]:
        """Return the examples for one benchmark, in dataset order."""


class HuggingFaceDatasetLoader:
    """Loads a benchmark from the Hub or from a local ``save_to_disk`` path."""

    def load(
        self, spec: DatasetSpec, limit: int | None = None
    ) -> list[EvalExample]:
        datasets = importlib.import_module("datasets")
        if spec.local_path is not None:
            stored = datasets.load_from_disk(spec.local_path)
            dataset = stored[spec.split] if hasattr(stored, "keys") else stored
        else:
            dataset = datasets.load_dataset(spec.dataset_id, split=spec.split)

        effective_limit = spec.limit if limit is None else limit
        count = (
            len(dataset)
            if effective_limit is None
            else min(effective_limit, len(dataset))
        )
        examples: list[EvalExample] = []
        for index in range(count):
            row = dataset[index]
            examples.append(
                EvalExample(
                    example_id=f"{spec.name}:{index}",
                    question=str(row[spec.question_field]),
                    gold_answer=str(row[spec.answer_field]),
                )
            )
        return examples
