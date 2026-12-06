"""Evaluation datasets, the loader port, and verl training parquet export.

``datasets`` is imported lazily through ``importlib`` so the adapter package
and its tests import on a machine without the HuggingFace datasets stack.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Protocol, Sequence

from cygnus.adapters.prompts import PaperPromptCatalog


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


@dataclass(frozen=True)
class VerlPromptExample:
    """One row of the verl training parquet.

    ``prompt`` is the selected paper conversation: the system prompt and the
    ``\\n\\nPROBLEM: {question}\\n\\n`` user turn. ``prompt_name`` selects the
    catalog variant: ``gen`` for standard GRPO, ``tabc`` for RLCR. The reward
    side recovers the problem and the ground truth from ``extra_info`` and
    ``reward_model``, so it does not depend on the prompt text.
    """

    question: str
    gold_answer: str
    split: str
    index: int
    data_source: str = "cygnus/big-math-digits"
    prompt_name: str = "gen"

    def as_row(self) -> dict[str, object]:
        messages = (
            PaperPromptCatalog()
            .eval_prompt(self.prompt_name)
            .messages(self.question)
        )
        return {
            "data_source": self.data_source,
            "prompt": [
                {"role": message.role, "content": message.content}
                for message in messages
            ],
            "ability": "math",
            "reward_model": {
                "style": "rule",
                "ground_truth": self.gold_answer,
            },
            "extra_info": {
                "split": self.split,
                "index": self.index,
                "question": self.question,
                "answer": self.gold_answer,
            },
        }


class ParquetTableWriter(Protocol):
    """Boundary implemented by the HuggingFace writer and by test doubles."""

    def write(
        self, rows: Sequence[Mapping[str, object]], path: Path
    ) -> None:
        """Write one table to ``path`` as parquet."""


class HuggingFaceParquetWriter:
    """Writes a list of rows with the HuggingFace ``datasets`` library."""

    def write(
        self, rows: Sequence[Mapping[str, object]], path: Path
    ) -> None:
        datasets = importlib.import_module("datasets")
        path.parent.mkdir(parents=True, exist_ok=True)
        datasets.Dataset.from_list([dict(row) for row in rows]).to_parquet(
            str(path)
        )


class BigMathDigitsParquetExporter:
    """Exports one Big-Math Digits split in the schema verl reads."""

    def __init__(
        self, dataset_loader: DatasetLoader, writer: ParquetTableWriter
    ) -> None:
        self.dataset_loader = dataset_loader
        self.writer = writer

    def export(
        self,
        spec: DatasetSpec,
        output_dir: Path,
        limit: int | None = None,
        prompt_name: str = "gen",
    ) -> Path:
        examples = self.dataset_loader.load(spec, limit=limit)
        rows = [
            VerlPromptExample(
                question=example.question,
                gold_answer=example.gold_answer,
                split=spec.split,
                index=index,
                prompt_name=prompt_name,
            ).as_row()
            for index, example in enumerate(examples)
        ]
        path = Path(output_dir) / f"{spec.split}.parquet"
        self.writer.write(rows, path)
        return path
