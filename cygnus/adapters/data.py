"""Evaluation datasets, the loader port, and verl training parquet export.

The dataset types and the loader live in ``cygnus.adapters.datasets`` so the
row adapters can be tested without the HuggingFace stack. They are re-exported
here because the training exporter and older call sites import this module.

``datasets`` is imported lazily through ``importlib`` so the adapter package
and its tests import on a machine without the HuggingFace datasets stack.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Protocol, Sequence

from cygnus.adapters.datasets import (
    DatasetLoader,
    DatasetSpec,
    EvalExample,
    HuggingFaceDatasetLoader,
)
from cygnus.adapters.prompts import PaperPromptCatalog

__all__ = [
    "DatasetLoader",
    "DatasetSpec",
    "EvalExample",
    "HuggingFaceDatasetLoader",
    "BigMathDigitsParquetExporter",
    "HuggingFaceParquetWriter",
    "ParquetTableWriter",
    "VerlPromptExample",
]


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
