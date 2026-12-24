"""HotPotQA-Modified parquet export and training-input contract.

The published ``mehuldamani/hotpot_qa`` dataset already contains the modified
``problem`` (question, exact-match instruction, and the remaining supporting
paragraphs) and ``answer``. This exporter wraps ``problem`` in the standard
solve prompt without re-running the vanilla HotPotQA paragraph-removal mapper,
and records explicit QA / normalized-exact-match metadata on every row.
"""

from __future__ import annotations

import importlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, Sequence

from cygnus.adapters.data import (
    HuggingFaceParquetWriter,
    ParquetTableWriter,
)
from cygnus.adapters.datasets import (
    DatasetLibrary,
    DatasetSpec,
    HuggingFaceDatasetLibrary,
)
from cygnus.adapters.prompts import PaperPromptCatalog
from cygnus.hotpotqa.model import (
    HotpotQaDatasetContract as HotpotQaInputContract,
)


@dataclass(frozen=True)
class HotpotQaExample:
    """One modified HotPotQA row with its upstream provenance."""

    question: str
    gold_answer: str
    source: str
    source_id: str
    gold_removed: int | None
    removed_titles: tuple[str, ...]


class HotpotQaModifiedRowReader:
    """Reads ``problem`` and ``answer`` verbatim from a published row."""

    def read(self, row: Mapping[str, Any]) -> HotpotQaExample:
        if "problem" not in row or "answer" not in row:
            raise ValueError(
                "HotPotQA-Modified row requires 'problem' and 'answer' fields"
            )
        problem = row["problem"]
        answer = row["answer"]
        if not isinstance(problem, str) or not problem.strip():
            raise ValueError("HotPotQA-Modified row has an empty 'problem'")
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError("HotPotQA-Modified row has an empty 'answer'")
        raw_removed = row.get("gold_removed")
        gold_removed = (
            int(raw_removed) if isinstance(raw_removed, (int, float)) else None
        )
        raw_titles = row.get("removed_titles") or ()
        removed_titles = tuple(str(title) for title in raw_titles)
        return HotpotQaExample(
            question=problem,
            gold_answer=answer,
            source=str(row.get("source") or "hotpot"),
            source_id=str(row.get("id") or ""),
            gold_removed=gold_removed,
            removed_titles=removed_titles,
        )


@dataclass(frozen=True)
class HotpotQaVerlRow:
    """One verl parquet row for HotPotQA-Modified rubric-rlcr training."""

    example: HotpotQaExample
    split: str
    index: int
    data_source: str = "mehuldamani/hotpot_qa"
    prompt_name: str = "gen"

    def as_row(self) -> dict[str, Any]:
        messages = (
            PaperPromptCatalog()
            .eval_prompt(self.prompt_name)
            .messages(self.example.question)
        )
        return {
            "data_source": self.data_source,
            "prompt": [
                {"role": message.role, "content": message.content}
                for message in messages
            ],
            "ability": "qa",
            "reward_model": {
                "style": "rule",
                "ground_truth": self.example.gold_answer,
            },
            "extra_info": {
                "split": self.split,
                "index": self.index,
                "question": self.example.question,
                "answer": self.example.gold_answer,
                "source": self.example.source,
                "source_id": self.example.source_id,
                "task": "qa",
                "correctness": "exact",
                "judge": "normalized_exact_match",
                "gold_removed": self.example.gold_removed,
                "removed_titles": list(self.example.removed_titles),
            },
        }


class HotpotQaParquetExporter:
    """Exports a HotPotQA-Modified split in source order as verl parquet."""

    def __init__(
        self,
        dataset_library: DatasetLibrary | None = None,
        writer: ParquetTableWriter | None = None,
        row_reader: HotpotQaModifiedRowReader | None = None,
    ) -> None:
        self.dataset_library = dataset_library or HuggingFaceDatasetLibrary()
        self.writer = writer or HuggingFaceParquetWriter()
        self.row_reader = row_reader or HotpotQaModifiedRowReader()

    def export(
        self,
        spec: DatasetSpec,
        output_dir: Path,
        limit: int | None = None,
        prompt_name: str = "gen",
    ) -> Path:
        if spec.split not in ("train", "test"):
            raise ValueError(
                f"HotPotQA-Modified split must be 'train' or 'test', got {spec.split!r}"
            )
        if spec.correctness != "exact":
            raise ValueError(
                "HotPotQA-Modified requires correctness='exact', "
                f"got {spec.correctness!r}"
            )
        if spec.shuffle_seed is not None:
            raise ValueError(
                "HotPotQA-Modified export preserves source order; shuffle is not allowed"
            )
        if limit is not None and limit <= 0:
            raise ValueError(f"limit must be positive when given, got {limit}")

        dataset = self._load_split(spec)
        total = len(dataset)
        row_count = min(limit, total) if limit is not None else total
        rows = [
            self._build_row(dataset[index], spec, index, prompt_name)
            for index in range(row_count)
        ]
        path = Path(output_dir) / f"{spec.split}.parquet"
        self.writer.write(rows, path)
        return path

    def _load_split(self, spec: DatasetSpec) -> Any:
        if spec.local_path is not None:
            stored = self.dataset_library.load_from_disk(spec.local_path)
            return stored[spec.split] if hasattr(stored, "keys") else stored
        return self.dataset_library.load_dataset(
            spec.dataset_id,
            name=spec.config_name,
            split=spec.split,
        )

    def _build_row(
        self,
        raw_row: Mapping[str, Any],
        spec: DatasetSpec,
        index: int,
        prompt_name: str,
    ) -> dict[str, Any]:
        example = self.row_reader.read(raw_row)
        return HotpotQaVerlRow(
            example=example,
            split=spec.split,
            index=index,
            data_source=spec.dataset_id,
            prompt_name=prompt_name,
        ).as_row()


class ParquetRowReaderPort(Protocol):
    """Boundary implemented by the HuggingFace parquet reader and test doubles."""

    def read(self, path: Path) -> list[dict[str, Any]]:
        """Read one parquet table as a list of row mappings."""


class ParquetRowReader:
    """Reads parquet rows lazily through the HuggingFace ``datasets`` package."""

    def read(self, path: Path) -> list[dict[str, Any]]:
        datasets = importlib.import_module("datasets")
        table = datasets.load_dataset(
            "parquet", data_files=str(path), split="train"
        )
        return [dict(row) for row in table]


class HotpotQaManifestWriter:
    """Writes the export manifest recording counts, schema, and judge policy."""

    def write(
        self,
        output_dir: Path,
        dataset_id: str,
        train_rows: int,
        test_rows: int,
        full_validated: bool,
    ) -> Path:
        path = Path(output_dir) / "manifest.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "dataset_id": dataset_id,
            "task": "qa",
            "correctness": "exact",
            "judge": "normalized_exact_match",
            "ability": "qa",
            "train_rows": train_rows,
            "test_rows": test_rows,
            "expected_train_rows": HotpotQaInputContract.TRAIN_COUNT,
            "expected_test_rows": HotpotQaInputContract.TEST_COUNT,
            "full_validated": full_validated,
            "held_out_usage": "final evaluation only; never training or checkpoint selection",
        }
        path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return path
