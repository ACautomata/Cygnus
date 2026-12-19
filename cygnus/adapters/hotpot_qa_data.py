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


@dataclass(frozen=True)
class RecoveredHotpotQaExample:
    """Sample identity recovered from parquet metadata, never prompt text."""

    question: str
    gold_answer: str
    split: str
    index: int
    task: str
    correctness: str


@dataclass(frozen=True)
class HotpotQaDatasetSummary:
    train_count: int
    test_count: int


class HotpotQaInputContract:
    """Validates the 20,000 train / 500 held-out test HotPotQA-Modified input."""

    TRAIN_COUNT = 20_000
    TEST_COUNT = 500
    DATA_SOURCE = "mehuldamani/hotpot_qa"

    def validate_full(
        self,
        train_rows: Sequence[Mapping[str, Any]],
        test_rows: Sequence[Mapping[str, Any]],
    ) -> HotpotQaDatasetSummary:
        if len(train_rows) != self.TRAIN_COUNT:
            raise ValueError(
                f"full HotPotQA-Modified train split must have exactly "
                f"{self.TRAIN_COUNT:,} rows, got {len(train_rows)}"
            )
        if len(test_rows) != self.TEST_COUNT:
            raise ValueError(
                f"full HotPotQA-Modified held-out test split must have exactly "
                f"{self.TEST_COUNT} rows, got {len(test_rows)}"
            )

        train_keys: set[tuple[str, str]] = set()
        for index, row in enumerate(train_rows):
            self._validate_row(row, "train", index)
            train_keys.add(self._identity_key(row))

        test_keys: set[tuple[str, str]] = set()
        for index, row in enumerate(test_rows):
            self._validate_row(row, "test", index)
            key = self._identity_key(row)
            if key in train_keys or key in test_keys:
                raise ValueError(
                    f"held-out test row {index} overlaps train or test identity: {key}"
                )
            test_keys.add(key)

        return HotpotQaDatasetSummary(
            train_count=len(train_rows),
            test_count=len(test_rows),
        )

    def recover_example(self, row: Mapping[str, Any]) -> RecoveredHotpotQaExample:
        extra_info = row.get("extra_info")
        reward_model = row.get("reward_model")
        if not isinstance(extra_info, Mapping):
            raise ValueError("row extra_info must be a mapping")
        if not isinstance(reward_model, Mapping):
            raise ValueError("row reward_model must be a mapping")
        question = extra_info.get("question")
        gold_answer = reward_model.get("ground_truth")
        if not isinstance(question, str) or not question.strip():
            raise ValueError("row extra_info.question must be non-empty")
        if not isinstance(gold_answer, str) or not gold_answer.strip():
            raise ValueError("row reward_model.ground_truth must be non-empty")
        if not isinstance(extra_info.get("answer"), str) or not str(
            extra_info.get("answer")
        ).strip():
            raise ValueError("row extra_info.answer must be non-empty")
        task = extra_info.get("task")
        correctness = extra_info.get("correctness")
        if task != "qa":
            raise ValueError(f"row task must be 'qa', got {task!r}")
        if correctness != "exact" or extra_info.get("judge") != "normalized_exact_match":
            raise ValueError(
                "row correctness/judge must select exact normalized_exact_match, "
                f"got {correctness!r}/{extra_info.get('judge')!r}"
            )
        split = extra_info.get("split")
        if split not in ("train", "test"):
            raise ValueError(f"row split must be 'train' or 'test', got {split!r}")
        index = extra_info.get("index")
        if not isinstance(index, int) or isinstance(index, bool) or index < 0:
            raise ValueError(f"row index must be a non-negative int, got {index!r}")
        return RecoveredHotpotQaExample(
            question=question,
            gold_answer=gold_answer,
            split=split,
            index=index,
            task=task,
            correctness=correctness,
        )

    def _validate_row(
        self, row: Mapping[str, Any], split: str, position: int
    ) -> None:
        if row.get("data_source") != self.DATA_SOURCE:
            raise ValueError(
                f"{split} row {position} data_source must be {self.DATA_SOURCE!r}, "
                f"got {row.get('data_source')!r}"
            )
        if row.get("ability") != "qa":
            raise ValueError(
                f"{split} row {position} ability must be 'qa', got {row.get('ability')!r}"
            )
        recovered = self.recover_example(row)
        if recovered.split != split:
            raise ValueError(
                f"{split} row {position} declares split {recovered.split!r}"
            )
        if recovered.index != position:
            raise ValueError(
                f"{split} row {position} has unstable index {recovered.index}; "
                f"expected {position}"
            )
        prompt = row.get("prompt")
        if not isinstance(prompt, Sequence) or not prompt:
            raise ValueError(f"{split} row {position} has an empty prompt")
        extra_info = row["extra_info"]
        assert isinstance(extra_info, Mapping)
        if extra_info.get("answer") != recovered.gold_answer:
            raise ValueError(
                f"{split} row {position} extra_info.answer disagrees with ground_truth"
            )

    def _identity_key(self, row: Mapping[str, Any]) -> tuple[str, str]:
        extra_info = row["extra_info"]
        assert isinstance(extra_info, Mapping)
        source_id = str(extra_info.get("source_id") or "")
        return (
            source_id,
            str(extra_info["question"]),
        )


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
