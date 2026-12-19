"""Bound held-out evaluation inputs for a complete HotPotQA-Modified run.

The evaluation identity is the full run's final step-312 checkpoint at
``checkpoints/global_step_312/actor/huggingface``. Only exported, merged
HuggingFace weights with a complete config can become the bound evaluation
model; raw FSDP shards are not silently treated as a servable checkpoint.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from cygnus.adapters.datasets import DatasetSpec, EvalExample
from cygnus.adapters.eval import GenerationSettings, ModelSpec
from cygnus.adapters.hotpot_qa_data import (
    HotpotQaInputContract,
    ParquetRowReader,
    ParquetRowReaderPort,
)


@dataclass(frozen=True)
class HotpotQaFullRunPaths:
    """Launch-derived paths and identity for one complete HotPotQA run."""

    run_dir: Path
    run_name: str
    ckpt_dir: Path
    checkpoint_step: int
    environment: Mapping[str, str]


class HotpotQaFullRunResolver:
    """Validates a full-run launch environment and frozen launch record."""

    FINAL_STEP = 312
    FULL_MODE = "full"
    RUN_NAME_PREFIX = "hotpotqa-full-"
    LAUNCH_ENV = "launch_env.txt"
    LAUNCH_RECORD = "launch_record.json"

    def resolve(self, run_dir: Path) -> HotpotQaFullRunPaths:
        run_directory = self._resolve_run_directory(run_dir)
        environment = self._read_environment(run_directory)
        if environment.get("EXPERIMENT_MODE") != self.FULL_MODE:
            raise ValueError(
                "held-out evaluation requires a complete HotPotQA full training "
                "run (EXPERIMENT_MODE=full)"
            )
        step = self._total_steps(environment)
        if step != self.FINAL_STEP:
            raise ValueError(
                "held-out evaluation requires the final HotPotQA checkpoint at "
                f"step {self.FINAL_STEP}"
            )
        run_name = str(environment.get("RUN_NAME", "")).strip()
        if not run_name or not run_name.startswith(self.RUN_NAME_PREFIX):
            raise ValueError(
                "HotPotQA full run launch environment has an invalid RUN_NAME: "
                f"{run_name!r}"
            )
        raw_ckpt = str(environment.get("CKPT_DIR", "")).strip()
        if not raw_ckpt:
            raise ValueError(
                "HotPotQA full launch environment is missing checkpoint root (CKPT_DIR)"
            )
        ckpt_dir = Path(raw_ckpt).expanduser().resolve()
        expected_ckpt = (run_directory.parent / "checkpoints").resolve()
        if ckpt_dir != expected_ckpt:
            raise ValueError(
                "HotPotQA checkpoint root does not belong to this run: "
                f"{ckpt_dir} (expected {expected_ckpt})"
            )
        self._validate_launch_record(run_directory, run_name, ckpt_dir, environment)
        return HotpotQaFullRunPaths(
            run_dir=run_directory,
            run_name=run_name,
            ckpt_dir=ckpt_dir,
            checkpoint_step=step,
            environment=environment,
        )

    def _resolve_run_directory(self, run_dir: Path) -> Path:
        given = Path(run_dir).expanduser().resolve()
        if (given / self.LAUNCH_ENV).is_file():
            return given
        nested = given / "runs"
        if (nested / self.LAUNCH_ENV).is_file():
            return nested.resolve()
        raise ValueError(
            "HotPotQA run directory must be the runs directory or its run root "
            f"with runs/{self.LAUNCH_ENV}: {given}"
        )

    def _read_environment(self, run_dir: Path) -> dict[str, str]:
        path = run_dir / self.LAUNCH_ENV
        try:
            text = path.read_text(encoding="utf-8")
        except OSError as error:
            raise ValueError(
                f"cannot read HotPotQA launch environment: {path}: {error}"
            ) from error
        environment: dict[str, str] = {}
        for line in text.splitlines():
            key, separator, value = line.partition("=")
            if separator:
                environment[key.strip()] = value.strip()
        return environment

    def _total_steps(self, environment: Mapping[str, str]) -> int:
        raw = str(environment.get("TOTAL_STEPS", "0")).strip()
        try:
            step = int(raw)
        except ValueError as error:
            raise ValueError(
                "HotPotQA launch environment has an invalid TOTAL_STEPS"
            ) from error
        return step

    def _validate_launch_record(
        self,
        run_dir: Path,
        run_name: str,
        ckpt_dir: Path,
        environment: Mapping[str, str],
    ) -> None:
        path = run_dir / self.LAUNCH_RECORD
        if not path.is_file():
            return
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise ValueError(
                f"cannot read HotPotQA launch record: {path}: {error}"
            ) from error
        if not isinstance(payload, Mapping):
            raise ValueError(f"HotPotQA launch record must be an object: {path}")
        if payload.get("experiment_mode") != self.FULL_MODE:
            raise ValueError(
                f"HotPotQA launch record does not describe a full run: {path}"
            )
        if payload.get("run_name") != run_name:
            raise ValueError(
                f"HotPotQA launch record run_name disagrees with launch_env.txt: {path}"
            )
        training = payload.get("training")
        if not isinstance(training, Mapping):
            raise ValueError(
                f"HotPotQA launch record is missing training metadata: {path}"
            )
        record_step = training.get("total_steps")
        if (
            isinstance(record_step, bool)
            or not isinstance(record_step, int)
            or record_step != self.FINAL_STEP
        ):
            raise ValueError(
                f"HotPotQA launch record does not bind step {self.FINAL_STEP}: {path}"
            )
        paths = payload.get("paths")
        if not isinstance(paths, Mapping):
            raise ValueError(
                f"HotPotQA launch record is missing paths metadata: {path}"
            )
        record_ckpt = paths.get("ckpt_dir")
        if not isinstance(record_ckpt, str) or (
            Path(record_ckpt).expanduser().resolve() != ckpt_dir
        ):
            raise ValueError(
                "HotPotQA launch record checkpoint path disagrees with "
                f"launch_env.txt: {path}"
            )
        record_run_dir = paths.get("run_dir")
        if isinstance(record_run_dir, str) and (
            Path(record_run_dir).expanduser().resolve() != run_dir
        ):
            raise ValueError(
                f"HotPotQA launch record run directory disagrees with the layout: {path}"
            )


class HotpotQaEvaluationBinding:
    """Auditable full-run identity carried by the held-out summary."""

    FINAL_STEP = 312
    CONFIG_FILE = "config.json"
    WEIGHT_INDEX = "model.safetensors.index.json"
    WEIGHT_FILE = "model.safetensors"
    LATEST_FILE = "latest_checkpointed_iteration.txt"

    def __init__(
        self,
        paths: HotpotQaFullRunPaths,
        checkpoint_dir: Path,
    ) -> None:
        self.training_run_name = paths.run_name
        self.checkpoint_step = paths.checkpoint_step
        self.run_dir = paths.run_dir
        self.ckpt_dir = paths.ckpt_dir
        self.environment = paths.environment
        self.checkpoint_dir = Path(checkpoint_dir).resolve()

    @classmethod
    def load(cls, run_dir: Path) -> HotpotQaEvaluationBinding:
        paths = HotpotQaFullRunResolver().resolve(run_dir)
        cls._validate_latest_checkpoint(paths)
        checkpoint = (
            paths.ckpt_dir
            / f"global_step_{paths.checkpoint_step}"
            / "actor"
            / "huggingface"
        )
        cls.validate_checkpoint(checkpoint)
        return cls(paths, checkpoint)

    @classmethod
    def _validate_latest_checkpoint(cls, paths: HotpotQaFullRunPaths) -> None:
        latest = paths.ckpt_dir / cls.LATEST_FILE
        if not latest.is_file():
            return
        try:
            recorded = int(latest.read_text(encoding="utf-8").strip())
        except (OSError, ValueError) as error:
            raise ValueError(
                f"invalid HotPotQA latest checkpoint pointer: {latest}"
            ) from error
        if recorded != paths.checkpoint_step:
            raise ValueError(
                f"HotPotQA latest checkpoint step {recorded} does not match "
                f"final step {paths.checkpoint_step}"
            )

    @classmethod
    def validate_checkpoint(cls, checkpoint: Path) -> None:
        checkpoint = Path(checkpoint)
        if not checkpoint.is_dir():
            raise ValueError(
                f"final exported checkpoint directory is missing: {checkpoint}"
            )
        config = checkpoint / cls.CONFIG_FILE
        if not config.is_file() or config.stat().st_size == 0:
            raise ValueError(
                f"final exported checkpoint needs a nonempty config.json: {checkpoint}"
            )
        index = checkpoint / cls.WEIGHT_INDEX
        if index.is_file():
            cls.validate_weight_index(checkpoint, index)
            return
        weights = checkpoint / cls.WEIGHT_FILE
        if not weights.is_file() or weights.stat().st_size == 0:
            raise ValueError(
                "final exported checkpoint needs a nonempty model.safetensors "
                f"or weight index: {checkpoint}"
            )

    @staticmethod
    def validate_weight_index(checkpoint: Path, index: Path) -> None:
        try:
            payload = json.loads(index.read_text(encoding="utf-8"))
            weight_map = payload["weight_map"]
            if not isinstance(weight_map, Mapping):
                raise TypeError("weight_map must be an object")
            shards = {str(name) for name in weight_map.values()}
        except (AttributeError, OSError, ValueError, TypeError, KeyError) as error:
            raise ValueError(
                f"invalid final checkpoint weight index: {index}: {error}"
            ) from error
        if not shards or any(Path(name).name != name for name in shards):
            raise ValueError(
                f"final checkpoint weight index has invalid shard paths: {index}"
            )
        missing = [
            name
            for name in sorted(shards)
            if not (Path(checkpoint) / name).is_file()
            or (Path(checkpoint) / name).stat().st_size == 0
        ]
        if missing:
            raise ValueError(
                "final exported checkpoint is missing model weights: "
                + ", ".join(missing)
            )

    @property
    def output_dir(self) -> Path:
        return self.run_dir / "evaluation" / f"global_step_{self.checkpoint_step}"

    def as_dict(self) -> dict[str, object]:
        return {
            "training_run_name": self.training_run_name,
            "checkpoint_dir": str(self.checkpoint_dir),
            "checkpoint_step": self.checkpoint_step,
        }

    def validate_launch(self, output_dir: Path) -> None:
        output_dir = Path(output_dir).resolve()
        if output_dir != self.output_dir.resolve():
            raise ValueError(
                "bound HotPotQA evaluation must use its checkpoint-specific "
                f"output directory: {self.output_dir}"
            )
        path = output_dir / "launch.json"
        if not path.is_file():
            return
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise ValueError(
                f"cannot verify bound HotPotQA evaluation launch: {path}: {error}"
            ) from error
        identity = (
            {key: payload.get(key) for key in self.as_dict()}
            if isinstance(payload, Mapping)
            else None
        )
        if identity != self.as_dict():
            raise ValueError(
                f"bound HotPotQA output belongs to a different checkpoint: {path}"
            )


class HotpotQaEvaluationLaunch:
    """Coordinates the fixed output directory and its bound launch journal."""

    def __init__(self, binding: HotpotQaEvaluationBinding) -> None:
        self.binding = binding

    @property
    def output_dir(self) -> Path:
        return self.binding.output_dir

    def write_journal(self, argv: Sequence[str], max_model_len: int) -> None:
        self.binding.validate_launch(self.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        (self.output_dir / "launch.json").write_text(
            json.dumps(
                {
                    **self.binding.as_dict(),
                    "max_model_len": max_model_len,
                    "argv": list(argv),
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )


class HotpotQaHeldOutContract:
    """Fixed model, dataset, and decoding specification of held-out eval."""

    MODEL_NAME = "rubric-rlcr"
    DATASET_NAME = "HotPotQA-Modified"
    DATASET_ID = "mehuldamani/hotpot_qa"
    PROMPT_NAME = "gen"
    DEFAULT_TEST_PARQUET = Path(
        "/input1/hotpot-qa-modified/"
        "verl-414437675966a4ce94fcb4862b64eb438499c5f3/test.parquet"
    )
    DEFAULT_MAX_TOKENS = 4096
    DEFAULT_MAX_MODEL_LEN = 12288
    DEFAULT_SEED = 42

    def model_spec(self, checkpoint_dir: Path) -> ModelSpec:
        return ModelSpec(
            name=self.MODEL_NAME,
            model_id=str(checkpoint_dir),
            prompt_name=self.PROMPT_NAME,
            confidence_source="rubric",
        )

    def dataset_spec(self) -> DatasetSpec:
        return DatasetSpec(
            name=self.DATASET_NAME,
            dataset_id=self.DATASET_ID,
            split="test",
            question_field="problem",
            answer_field="answer",
            config_name=None,
            mapper="plain",
            correctness="exact",
            domain="ood",
            shuffle_seed=None,
            local_path=None,
            limit=None,
        )

    def generation_settings(
        self,
        max_tokens: int | None = None,
        seed: int | None = None,
        max_model_len: int | None = None,
    ) -> GenerationSettings:
        resolved_max_tokens = (
            self.DEFAULT_MAX_TOKENS if max_tokens is None else max_tokens
        )
        if (
            isinstance(resolved_max_tokens, bool)
            or not isinstance(resolved_max_tokens, int)
            or resolved_max_tokens < 1536
        ):
            raise ValueError(
                "HotPotQA held-out generation.max_tokens must be an integer "
                "of at least 1536"
            )
        resolved_seed = self.DEFAULT_SEED if seed is None else seed
        if isinstance(resolved_seed, bool) or not isinstance(resolved_seed, int):
            raise ValueError("HotPotQA held-out generation.seed must be an integer")
        resolved_model_len = (
            self.DEFAULT_MAX_MODEL_LEN if max_model_len is None else max_model_len
        )
        return GenerationSettings(
            temperature=0.0,
            max_tokens=resolved_max_tokens,
            confidence_max_tokens=20,
            rubric_max_tokens=512,
            rubric_reask_max_tokens=20,
            answer_max_tokens=50,
            seed=resolved_seed,
            max_model_len=resolved_model_len,
        )

    def test_parquet_path(self, override: str | Path | None = None) -> Path:
        return Path(override) if override is not None else self.DEFAULT_TEST_PARQUET


class HotpotQaTestDatasetLoader:
    """Loads the frozen 500-row HotPotQA-Modified held-out test split."""

    EXPECTED_ROWS = 500
    REQUIRED_SPLIT = "test"
    REQUIRED_CORRECTNESS = "exact"

    def __init__(
        self,
        parquet_path: Path,
        reader: ParquetRowReaderPort | None = None,
        contract: HotpotQaInputContract | None = None,
    ) -> None:
        self.parquet_path = Path(parquet_path)
        self.reader = reader or ParquetRowReader()
        self.contract = contract or HotpotQaInputContract()

    def load(
        self,
        spec: DatasetSpec,
        limit: int | None = None,
    ) -> list[EvalExample]:
        if limit is not None and limit != self.EXPECTED_ROWS:
            raise ValueError(
                "HotPotQA-Modified held-out evaluation requires exactly "
                f"{self.EXPECTED_ROWS} samples; limit={limit} is not allowed"
            )
        if spec.split != self.REQUIRED_SPLIT:
            raise ValueError(
                f"HotPotQA-Modified held-out split must be test, got {spec.split!r}"
            )
        if spec.correctness != self.REQUIRED_CORRECTNESS:
            raise ValueError(
                "HotPotQA-Modified held-out correctness must be exact, got "
                f"{spec.correctness!r}"
            )
        rows = self._read_rows()
        if len(rows) != self.EXPECTED_ROWS:
            raise ValueError(
                "HotPotQA-Modified held-out test parquet must have exactly "
                f"{self.EXPECTED_ROWS} rows, got {len(rows)}"
            )
        examples: list[EvalExample] = []
        seen_indices: set[int] = set()
        seen_questions: set[str] = set()
        for position, row in enumerate(rows):
            if not isinstance(row, Mapping):
                raise ValueError(
                    f"HotPotQA-Modified test row {position} must be a mapping"
                )
            examples.append(
                self._recover_example(row, position, seen_indices, seen_questions)
            )
        return examples

    def _read_rows(self) -> list[dict[str, Any]]:
        try:
            return list(self.reader.read(self.parquet_path))
        except OSError as error:
            raise ValueError(
                "cannot read HotPotQA-Modified held-out test parquet: "
                f"{self.parquet_path}: {error}"
            ) from error

    def _recover_example(
        self,
        row: Mapping[str, Any],
        position: int,
        seen_indices: set[int],
        seen_questions: set[str],
    ) -> EvalExample:
        recovered = self.contract.recover_example(row)
        if recovered.split != self.REQUIRED_SPLIT:
            raise ValueError(
                f"HotPotQA-Modified test row {position} declares split "
                f"{recovered.split!r}; held-out evaluation requires test"
            )
        data_source = row.get("data_source")
        if data_source is not None and data_source != self.contract.DATA_SOURCE:
            raise ValueError(
                f"HotPotQA-Modified test row {position} has data_source {data_source!r}"
            )
        ability = row.get("ability")
        if ability is not None and ability != "qa":
            raise ValueError(
                f"HotPotQA-Modified test row {position} has ability {ability!r}"
            )
        if recovered.index in seen_indices:
            raise ValueError(
                f"duplicate HotPotQA-Modified test example index "
                f"{recovered.index}; all 500 samples must be unique"
            )
        seen_indices.add(recovered.index)
        if recovered.question in seen_questions:
            raise ValueError(
                "duplicate HotPotQA-Modified test question; all 500 samples "
                "must be unique"
            )
        seen_questions.add(recovered.question)
        return EvalExample(
            example_id=f"HotPotQA-Modified:{recovered.index}",
            question=recovered.question,
            gold_answer=recovered.gold_answer,
        )
