"""Bind the paper evaluation to the final checkpoint of one complete T10 run."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Protocol, Sequence


class TrainingEvaluationBinding:
    """Auditable training provenance carried by every eight-dataset summary."""

    def __init__(
        self,
        training_run_name: str,
        checkpoint_dir: Path,
        checkpoint_step: int,
        run_dir: Path,
    ) -> None:
        self.training_run_name = training_run_name
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_step = checkpoint_step
        self.run_dir = Path(run_dir).resolve()

    @classmethod
    def load(cls, run_dir: Path) -> TrainingEvaluationBinding:
        """Derive provenance only from the frozen complete-training launch."""
        run_dir = Path(run_dir).resolve()
        environment = {}
        launch_path = run_dir / "launch_env.txt"
        try:
            launch_text = launch_path.read_text(encoding="utf-8")
        except OSError as error:
            raise ValueError(
                f"cannot read training launch environment: {launch_path}: {error}"
            ) from error
        for line in launch_text.splitlines():
            key, separator, value = line.partition("=")
            if separator:
                environment[key] = value
        if environment.get("EXPERIMENT_MODE") != "full":
            raise ValueError("evaluation requires a complete T10 training run")
        try:
            step = int(environment.get("TOTAL_STEPS", "0"))
        except ValueError as error:
            raise ValueError("training launch has an invalid TOTAL_STEPS") from error
        if step != 234:
            raise ValueError("evaluation requires the final checkpoint at step 234")
        if not environment.get("RUN_NAME"):
            raise ValueError("training launch environment is missing RUN_NAME")
        checkpoint_root = Path(environment.get("CKPT_DIR", "")).resolve()
        expected_root = run_dir.parent / "checkpoints"
        if checkpoint_root != expected_root:
            raise ValueError("checkpoint root does not belong to this training run")
        checkpoint = (
            checkpoint_root / f"global_step_{step}" / "actor" / "huggingface"
        )
        config = checkpoint / "config.json"
        if not config.is_file():
            raise ValueError(
                f"final exported checkpoint needs config.json: {checkpoint}"
            )
        index = checkpoint / "model.safetensors.index.json"
        if index.is_file():
            cls.validate_weight_index(checkpoint, index)
        else:
            weights = checkpoint / "model.safetensors"
            if not weights.is_file() or weights.stat().st_size == 0:
                raise ValueError(
                    "final exported checkpoint needs a nonempty "
                    f"model.safetensors or weight index: {checkpoint}"
                )
        return cls(environment["RUN_NAME"], checkpoint.resolve(), step, run_dir)

    @staticmethod
    def validate_weight_index(checkpoint: Path, index: Path) -> None:
        try:
            weight_map = json.loads(
                index.read_text(encoding="utf-8")
            )["weight_map"]
            shards = {str(name) for name in weight_map.values()}
        except (OSError, ValueError, TypeError, KeyError) as error:
            raise ValueError(
                f"invalid final checkpoint weight index: {index}: {error}"
            ) from error
        if not shards or any(Path(name).name != name for name in shards):
            raise ValueError(
                f"final checkpoint weight index has invalid shard paths: {index}"
            )
        missing = [
            name for name in sorted(shards)
            if not (checkpoint / name).is_file()
            or (checkpoint / name).stat().st_size == 0
        ]
        if missing:
            raise ValueError(
                "final exported checkpoint is missing model weights: "
                + ", ".join(missing)
            )

    @property
    def output_dir(self) -> Path:
        """Place evaluation beside the training report, not in a T8 directory."""
        return (
            self.run_dir
            / "evaluation"
            / f"global_step_{self.checkpoint_step}"
        )

    def as_dict(self) -> dict[str, object]:
        return {
            "training_run_name": self.training_run_name,
            "checkpoint_dir": str(self.checkpoint_dir),
            "checkpoint_step": self.checkpoint_step,
        }

    def validate_launch(self, output_dir: Path) -> None:
        """Reject a journal that was not started for this exact checkpoint."""
        output_dir = Path(output_dir)
        if output_dir.resolve() != self.output_dir:
            raise ValueError(
                "bound evaluation must use its checkpoint-specific output directory"
            )
        path = output_dir / "launch.json"
        legacy = path.parent.parent / "launch.json"
        if not path.is_file() and legacy.is_file():
            if legacy.parent.joinpath("generations.jsonl").is_file():
                raise ValueError(
                    f"legacy evaluation journal has no checkpoint-specific binding: {legacy.parent}"
                )
            path = legacy
        if not path.is_file():
            if output_dir.joinpath("generations.jsonl").is_file():
                raise ValueError(
                    f"bound evaluation journal has no checkpoint provenance: {output_dir}"
                )
            return
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise ValueError(
                f"cannot verify bound evaluation launch: {path}: {error}"
            ) from error
        identity = {key: payload.get(key) for key in self.as_dict()}
        if identity != self.as_dict():
            raise ValueError(
                f"bound evaluation output belongs to a different checkpoint: {path}"
            )


class RunReportRunner(Protocol):
    """Interface for the report command invoked after a bound evaluation."""

    def run(self, argv: Sequence[str] | None = None) -> int:
        ...


class TrainingEvaluationLaunch:
    """Coordinates options, launch journal, and report for one T10-bound run."""

    REQUIRED_MODEL_NAME = "rubric-rlcr"
    REQUIRED_CONFIDENCE_SOURCE = "rubric"

    def __init__(
        self,
        binding: TrainingEvaluationBinding,
        report_command: RunReportRunner,
    ) -> None:
        self.binding = binding
        self.report_command = report_command

    @property
    def checkpoint_dir(self) -> Path:
        return self.binding.checkpoint_dir

    @property
    def output_dir(self) -> Path:
        return self.binding.output_dir

    def validate_model(self, model_name: str, confidence_source: str) -> None:
        if (
            model_name != self.REQUIRED_MODEL_NAME
            or confidence_source != self.REQUIRED_CONFIDENCE_SOURCE
        ):
            raise SystemExit("a T10 training run requires the rubric-rlcr model")

    def validate_output_options(
        self,
        output: str | None,
        limit: int | None,
        datasets: str | None,
    ) -> None:
        if output is not None:
            raise SystemExit(
                "--output is fixed by --training-run-dir; --output is not "
                f"allowed with --training-run-dir; output is fixed at "
                f"{self.binding.output_dir}"
            )
        if limit is not None or datasets is not None:
            raise SystemExit(
                "T10 evaluation fixes --limit, --datasets and --output; "
                "results are written to the training run's evaluation dir"
            )

    def binding_metadata(self) -> dict[str, object]:
        return self.binding.as_dict()

    def write_journal(
        self, argv: Sequence[str], max_model_len: int
    ) -> None:
        output_dir = self.binding.output_dir
        try:
            self.binding.validate_launch(output_dir)
        except ValueError as error:
            raise SystemExit(str(error)) from error
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "launch.json").write_text(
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

    def run_report(self) -> int:
        return self.report_command.run([str(self.binding.run_dir)])
