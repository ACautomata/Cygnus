"""Bind the paper evaluation to the final checkpoint of one complete T10 run."""

from __future__ import annotations

import json
from pathlib import Path


class TrainingEvaluationBinding:
    """Auditable training provenance carried by every eight-dataset summary."""

    def __init__(
        self, training_run_name: str, checkpoint_dir: Path, checkpoint_step: int
    ) -> None:
        self.training_run_name = training_run_name
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_step = checkpoint_step

    @classmethod
    def load(cls, run_dir: Path) -> TrainingEvaluationBinding:
        """Derive provenance only from the frozen complete-training launch."""
        run_dir = Path(run_dir).resolve()
        environment = {}
        launch_path = run_dir / "launch_env.txt"
        try:
            launch_text = launch_path.read_text(encoding="utf-8")
        except OSError as error:
            raise ValueError(f"cannot read training launch environment: {launch_path}: {error}") from error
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
        checkpoint = checkpoint_root / f"global_step_{step}" / "huggingface"
        if not (checkpoint / "config.json").is_file():
            raise ValueError(f"final exported checkpoint is missing: {checkpoint}")
        return cls(environment["RUN_NAME"], checkpoint.resolve(), step)

    @property
    def output_dir(self) -> Path:
        """Place evaluation beside the training report, not in a T8 directory."""
        run_root = self.checkpoint_dir.parent.parent.parent
        return run_root / "runs" / "evaluation" / f"global_step_{self.checkpoint_step}"

    def as_dict(self) -> dict[str, object]:
        return {
            "training_run_name": self.training_run_name,
            "checkpoint_dir": str(self.checkpoint_dir),
            "checkpoint_step": self.checkpoint_step,
        }

    def validate_launch(self, output_dir: Path) -> None:
        """Reject a journal that was not started for this exact checkpoint."""
        if Path(output_dir).resolve() != self.output_dir:
            raise ValueError("bound evaluation must use its checkpoint-specific output directory")
        path = Path(output_dir) / "launch.json"
        legacy = path.parent.parent / "launch.json"
        if not path.is_file() and legacy.is_file():
            if legacy.parent.joinpath("generations.jsonl").is_file():
                raise ValueError(
                    f"legacy evaluation journal has no checkpoint-specific binding: {legacy.parent}"
                )
            path = legacy
        if not path.is_file():
            if Path(output_dir).joinpath("generations.jsonl").is_file():
                raise ValueError(
                    f"bound evaluation journal has no checkpoint provenance: {output_dir}"
                )
            return
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise ValueError(f"cannot verify bound evaluation launch: {path}: {error}") from error
        identity = {key: payload.get(key) for key in self.as_dict()}
        if identity != self.as_dict():
            raise ValueError(
                f"bound evaluation output belongs to a different checkpoint: {path}"
            )
