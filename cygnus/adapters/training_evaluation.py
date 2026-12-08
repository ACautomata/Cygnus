"""Bind the paper evaluation to the final checkpoint of one complete T10 run."""

from __future__ import annotations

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
        run_dir = Path(run_dir)
        environment = {}
        launch_text = (run_dir / "launch_env.txt").read_text(encoding="utf-8")
        for line in launch_text.splitlines():
            key, separator, value = line.partition("=")
            if separator:
                environment[key] = value
        if environment.get("EXPERIMENT_MODE") != "full":
            raise ValueError("evaluation requires a complete T10 training run")
        step = int(environment.get("TOTAL_STEPS", "0"))
        if step != 234:
            raise ValueError("evaluation requires the final checkpoint at step 234")
        checkpoint_root = Path(environment.get("CKPT_DIR", ""))
        expected_root = run_dir.parent / "checkpoints"
        if checkpoint_root != expected_root:
            raise ValueError("checkpoint root does not belong to this training run")
        checkpoint = checkpoint_root / f"global_step_{step}" / "huggingface"
        if not (checkpoint / "config.json").is_file():
            raise ValueError(f"final exported checkpoint is missing: {checkpoint}")
        return cls(environment["RUN_NAME"], checkpoint, step)

    @property
    def output_dir(self) -> Path:
        """Place evaluation beside the training report, not in a T8 directory."""
        run_root = self.checkpoint_dir.parent.parent.parent
        return run_root / "runs" / "evaluation"

    def as_dict(self) -> dict[str, object]:
        return {
            "training_run_name": self.training_run_name,
            "checkpoint_dir": str(self.checkpoint_dir),
            "checkpoint_step": self.checkpoint_step,
        }
