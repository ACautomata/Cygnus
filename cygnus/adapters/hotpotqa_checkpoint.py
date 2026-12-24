"""Exports and verifies the servable HuggingFace final HotPotQA checkpoint.

FSDP2 training writes sharded weights under
``checkpoints/global_step_312/actor/model_world_size_8_rank_*.pt`` and keeps
only config/tokenizer files under ``actor/huggingface``. Held-out evaluation
must bind a complete, servable ``actor/huggingface`` directory, so this module
merges weights with ``verl.model_merger`` into a staging directory, validates
the staged output, then installs the merged weights while preserving the
frozen config and tokenizer files.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Protocol

from cygnus.adapters.hotpotqa_evaluation import (
    HotpotQaEvaluationBinding,
    HotpotQaFullRunResolver,
)


class ModelMergerRunner(Protocol):
    """Runs the framework's FSDP-to-HuggingFace weight merge."""

    def merge(self, actor_dir: Path, target_dir: Path) -> None: ...


class SubprocessModelMerger:
    """Calls ``python -m verl.model_merger merge --backend fsdp``."""

    MODULE = "verl.model_merger"
    BACKEND = "fsdp"
    COMMAND = "merge"
    DEFAULT_PYTHON = sys.executable

    def __init__(
        self,
        python_executable: str | None = None,
        environment: Mapping[str, str] | None = None,
    ) -> None:
        self.environment = dict(environment or {})
        self.python_executable = (
            python_executable
            or self.environment.get("PYTHON_EXECUTABLE")
            or self.DEFAULT_PYTHON
        )

    def command(self, actor_dir: Path, target_dir: Path) -> list[str]:
        return [
            self.python_executable,
            "-m",
            self.MODULE,
            self.COMMAND,
            "--backend",
            self.BACKEND,
            "--local_dir",
            str(actor_dir),
            "--target_dir",
            str(target_dir),
        ]

    def build_environment(self) -> dict[str, str]:
        environment = dict(os.environ)
        environment.update(self.environment)
        entries: list[str] = []
        for raw in (
            os.environ.get("PYTHONPATH", ""),
            self.environment.get("PYTHONPATH", ""),
        ):
            entries.extend(part for part in raw.split(os.pathsep) if part)
        for key in ("REPO_ROOT", "CYGNUS_PYTHON_PACKAGES"):
            value = str(self.environment.get(key, "")).strip()
            if value:
                entries.append(value)
        root = str(self.environment.get("VERL_DAS_ROOT", "")).strip()
        if root:
            base = Path(root)
            entries.append(root)
            for candidate in (
                base / "third_party" / "verl",
                base / "third_party" / "verl" / "third_party" / "verl",
            ):
                entries.append(str(candidate))
        unique: list[str] = []
        for entry in entries:
            if entry not in unique:
                unique.append(entry)
        environment["PYTHONPATH"] = os.pathsep.join(unique)
        return environment

    def merge(self, actor_dir: Path, target_dir: Path) -> None:
        target_dir.mkdir(parents=True, exist_ok=True)
        completed = subprocess.run(
            self.command(actor_dir, target_dir),
            env=self.build_environment(),
            capture_output=True,
            text=True,
            check=False,
        )
        if completed.returncode != 0:
            detail = (completed.stderr or completed.stdout or "").strip()
            raise RuntimeError(
                f"{self.MODULE} failed with exit code {completed.returncode}: "
                f"{detail[-2000:]}"
            )


class HotpotQaCheckpointExporter:
    """Merges, installs, and verifies the full step-312 HF checkpoint."""

    FINAL_STEP = 312
    WORLD_SIZE = 8
    FSDP_CONFIG = "fsdp_config.json"
    SHARD_TEMPLATE = "model_world_size_{world_size}_rank_{rank}.pt"
    PRESERVED_NAMES = frozenset(
        {
            "config.json",
            "generation_config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "vocab.json",
            "merges.txt",
            "chat_template.jinja",
        }
    )

    def __init__(self, runner: ModelMergerRunner | None = None) -> None:
        self.runner = runner

    def verify(self, run_dir: Path) -> Path:
        binding = HotpotQaEvaluationBinding.load(Path(run_dir))
        return binding.checkpoint_dir

    def export(self, run_dir: Path, force: bool = False) -> Path:
        paths = HotpotQaFullRunResolver().resolve(Path(run_dir))
        actor_dir = paths.ckpt_dir / f"global_step_{paths.checkpoint_step}" / "actor"
        target_dir = actor_dir / "huggingface"
        self._validate_source(actor_dir, target_dir)
        if not force:
            try:
                HotpotQaEvaluationBinding.validate_checkpoint(target_dir)
                return target_dir.resolve()
            except ValueError:
                pass
        runner = self.runner or SubprocessModelMerger(environment=paths.environment)
        staging = Path(tempfile.mkdtemp(prefix=".hotpotqa-merge-", dir=str(actor_dir)))
        try:
            runner.merge(actor_dir, staging)
            self._validate_merged_weights(staging)
            self._install_weights(staging, target_dir)
            HotpotQaEvaluationBinding.validate_checkpoint(target_dir)
            return target_dir.resolve()
        finally:
            shutil.rmtree(staging, ignore_errors=True)

    def _validate_source(self, actor_dir: Path, target_dir: Path) -> None:
        if not actor_dir.is_dir():
            raise ValueError(
                f"final FSDP actor checkpoint directory is missing: {actor_dir}"
            )
        fsdp_config = actor_dir / self.FSDP_CONFIG
        if not fsdp_config.is_file() or fsdp_config.stat().st_size == 0:
            raise ValueError(
                "final FSDP checkpoint is missing a nonempty "
                f"{self.FSDP_CONFIG}: {actor_dir}"
            )
        world_size = self._world_size(fsdp_config)
        missing = [
            self.SHARD_TEMPLATE.format(world_size=world_size, rank=rank)
            for rank in range(world_size)
            if not (
                actor_dir / self.SHARD_TEMPLATE.format(world_size=world_size, rank=rank)
            ).is_file()
            or (
                actor_dir / self.SHARD_TEMPLATE.format(world_size=world_size, rank=rank)
            )
            .stat()
            .st_size
            == 0
        ]
        if missing:
            raise ValueError(
                "final FSDP checkpoint is missing nonempty shards: "
                + ", ".join(missing)
            )
        config = target_dir / HotpotQaEvaluationBinding.CONFIG_FILE
        if not config.is_file() or config.stat().st_size == 0:
            raise ValueError(
                "final checkpoint needs a nonempty config.json before merging "
                f"weights: {target_dir}"
            )

    def _world_size(self, fsdp_config: Path) -> int:
        try:
            payload = json.loads(fsdp_config.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise ValueError(
                f"final FSDP checkpoint has an invalid {self.FSDP_CONFIG}: "
                f"{fsdp_config}: {error}"
            ) from error
        if not isinstance(payload, Mapping):
            raise ValueError(
                f"final FSDP checkpoint has an invalid {self.FSDP_CONFIG}: "
                f"{fsdp_config}"
            )
        raw = payload.get("world_size", self.WORLD_SIZE)
        if isinstance(raw, bool) or not isinstance(raw, int) or raw < 1:
            raise ValueError(
                f"final FSDP checkpoint has an invalid world_size in {fsdp_config}"
            )
        return raw

    def _world_size(self, fsdp_config: Path) -> int:
        try:
            payload = json.loads(fsdp_config.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise ValueError(
                f"final FSDP checkpoint has an invalid {self.FSDP_CONFIG}: "
                f"{fsdp_config}: {error}"
            ) from error
        if not isinstance(payload, Mapping):
            raise ValueError(
                f"final FSDP checkpoint has an invalid {self.FSDP_CONFIG}: "
                f"{fsdp_config}"
            )
        raw = payload.get("world_size", self.WORLD_SIZE)
        if isinstance(raw, bool) or not isinstance(raw, int) or raw < 1:
            raise ValueError(
                f"final FSDP checkpoint has an invalid world_size in {fsdp_config}"
            )
        return raw

    def _validate_merged_weights(self, directory: Path) -> None:
        index = directory / HotpotQaEvaluationBinding.WEIGHT_INDEX
        if index.is_file():
            HotpotQaEvaluationBinding.validate_weight_index(directory, index)
            return
        weights = directory / HotpotQaEvaluationBinding.WEIGHT_FILE
        if weights.is_file() and weights.stat().st_size > 0:
            return
        raise ValueError(
            f"merged checkpoint has no nonempty HuggingFace weights: {directory}"
        )

    def _install_weights(self, staging: Path, target_dir: Path) -> None:
        target_dir.mkdir(parents=True, exist_ok=True)
        for existing in target_dir.iterdir():
            if existing.is_file() and self._is_weight_artifact(existing.name):
                existing.unlink()
        for source in sorted(staging.iterdir()):
            if not source.is_file():
                continue
            destination = target_dir / source.name
            if (
                source.name in self.PRESERVED_NAMES
                and destination.is_file()
                and destination.stat().st_size > 0
            ):
                continue
            shutil.copy2(source, destination)

    def _is_weight_artifact(self, name: str) -> bool:
        return name.endswith(".safetensors") or name.endswith(".safetensors.index.json")
