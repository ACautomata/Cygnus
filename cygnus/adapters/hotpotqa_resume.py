"""Frozen-artifact integrity, launch history, and checkpoint resume recovery."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

FROZEN_MANIFEST_FILE = "frozen_artifacts.json"
LAUNCH_HISTORY_FILE = "launch_history.jsonl"
LATEST_CHECKPOINT_FILE = "latest_checkpointed_iteration.txt"
SCHEMA_VERSION = 1
FROZEN_ARTIFACT_FILES = (
    "launch_record.json",
    "launch_env.txt",
    "recipe_overrides.txt",
    "launch.sh",
)


class HotpotQaFrozenArtifactManifest:
    """Write-once checksum manifest of the frozen launch artifacts."""

    def __init__(self, filenames: tuple[str, ...] = FROZEN_ARTIFACT_FILES) -> None:
        self.filenames = filenames

    def path(self, run_dir: Path) -> Path:
        return Path(run_dir) / FROZEN_MANIFEST_FILE

    def write(self, run_dir: Path) -> None:
        files: dict[str, dict[str, object]] = {}
        for relative in self.filenames:
            artifact = Path(run_dir) / relative
            if not artifact.is_file():
                raise ValueError(
                    f"{FROZEN_MANIFEST_FILE}: missing frozen artifact {relative}"
                )
            files[relative] = self._descriptor(artifact)
        payload = {
            "schema_version": SCHEMA_VERSION,
            "files": files,
        }
        target = self.path(run_dir)
        temporary = target.with_name(f".{target.name}.tmp")
        temporary.write_text(
            json.dumps(payload, sort_keys=True, indent=2) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, target)

    def validate(self, run_dir: Path) -> None:
        manifest_path = self.path(run_dir)
        if not manifest_path.is_file():
            raise ValueError(
                f"{FROZEN_MANIFEST_FILE}: frozen artifact manifest is "
                f"missing: {manifest_path}"
            )
        try:
            payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ValueError(
                f"{FROZEN_MANIFEST_FILE}: cannot read frozen artifact "
                f"manifest: {error}"
            ) from error
        if not isinstance(payload, Mapping):
            raise ValueError(
                f"{FROZEN_MANIFEST_FILE}: frozen artifact manifest must be "
                "a JSON object"
            )
        files = payload.get("files")
        if not isinstance(files, Mapping):
            raise ValueError(
                f"{FROZEN_MANIFEST_FILE}: frozen artifact manifest has no "
                "files mapping"
            )
        problems: list[str] = []
        for relative in self.filenames:
            expected = files.get(relative)
            artifact = Path(run_dir) / relative
            if not artifact.is_file():
                problems.append(f"{relative}: file is missing")
                continue
            if not isinstance(expected, Mapping):
                problems.append(f"{relative}: manifest entry is missing")
                continue
            actual = self._descriptor(artifact)
            if expected.get("sha256") != actual["sha256"]:
                problems.append(
                    f"{relative}: sha256 {actual['sha256']} does not match "
                    f"frozen {expected.get('sha256')}"
                )
            elif expected.get("size") != actual["size"]:
                problems.append(
                    f"{relative}: size {actual['size']} does not match "
                    f"frozen {expected.get('size')}"
                )
        if problems:
            raise ValueError(
                "frozen launch artifacts do not match "
                f"{FROZEN_MANIFEST_FILE}: " + "; ".join(problems)
            )

    def _descriptor(self, path: Path) -> dict[str, object]:
        data = path.read_bytes()
        return {
            "sha256": hashlib.sha256(data).hexdigest(),
            "size": len(data),
        }


class HotpotQaLaunchHistoryRecorder:
    """Append-only audit trail of prepare/resume events for one run."""

    def append(self, run_dir: Path, event: Mapping[str, Any]) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "timestamp": (
                datetime.now(timezone.utc)
                .isoformat(timespec="seconds")
                .replace("+00:00", "Z")
            ),
            **dict(event),
        }
        target = Path(run_dir) / LAUNCH_HISTORY_FILE
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
        return payload


@dataclass(frozen=True)
class HotpotQaCheckpointResolution:
    """Result of selecting the latest complete checkpoint to resume from."""

    complete_steps: tuple[int, ...]
    marker_value: int | None
    resume_from_step: int | None
    action: str
    marker_rewritten: bool
    marker_removed: bool


class HotpotQaCheckpointRecovery:
    """Selects the latest complete checkpoint and keeps verl's marker true."""

    WORLD_SIZE = 8

    def __init__(self) -> None:
        self.complete_rank_files = tuple(
            Path("actor") / f"{prefix}_world_size_{self.WORLD_SIZE}_rank_{rank}.pt"
            for prefix in ("model", "optim", "extra_state")
            for rank in range(self.WORLD_SIZE)
        )

    def resolve(
        self, ckpt_dir: Path, total_steps: int
    ) -> HotpotQaCheckpointResolution:
        ckpt_dir = Path(ckpt_dir)
        complete = self._complete_steps(ckpt_dir, total_steps)
        marker_file = ckpt_dir / LATEST_CHECKPOINT_FILE
        marker_value = self._read_marker(marker_file)
        if not complete:
            if marker_file.exists():
                marker_file.unlink()
                return HotpotQaCheckpointResolution(
                    complete_steps=(),
                    marker_value=marker_value,
                    resume_from_step=None,
                    action="removed_invalid_marker",
                    marker_rewritten=False,
                    marker_removed=True,
                )
            return HotpotQaCheckpointResolution(
                complete_steps=(),
                marker_value=marker_value,
                resume_from_step=None,
                action="no_checkpoint",
                marker_rewritten=False,
                marker_removed=False,
            )
        desired = max(complete)
        if marker_value == desired and marker_file.is_file():
            return HotpotQaCheckpointResolution(
                complete_steps=complete,
                marker_value=marker_value,
                resume_from_step=desired,
                action="unchanged",
                marker_rewritten=False,
                marker_removed=False,
            )
        self._write_marker(marker_file, desired)
        return HotpotQaCheckpointResolution(
            complete_steps=complete,
            marker_value=marker_value,
            resume_from_step=desired,
            action="repaired_marker",
            marker_rewritten=True,
            marker_removed=False,
        )

    def _complete_steps(
        self, ckpt_dir: Path, total_steps: int
    ) -> tuple[int, ...]:
        if not ckpt_dir.is_dir():
            return ()
        steps: list[int] = []
        for entry in ckpt_dir.iterdir():
            if not entry.is_dir():
                continue
            name = entry.name
            if not name.startswith("global_step_"):
                continue
            suffix = name[len("global_step_") :]
            if not suffix.isdigit():
                continue
            step = int(suffix)
            if step < 1 or step > total_steps:
                continue
            if self._is_complete(entry):
                steps.append(step)
        return tuple(sorted(steps))

    def _is_complete(self, step_dir: Path) -> bool:
        required = [
            step_dir / "data.pt",
            step_dir / "actor" / "fsdp_config.json",
            step_dir / "actor" / "huggingface" / "config.json",
            *(step_dir / relative for relative in self.complete_rank_files),
        ]
        return all(
            path.is_file() and path.stat().st_size > 0 for path in required
        )

    def _read_marker(self, marker_file: Path) -> int | None:
        if not marker_file.is_file():
            return None
        try:
            text = marker_file.read_text(encoding="utf-8").strip()
            return int(text) if text else None
        except (OSError, UnicodeDecodeError, ValueError):
            return None

    def _write_marker(self, marker_file: Path, step: int) -> None:
        marker_file.parent.mkdir(parents=True, exist_ok=True)
        temporary = marker_file.with_name(
            f".{marker_file.name}.tmp.{os.getpid()}"
        )
        temporary.write_text(f"{step}\n", encoding="utf-8")
        os.replace(temporary, marker_file)
