"""Timestamped per-device utilization and memory evidence for HotPotQA runs."""

from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Protocol, Sequence

DEFAULT_HY_SMI_BINARY = "hy-smi"
DEFAULT_COMMAND_ARGUMENTS = (
    "--showhcuutil",
    "--showmemuse",
    "--showmeminfo",
    "vram",
)
DEFAULT_INTERVAL_SECONDS = 10.0
DEFAULT_COMMAND_TIMEOUT_SECONDS = 30.0


@dataclass(frozen=True)
class DeviceCommandResult:
    """One raw command capture."""

    returncode: int
    output: str


@dataclass(frozen=True)
class DeviceSampleResult:
    """Outcome of writing one timestamped device sample."""

    ok: bool
    returncode: int | None
    detail: str


class DeviceSamplerRunner(Protocol):
    """Runs the device query command and captures combined output."""

    def run(
        self, argv: Sequence[str], timeout_seconds: float
    ) -> DeviceCommandResult:
        """Execute ``argv`` and return exit code and combined output."""


class SubprocessDeviceSamplerRunner:
    """Production runner backed by ``subprocess.run``."""

    def run(
        self, argv: Sequence[str], timeout_seconds: float
    ) -> DeviceCommandResult:
        result = subprocess.run(
            list(argv),
            capture_output=True,
            text=True,
            check=False,
            timeout=timeout_seconds,
        )
        output = result.stdout or ""
        if result.stderr:
            output = f"{output}{result.stderr}" if output else result.stderr
        return DeviceCommandResult(
            returncode=result.returncode,
            output=output,
        )


class HotpotQaDeviceSampler:
    """Periodically appends timestamped per-card utilization evidence."""

    def __init__(
        self,
        log_path: Path,
        hy_smi_binary: str = DEFAULT_HY_SMI_BINARY,
        interval_seconds: float = DEFAULT_INTERVAL_SECONDS,
        command_arguments: Sequence[str] = DEFAULT_COMMAND_ARGUMENTS,
        timeout_seconds: float = DEFAULT_COMMAND_TIMEOUT_SECONDS,
        runner: DeviceSamplerRunner | None = None,
        sleeper: Callable[[float], None] | None = None,
        timestamp: Callable[[], str] | None = None,
    ) -> None:
        if interval_seconds <= 0:
            raise ValueError(
                f"device sampler interval must be positive, got {interval_seconds!r}"
            )
        if timeout_seconds <= 0:
            raise ValueError(
                f"device sampler timeout must be positive, got {timeout_seconds!r}"
            )
        if not hy_smi_binary:
            raise ValueError("device sampler binary must be non-empty")
        self.log_path = Path(log_path)
        self.hy_smi_binary = hy_smi_binary
        self.interval_seconds = float(interval_seconds)
        self.command_arguments = tuple(command_arguments)
        self.timeout_seconds = float(timeout_seconds)
        self.runner = runner or SubprocessDeviceSamplerRunner()
        self.sleeper = sleeper or self._sleep
        self.timestamp = timestamp or self._timestamp

    def command(self) -> list[str]:
        return [self.hy_smi_binary, *self.command_arguments]

    def sample_once(self) -> DeviceSampleResult:
        argv = self.command()
        moment = self.timestamp()
        try:
            result = self.runner.run(argv, self.timeout_seconds)
        except FileNotFoundError as error:
            return self._record_failure(
                moment, f"command not found: {error}", returncode=None
            )
        except subprocess.TimeoutExpired as error:
            return self._record_failure(
                moment,
                f"command timed out after {self.timeout_seconds}s: {error}",
                returncode=None,
            )
        except Exception as error:  # noqa: BLE001 - sampler must not crash logs
            return self._record_failure(
                moment,
                f"{type(error).__name__}: {error}",
                returncode=None,
            )
        header = (
            f"=== {moment} title=device_sample "
            f"command={' '.join(argv)} exit_code={result.returncode} ===\n"
        )
        body = result.output
        if body and not body.endswith("\n"):
            body = f"{body}\n"
        footer = f"=== {moment} end_device_sample ===\n"
        self._append(header + body + footer)
        if result.returncode == 0:
            return DeviceSampleResult(
                ok=True,
                returncode=0,
                detail=f"sample recorded ({len(result.output)} bytes)",
            )
        return self._record_failure(
            moment,
            f"command exited with {result.returncode}: "
            f"{self._tail(result.output)}",
            returncode=result.returncode,
        )

    def run(self, max_samples: int | None = None) -> list[DeviceSampleResult]:
        if max_samples is not None and max_samples <= 0:
            raise ValueError(
                f"max_samples must be positive when set, got {max_samples!r}"
            )
        results: list[DeviceSampleResult] = []
        while max_samples is None or len(results) < max_samples:
            results.append(self.sample_once())
            if max_samples is not None and len(results) >= max_samples:
                break
            self.sleeper(self.interval_seconds)
        return results

    def _record_failure(
        self,
        moment: str,
        detail: str,
        returncode: int | None,
    ) -> DeviceSampleResult:
        self._append(
            f"=== {moment} title=device_sample_failure "
            f"command={' '.join(self.command())} "
            f"exit_code={returncode} error={detail.replace(os.linesep, ' ')} ===\n"
        )
        return DeviceSampleResult(ok=False, returncode=returncode, detail=detail)

    def _append(self, text: str) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()

    def _tail(self, text: str, limit: int = 2000) -> str:
        stripped = text.strip()
        if len(stripped) <= limit:
            return stripped
        return stripped[-limit:]

    def _sleep(self, seconds: float) -> None:
        import time

        time.sleep(seconds)

    def _timestamp(self) -> str:
        return (
            datetime.now(timezone.utc)
            .isoformat(timespec="seconds")
            .replace("+00:00", "Z")
        )
