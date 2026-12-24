"""Post-run summaries and report finalization for one HotPotQA run.

The launcher must record training failures truthfully while never hiding a
failed summary or report command behind ``|| true``. This adapter runs the
four post-processing commands, records each exit code, appends diagnostics to
``postprocess.log`` and writes an explicit ``postprocess_status.json`` status
file plus the final ``exit_code`` used by the report auditors.
"""

from __future__ import annotations

import json
import shlex
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol, Sequence

DEFAULT_SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "scripts"
STATUS_FILE = "postprocess_status.json"
LOG_FILE = "postprocess.log"
EXIT_CODE_FILE = "exit_code"
REPORT_STEP = "report_hotpotqa_run"
ERROR_TAIL_CHARS = 4000
SCHEMA_VERSION = 1


@dataclass(frozen=True)
class HotpotQaCommandResult:
    """One captured post-processing command result."""

    returncode: int
    output: str


class HotpotQaCommandRunner(Protocol):
    """Runs one post-processing command and captures its combined output."""

    def run(self, argv: Sequence[str]) -> HotpotQaCommandResult:
        """Execute ``argv`` and return its exit code and output."""


class SubprocessHotpotQaCommandRunner:
    """Production runner backed by ``subprocess.run``."""

    def run(self, argv: Sequence[str]) -> HotpotQaCommandResult:
        result = subprocess.run(
            list(argv),
            capture_output=True,
            text=True,
            check=False,
        )
        output = result.stdout or ""
        if result.stderr:
            output = f"{output}{result.stderr}" if output else result.stderr
        return HotpotQaCommandResult(
            returncode=result.returncode,
            output=output,
        )


@dataclass(frozen=True)
class HotpotQaPostprocessStep:
    """One declared post-processing step and its script arguments."""

    name: str
    script: str
    arguments: tuple[str, ...]


class HotpotQaPostprocessor:
    """Runs HotPotQA summaries/report and records reproducible status."""

    def __init__(
        self,
        run_dir: Path,
        python_executable: str,
        scripts_dir: Path | None = None,
        runner: HotpotQaCommandRunner | None = None,
    ) -> None:
        self.run_dir = Path(run_dir)
        self.python_executable = python_executable
        self.scripts_dir = (
            Path(scripts_dir) if scripts_dir is not None else DEFAULT_SCRIPTS_DIR
        )
        self.runner = runner or SubprocessHotpotQaCommandRunner()

    def steps(self) -> tuple[HotpotQaPostprocessStep, ...]:
        run_dir = self.run_dir
        return (
            HotpotQaPostprocessStep(
                "summarize_reward_diagnostics",
                "summarize_reward_diagnostics.py",
                (
                    str(run_dir / "reward_diagnostics"),
                    str(run_dir / "reward_summary.json"),
                ),
            ),
            HotpotQaPostprocessStep(
                "summarize_scoring_costs",
                "summarize_scoring_costs.py",
                (
                    str(run_dir / "reward_summary.json"),
                    str(run_dir / "metrics.jsonl"),
                    str(run_dir / "scoring_costs.json"),
                ),
            ),
            HotpotQaPostprocessStep(
                "summarize_deferred_scoring",
                "summarize_deferred_scoring.py",
                (
                    str(run_dir / "deferred_scoring"),
                    str(run_dir / "deferred_scoring_summary.json"),
                ),
            ),
            HotpotQaPostprocessStep(
                REPORT_STEP,
                "report_hotpotqa_run.py",
                (str(run_dir),),
            ),
        )

    def process(self, training_exit_code: int) -> int:
        """Run every post-processing step and return 0 only if all succeed."""
        results: list[dict[str, object]] = []
        failures: list[dict[str, object]] = []
        for step in self.steps():
            if step.name == REPORT_STEP:
                self._write_exit_code(
                    self._final_exit_code(training_exit_code, failures)
                )
            argv = [
                self.python_executable,
                str(self.scripts_dir / step.script),
                *step.arguments,
            ]
            result = self._execute(argv)
            ok = result.returncode == 0
            results.append(
                {
                    "name": step.name,
                    "exit_code": result.returncode,
                    "ok": ok,
                }
            )
            self._append_log(step.name, argv, result)
            if not ok:
                failures.append(
                    {
                        "name": step.name,
                        "exit_code": result.returncode,
                        "error_tail": self._tail(result.output),
                    }
                )
        postprocess_ok = not failures
        final_exit = self._final_exit_code(training_exit_code, failures)
        self._write_exit_code(final_exit)
        self._write_status(
            training_exit_code=training_exit_code,
            postprocess_ok=postprocess_ok,
            final_exit=final_exit,
            results=results,
            failures=failures,
        )
        return 0 if postprocess_ok else 1

    def _execute(self, argv: Sequence[str]) -> HotpotQaCommandResult:
        try:
            return self.runner.run(argv)
        except OSError as error:
            return HotpotQaCommandResult(returncode=127, output=str(error))
        except Exception as error:  # noqa: BLE001 - diagnostics must be recorded
            return HotpotQaCommandResult(
                returncode=1,
                output=f"{type(error).__name__}: {error}",
            )

    def _final_exit_code(
        self,
        training_exit_code: int,
        failures: Sequence[object],
    ) -> int:
        if training_exit_code != 0:
            return training_exit_code
        return 0 if not failures else 1

    def _append_log(
        self,
        name: str,
        argv: Sequence[str],
        result: HotpotQaCommandResult,
    ) -> None:
        timestamp = self._timestamp()
        lines = [
            f"[{timestamp}] step={name} exit_code={result.returncode} "
            f"command={shlex.join(list(argv))}\n"
        ]
        if result.output:
            lines.append(result.output)
            if not result.output.endswith("\n"):
                lines.append("\n")
        self._append_text(LOG_FILE, "".join(lines))

    def _write_status(
        self,
        training_exit_code: int,
        postprocess_ok: bool,
        final_exit: int,
        results: Sequence[dict[str, object]],
        failures: Sequence[dict[str, object]],
    ) -> None:
        payload: dict[str, object] = {
            "schema_version": SCHEMA_VERSION,
            "training_exit_code": int(training_exit_code),
            "postprocess_exit_code": 0 if postprocess_ok else 1,
            "final_exit_code": int(final_exit),
            "ok": bool(postprocess_ok),
            "failed_steps": [
                str(failure["name"]) for failure in failures
            ],
            "steps": list(results),
            "failures": list(failures),
            "log_file": LOG_FILE,
            "updated_at": self._timestamp(),
        }
        self.run_dir.mkdir(parents=True, exist_ok=True)
        (self.run_dir / STATUS_FILE).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    def _write_exit_code(self, code: int) -> None:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        (self.run_dir / EXIT_CODE_FILE).write_text(
            f"{int(code)}\n", encoding="utf-8"
        )

    def _append_text(self, relative: str, text: str) -> None:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        with (self.run_dir / relative).open("a", encoding="utf-8") as handle:
            handle.write(text)

    def _tail(self, text: str) -> str:
        if len(text) <= ERROR_TAIL_CHARS:
            return text
        return text[-ERROR_TAIL_CHARS:]

    def _timestamp(self) -> str:
        return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
