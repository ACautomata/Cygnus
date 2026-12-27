#!/usr/bin/env python3
"""Repository-owned validation facade shared by local runs and pull-request CI.

Every deterministic check registers once in the facade with the scopes it
belongs to.  The facade selects checks by scope (or by explicit ``--check``),
runs each independently, and reports one of three states per check: passed,
failed, or skipped with a reason.  A skipped check is never reported as passed.

Scopes:
  ticket  fast, targeted checks for work in progress (no full test suite)
  merge   affected tests plus shared production contract tests
  full    complete Python regression plus every registered deterministic check
  proof   proof checks only

Exit codes: 0 when no selected check failed, 1 when any check failed,
2 for invalid command-line usage.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import Callable, Literal

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_support import CheckOutcome, FileWalk, GitFiles  # noqa: E402
from contribution_policy import ContributionPolicyCheck  # noqa: E402
from doc_layout import DocumentLayoutCheck  # noqa: E402
from proof_counts import ProofDocsCheck  # noqa: E402
from python_standards import PythonStandardsCheck  # noqa: E402
from requirement_trace import RequirementTraceCheck  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

SCOPES = ("ticket", "merge", "full", "proof")

# Shared production contract tests run by the merge scope after every merge.
SHARED_CONTRACT_TESTS = (
    "tests/adapters/test_arm_launcher_wiring.py",
    "tests/adapters/test_arm_record_precheck.py",
    "tests/adapters/test_arm_delegation.py",
    "tests/adapters/test_arm_deployment_file.py",
    "tests/adapters/test_two_arms.py",
)

Status = Literal["passed", "failed", "skipped"]


@dataclass
class Context:
    root: Path
    scope: str
    base: str


@dataclass
class Check:
    name: str
    scopes: frozenset[str]
    run: Callable[[Context], CheckOutcome]


class ValidationFacade:
    """Register, select, and run the repository's deterministic checks."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.checks: list[Check] = []
        self._register_default_checks()

    def _register_default_checks(self) -> None:
        self.register(
            Check(
                "python-tests",
                frozenset({"ticket", "merge", "full"}),
                self.run_python_tests,
            )
        )
        self.register(
            Check("installed-example", frozenset({"full"}), self.run_installed_example)
        )
        self.register(
            Check(
                "shell-syntax",
                frozenset({"ticket", "merge", "full"}),
                self.run_shell_syntax,
            )
        )
        self.register(
            Check("proof", frozenset({"full", "proof"}), self.run_proof)
        )
        self.register(
            Check(
                "reward-identity",
                frozenset({"full", "proof"}),
                lambda ctx: self._run_command(
                    "reward-identity",
                    [sys.executable, "-m", "scripts.reward_identity"],
                    ctx.root,
                ),
            )
        )
        self.register(
            Check(
                "doc-layout",
                frozenset({"ticket", "merge", "full"}),
                self.run_doc_layout,
            )
        )
        self.register(
            Check(
                "readme-contract",
                frozenset({"ticket", "merge", "full"}),
                self.run_readme_contract,
            )
        )
        self.register(
            Check(
                "python-standards",
                frozenset({"ticket", "merge", "full"}),
                PythonStandardsCheck().run,
            )
        )
        self.register(
            Check(
                "requirement-trace",
                frozenset({"ticket", "merge", "full"}),
                RequirementTraceCheck().run,
            )
        )
        self.register(
            Check(
                "contribution-policy",
                frozenset({"ticket", "merge", "full"}),
                lambda ctx: ContributionPolicyCheck(ctx.root).run(),
            )
        )
        self.register(
            Check(
                "proof-docs",
                frozenset({"full"}),
                ProofDocsCheck().run,
            )
        )

    def register(self, check: Check) -> None:
        """Add a check to the facade. Later tickets extend validation here."""
        if any(existing.name == check.name for existing in self.checks):
            raise ValueError(f"duplicate check name: {check.name}")
        self.checks.append(check)

    @staticmethod
    def _tail(text: str, limit: int = 8000) -> str:
        return text if len(text) <= limit else text[-limit:]

    @classmethod
    def _run_command(
        cls, name: str, command: list[str], cwd: Path, *, env: dict[str, str] | None = None
    ) -> CheckOutcome:
        completed = subprocess.run(
            command,
            cwd=cwd,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        output = cls._tail(completed.stdout + completed.stderr)
        status: Status = "passed" if completed.returncode == 0 else "failed"
        return CheckOutcome(
            name=name,
            status=status,
            command=command,
            returncode=completed.returncode,
            output=output,
        )

    @classmethod
    def _run_pytest(
        cls, name: str, command: list[str], cwd: Path
    ) -> CheckOutcome:
        result = cls._run_command(name, command, cwd)
        if result.returncode == 5:
            # pytest exit code 5 means no tests were collected.
            result.status = "skipped"
            result.reason = "no tests collected"
        return result

    @staticmethod
    def changed_files(root: Path, base: str) -> list[str]:
        """Files changed relative to ``base``, including untracked files."""
        return GitFiles.changed(root, base)

    @staticmethod
    def targeted_tests(root: Path, changed: list[str]) -> list[str]:
        """Map changed files to the tests that exercise them."""
        selected: set[str] = set()
        for relative in changed:
            path = Path(relative)
            if (
                relative.startswith("tests/")
                and path.name.startswith("test_")
                and path.suffix == ".py"
                and (root / relative).is_file()
            ):
                selected.add(relative)
                continue
            parts = path.parts
            if len(parts) > 2 and parts[0] == "cygnus":
                directory = root / "tests" / parts[1]
                if directory.is_dir():
                    selected.update(
                        str(found.relative_to(root))
                        for found in directory.rglob("test_*.py")
                    )
            elif parts and parts[0] == "scripts":
                directory = root / "tests" / "adapters"
                if directory.is_dir():
                    selected.update(
                        str(found.relative_to(root))
                        for found in directory.rglob("test_*.py")
                    )
        return sorted(selected)

    def run_installed_example(self, ctx: Context) -> CheckOutcome:
        name = "installed-example"
        with tempfile.TemporaryDirectory() as directory:
            project_env = Path(directory) / "venv"
            install = self._run_command(
                name,
                ["uv", "sync", "--frozen", "--no-dev", "--no-editable"],
                ctx.root,
                env={**os.environ, "UV_PROJECT_ENVIRONMENT": str(project_env)},
            )
            if install.status != "passed":
                return install
            # Only the wheel and its runtime dependencies are visible to the demo.
            binaries = project_env / "bin"
            return self._run_command(
                name,
                [str(binaries / "python"), "-I", "-m", "cygnus.cli"],
                ctx.root,
                env={**os.environ, "PATH": str(binaries)},
            )

    def run_python_tests(self, ctx: Context) -> CheckOutcome:
        name = "python-tests"
        if ctx.scope == "full":
            command = [sys.executable, "-m", "pytest", "-q", "-m", "not proof"]
            return self._run_pytest(name, command, ctx.root)

        try:
            changed = self.changed_files(ctx.root, ctx.base)
        except RuntimeError as error:
            return CheckOutcome(
                name, "failed", reason=str(error), output=str(error)
            )

        selected = set(self.targeted_tests(ctx.root, changed))
        if ctx.scope == "merge":
            selected.update(
                relative
                for relative in SHARED_CONTRACT_TESTS
                if (ctx.root / relative).is_file()
            )
        if not selected:
            return CheckOutcome(
                name,
                "skipped",
                reason=f"no targeted tests for changes relative to {ctx.base}",
            )
        command = [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-m",
            "not proof",
            *sorted(selected),
        ]
        return self._run_pytest(name, command, ctx.root)

    @staticmethod
    def _tracked_files(root: Path) -> list[str]:
        tracked = GitFiles.tracked(root)
        if tracked is not None:
            return tracked
        return FileWalk.files(
            root, {".git", ".venv", ".lake", "node_modules", "__pycache__"}
        )

    @classmethod
    def discover_shell_scripts(cls, root: Path) -> list[Path]:
        scripts: set[Path] = set()
        scripts_dir = root / "scripts"
        if scripts_dir.is_dir():
            scripts.update(
                path for path in scripts_dir.rglob("*.sh") if path.is_file()
            )
        for relative in cls._tracked_files(root):
            path = root / relative
            if path in scripts or not path.is_file():
                continue
            if path.suffix == ".sh":
                scripts.add(path)
                continue
            try:
                with path.open("rb") as handle:
                    first_line = handle.readline(128)
            except OSError:
                continue
            if first_line.startswith(b"#!") and (
                b"bash" in first_line or b"/sh" in first_line
            ):
                scripts.add(path)
        return sorted(scripts)

    def run_shell_syntax(self, ctx: Context) -> CheckOutcome:
        name = "shell-syntax"
        scripts = self.discover_shell_scripts(ctx.root)
        if not scripts:
            return CheckOutcome(
                name, "skipped", reason="no shell entry points found"
            )
        commands: list[list[str]] = []
        failures: list[str] = []
        lines: list[str] = []
        for path in scripts:
            relative = str(path.relative_to(ctx.root))
            command = ["bash", "-n", relative]
            commands.append(command)
            completed = subprocess.run(
                command,
                cwd=ctx.root,
                capture_output=True,
                text=True,
                check=False,
            )
            if completed.returncode == 0:
                lines.append(f"ok: {relative}")
            else:
                lines.append(f"failed: {relative}")
                failures.append(f"{relative}: {completed.stderr.strip()}")
        output = "\n".join(lines + failures)
        reported = [" ".join(command) for command in commands]
        if failures:
            return CheckOutcome(
                name,
                "failed",
                command=reported,
                returncode=1,
                output=output,
            )
        return CheckOutcome(
            name, "passed", command=reported, returncode=0, output=output
        )

    def run_proof(self, ctx: Context) -> CheckOutcome:
        name = "proof"
        command = [sys.executable, "-m", "pytest", "-q", "-m", "proof"]
        result = self._run_command(name, command, ctx.root)
        if result.returncode == 5:
            # pytest exit code 5 means no tests were collected. A proof run
            # that executed nothing is a failure, never green or skipped.
            result.status = "failed"
            result.reason = "no proof-marked tests collected"
        return result

    def run_doc_layout(self, ctx: Context) -> CheckOutcome:
        return DocumentLayoutCheck.check(ctx.root)

    @staticmethod
    def run_readme_contract(ctx: Context) -> CheckOutcome:
        # Other checks can still run with only the Python standard library.
        try:
            module = import_module("readme_contract")
        except ModuleNotFoundError as error:
            return CheckOutcome(
                "readme-contract", "failed", reason=f"{error}. Run uv sync."
            )
        return module.ReadmeContractCheck.check(ctx.root)

    def select_checks(
        self, scope: str, names: list[str] | None
    ) -> list[Check]:
        if names:
            known = {check.name: check for check in self.checks}
            unknown = [name for name in names if name not in known]
            if unknown:
                raise ValueError(
                    f"unknown check name(s): {', '.join(unknown)}"
                )
            return [
                check for check in self.checks if check.name in set(names)
            ]
        return [check for check in self.checks if scope in check.scopes]

    @staticmethod
    def parse_args(argv: list[str] | None) -> argparse.Namespace:
        parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
        parser.add_argument("--scope", choices=SCOPES, required=True)
        parser.add_argument(
            "--check",
            action="append",
            dest="checks",
            metavar="NAME",
            help="run only the named check (repeatable)",
        )
        parser.add_argument(
            "--base",
            default="HEAD",
            metavar="REF",
            help="git ref used to find changed files for targeted checks (default: HEAD)",
        )
        parser.add_argument(
            "--json", action="store_true", help="emit machine-readable JSON"
        )
        return parser.parse_args(argv)

    def run(self, argv: list[str] | None = None) -> int:
        args = self.parse_args(argv)
        try:
            selected = self.select_checks(args.scope, args.checks)
        except ValueError as error:
            print(str(error), file=sys.stderr)
            return 2

        ctx = Context(root=self.root, scope=args.scope, base=args.base)
        results = [check.run(ctx) for check in selected]

        summary = {
            "passed": sum(1 for result in results if result.status == "passed"),
            "failed": sum(1 for result in results if result.status == "failed"),
            "skipped": sum(
                1 for result in results if result.status == "skipped"
            ),
        }

        if args.json:
            payload = {
                "scope": args.scope,
                "base": args.base,
                "checks": [
                    {
                        "name": result.name,
                        "status": result.status,
                        "reason": result.reason,
                        "command": result.command,
                        "returncode": result.returncode,
                        "output": result.output,
                    }
                    for result in results
                ],
                "summary": summary,
            }
            print(json.dumps(payload, indent=2))
        else:
            print(f"scope: {args.scope}")
            for result in results:
                if result.status == "skipped":
                    print(f"[SKIPPED] {result.name}: {result.reason}")
                elif result.status == "passed":
                    print(f"[PASSED] {result.name}")
                else:
                    print(f"[FAILED] {result.name}")
                    if result.reason:
                        print(f"  reason: {result.reason}")
                    if result.output:
                        for line in result.output.splitlines():
                            print(f"  {line}")
            print(
                f"summary: {summary['passed']} passed, "
                f"{summary['failed']} failed, {summary['skipped']} skipped"
            )

        return 1 if summary["failed"] else 0


def main(argv: list[str] | None = None) -> int:
    return ValidationFacade(ROOT).run(argv)


if __name__ == "__main__":
    raise SystemExit(main())
