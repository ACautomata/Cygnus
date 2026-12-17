#!/usr/bin/env python3
"""Repository-owned validation facade shared by local runs and pull-request CI.

Every deterministic check registers once in ``CHECKS`` with the scopes it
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
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Literal

sys.path.insert(0, str(Path(__file__).resolve().parent))
from doc_layout import check_document_layout  # noqa: E402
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
class CheckResult:
    name: str
    status: Status
    reason: str = ""
    command: list[str] = field(default_factory=list)
    returncode: int | None = None
    output: str = ""


@dataclass
class Check:
    name: str
    scopes: frozenset[str]
    run: Callable[[Context], CheckResult]


CHECKS: list[Check] = []


def register(check: Check) -> None:
    """Add a check to the facade. Later tickets extend validation here."""
    if any(existing.name == check.name for existing in CHECKS):
        raise ValueError(f"duplicate check name: {check.name}")
    CHECKS.append(check)


def _tail(text: str, limit: int = 8000) -> str:
    return text if len(text) <= limit else text[-limit:]


def _run_command(
    name: str, command: list[str], cwd: Path
) -> CheckResult:
    completed = subprocess.run(
        command,
        cwd=cwd,
        capture_output=True,
        text=True,
        check=False,
    )
    output = _tail(completed.stdout + completed.stderr)
    status: Status = "passed" if completed.returncode == 0 else "failed"
    return CheckResult(
        name=name,
        status=status,
        command=command,
        returncode=completed.returncode,
        output=output,
    )


def _run_pytest(name: str, command: list[str], cwd: Path) -> CheckResult:
    result = _run_command(name, command, cwd)
    if result.returncode == 5:
        # pytest exit code 5 means no tests were collected.
        result.status = "skipped"
        result.reason = "no tests collected"
    return result


def _git_lines(root: Path, *args: str) -> list[str]:
    completed = subprocess.run(
        ["git", "-C", str(root), *args],
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(completed.stderr.strip() or f"git {' '.join(args)} failed")
    return [line for line in completed.stdout.splitlines() if line.strip()]


def changed_files(root: Path, base: str) -> list[str]:
    """Files changed relative to ``base``, including untracked files."""
    tracked = _git_lines(root, "diff", "--name-only", "--diff-filter=ACMR", base)
    untracked = _git_lines(root, "ls-files", "--others", "--exclude-standard")
    return sorted(set(tracked) | set(untracked))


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
                    str(found.relative_to(root)) for found in directory.rglob("test_*.py")
                )
        elif parts and parts[0] == "scripts":
            directory = root / "tests" / "adapters"
            if directory.is_dir():
                selected.update(
                    str(found.relative_to(root)) for found in directory.rglob("test_*.py")
                )
    return sorted(selected)


def run_python_tests(ctx: Context) -> CheckResult:
    name = "python-tests"
    if ctx.scope == "full":
        command = [sys.executable, "-m", "pytest", "-q", "-m", "not proof"]
        return _run_pytest(name, command, ctx.root)

    try:
        changed = changed_files(ctx.root, ctx.base)
    except RuntimeError as error:
        return CheckResult(name, "failed", reason=str(error), output=str(error))

    selected = set(targeted_tests(ctx.root, changed))
    if ctx.scope == "merge":
        selected.update(
            relative
            for relative in SHARED_CONTRACT_TESTS
            if (ctx.root / relative).is_file()
        )
    if not selected:
        return CheckResult(
            name,
            "skipped",
            reason=f"no targeted tests for changes relative to {ctx.base}",
        )
    command = [sys.executable, "-m", "pytest", "-q", "-m", "not proof", *sorted(selected)]
    return _run_pytest(name, command, ctx.root)


def _tracked_files(root: Path) -> list[str]:
    try:
        return _git_lines(root, "ls-files")
    except RuntimeError:
        skipped_dirs = {".git", ".venv", ".lake", "node_modules", "__pycache__"}
        found: list[str] = []
        for path in root.rglob("*"):
            if not path.is_file():
                continue
            if any(part in skipped_dirs for part in path.relative_to(root).parts):
                continue
            found.append(str(path.relative_to(root)))
        return sorted(found)


def discover_shell_scripts(root: Path) -> list[Path]:
    scripts: set[Path] = set()
    scripts_dir = root / "scripts"
    if scripts_dir.is_dir():
        scripts.update(path for path in scripts_dir.rglob("*.sh") if path.is_file())
    for relative in _tracked_files(root):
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


def run_shell_syntax(ctx: Context) -> CheckResult:
    name = "shell-syntax"
    scripts = discover_shell_scripts(ctx.root)
    if not scripts:
        return CheckResult(name, "skipped", reason="no shell entry points found")
    command = ["bash", "-n", *[str(path.relative_to(ctx.root)) for path in scripts]]
    failures: list[str] = []
    lines: list[str] = []
    for path in scripts:
        relative = str(path.relative_to(ctx.root))
        completed = subprocess.run(
            ["bash", "-n", str(path)],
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
    if failures:
        return CheckResult(name, "failed", command=command, returncode=1, output=output)
    return CheckResult(name, "passed", command=command, returncode=0, output=output)


def run_proof(ctx: Context) -> CheckResult:
    name = "proof"
    command = [sys.executable, "-m", "pytest", "-q", "-m", "proof"]
    result = _run_command(name, command, ctx.root)
    if result.returncode == 5:
        # pytest exit code 5 means no tests were collected. A proof run that
        # executed nothing is a failure, never a green or skipped result.
        result.status = "failed"
        result.reason = "no proof-marked tests collected"
    return result


def run_doc_layout(ctx: Context) -> CheckResult:
    name = "doc-layout"
    result = check_document_layout(ctx.root)
    return CheckResult(
        name=name,
        status=result.status,
        reason=result.reason,
        output=result.output,
    )


def _not_implemented(name: str, ticket: int) -> Callable[[Context], CheckResult]:
    def run(ctx: Context) -> CheckResult:
        return CheckResult(name, "skipped", reason=f"not yet implemented (ticket {ticket})")

    return run


register(Check("python-tests", frozenset({"ticket", "merge", "full"}), run_python_tests))
register(Check("shell-syntax", frozenset({"ticket", "merge", "full"}), run_shell_syntax))
register(Check("proof", frozenset({"full", "proof"}), run_proof))
register(
    Check(
        "doc-layout",
        frozenset({"ticket", "merge", "full"}),
        run_doc_layout,
    )
)
register(
    Check(
        "python-standards",
        frozenset({"ticket", "merge", "full"}),
        PythonStandardsCheck().run,
    )
)
register(
    Check(
        "requirement-trace",
        frozenset({"ticket", "merge", "full"}),
        RequirementTraceCheck().run,
    )
)
register(
    Check(
        "proof-docs",
        frozenset({"full"}),
        ProofDocsCheck().run,
    )
)


def select_checks(scope: str, names: list[str] | None) -> list[Check]:
    if names:
        known = {check.name: check for check in CHECKS}
        unknown = [name for name in names if name not in known]
        if unknown:
            raise ValueError(f"unknown check name(s): {', '.join(unknown)}")
        return [check for check in CHECKS if check.name in set(names)]
    return [check for check in CHECKS if scope in check.scopes]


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
    parser.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        selected = select_checks(args.scope, args.checks)
    except ValueError as error:
        print(str(error), file=sys.stderr)
        return 2

    ctx = Context(root=ROOT, scope=args.scope, base=args.base)
    results = [check.run(ctx) for check in selected]

    summary = {
        "passed": sum(1 for result in results if result.status == "passed"),
        "failed": sum(1 for result in results if result.status == "failed"),
        "skipped": sum(1 for result in results if result.status == "skipped"),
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


if __name__ == "__main__":
    raise SystemExit(main())
