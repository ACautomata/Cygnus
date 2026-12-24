"""Deterministic requirement-to-runtime trace check.

The trace document ``docs/agents/requirement-to-runtime-trace.md`` is the
single source of truth for how core functional requirements reach runtime
behavior.  It carries a fenced ``json requirement-runtime-trace`` block that
lists, for each requirement, the production entry point, the call chain from
that entry point to the runtime effect, and the tests that exercise the entry.

The check is pure filesystem and AST work: it reads the working tree and never
talks to the network or to GitHub.  For every traced requirement it verifies:

* the production entry point exists, is not under ``tests/``, and is an
  executable production entry point (under ``scripts/`` or ``cygnus/cli.py``);
* every entry marker and call-chain marker is present in its file;
* every call-chain step is production code (not under ``tests/``) and, when it
  is not the entry point itself, is referenced by another production file, so a
  component whose only callers are tests cannot count as runtime complete;
  audited patch files count only their added Python import lines, including
  literal ``importlib.import_module`` calls. Removed lines, unchanged context
  and comments never count as callers;
* every traced test exists under ``tests/``, defines the named test function,
  and its module references the production path it exercises.

A missing trace document is reported as ``skipped`` (no evidence yet); a
malformed or failing trace is reported as ``failed``.
"""

from __future__ import annotations

import ast
import json
from dataclasses import dataclass
from pathlib import Path

from check_support import CheckOutcome, FencedBlock

TRACE_PATH = "docs/agents/requirement-to-runtime-trace.md"
TRACE_FENCE = "json requirement-runtime-trace"
PRODUCTION_ROOTS = ("scripts", "cygnus", "patches")
PRODUCTION_ENTRY_PREFIX = "scripts/"
PRODUCTION_ENTRY_FILES = ("cygnus/cli.py",)
SKIPPED_DIRECTORIES = frozenset({"__pycache__", ".git", ".venv", ".lake"})


class TraceError(Exception):
    """The trace document is missing a required field or is malformed."""


@dataclass(frozen=True)
class EntryPoint:
    path: str
    markers: tuple[str, ...]


@dataclass(frozen=True)
class ChainStep:
    step: str
    path: str
    marker: str


@dataclass(frozen=True)
class TraceTest:
    path: str
    name: str
    exercises: str


@dataclass(frozen=True)
class RequirementEntry:
    id: str
    requirement: str
    production_entry: EntryPoint
    call_chain: tuple[ChainStep, ...]
    tests: tuple[TraceTest, ...]


@dataclass(frozen=True)
class TraceDocument:
    version: int
    requirements: tuple[RequirementEntry, ...]

    @classmethod
    def load(cls, root: Path) -> "TraceDocument | None":
        path = root / TRACE_PATH
        if not path.is_file():
            return None
        try:
            text = path.read_text(encoding="utf-8")
        except OSError as error:
            raise TraceError(f"cannot read {TRACE_PATH}: {error}") from error
        block = cls._extract_block(text)
        try:
            payload = json.loads(block)
        except json.JSONDecodeError as error:
            raise TraceError(f"trace block is not valid JSON: {error}") from error
        return cls._from_payload(payload)

    @staticmethod
    def _extract_block(text: str) -> str:
        return FencedBlock.extract(
            text,
            TRACE_FENCE,
            error_type=TraceError,
            label="trace block",
        )

    @classmethod
    def _from_payload(cls, payload: object) -> "TraceDocument":
        if not isinstance(payload, dict):
            raise TraceError("trace block must be a JSON object")
        version = payload.get("version")
        if version != 1:
            raise TraceError("trace block must declare version 1")
        raw_requirements = payload.get("requirements")
        if not isinstance(raw_requirements, list) or not raw_requirements:
            raise TraceError("trace block must define a non-empty 'requirements' list")
        requirements: list[RequirementEntry] = []
        seen: set[str] = set()
        for index, raw in enumerate(raw_requirements):
            entry = cls._parse_requirement(raw, index)
            if entry.id in seen:
                raise TraceError(f"duplicate requirement id: {entry.id}")
            seen.add(entry.id)
            requirements.append(entry)
        return cls(version=1, requirements=tuple(requirements))

    @classmethod
    def _parse_requirement(cls, raw: object, index: int) -> RequirementEntry:
        if not isinstance(raw, dict):
            raise TraceError(f"requirement #{index} must be an object")
        requirement_id = cls._required_text(raw, "id", f"requirement #{index}")
        summary = cls._required_text(raw, "requirement", requirement_id)
        entry = cls._parse_entry_point(raw.get("production_entry"), requirement_id)
        chain = cls._parse_chain(raw.get("call_chain"), requirement_id)
        tests = cls._parse_tests(raw.get("tests"), requirement_id)
        return RequirementEntry(
            id=requirement_id,
            requirement=summary,
            production_entry=entry,
            call_chain=chain,
            tests=tests,
        )

    @classmethod
    def _parse_entry_point(cls, raw: object, requirement_id: str) -> EntryPoint:
        if not isinstance(raw, dict):
            raise TraceError(f"{requirement_id}: production_entry must be an object")
        path = cls._required_text(raw, "path", f"{requirement_id}.production_entry")
        cls._validate_relative_path(path, f"{requirement_id}.production_entry")
        markers = raw.get("markers")
        if (
            not isinstance(markers, list)
            or not markers
            or not all(isinstance(item, str) and item for item in markers)
        ):
            raise TraceError(
                f"{requirement_id}: production_entry.markers must be a non-empty list of strings"
            )
        return EntryPoint(path=path, markers=tuple(markers))

    @classmethod
    def _parse_chain(cls, raw: object, requirement_id: str) -> tuple[ChainStep, ...]:
        if not isinstance(raw, list) or not raw:
            raise TraceError(f"{requirement_id}: call_chain must be a non-empty list")
        steps: list[ChainStep] = []
        for index, item in enumerate(raw):
            if not isinstance(item, dict):
                raise TraceError(f"{requirement_id}: call_chain[{index}] must be an object")
            step = cls._required_text(item, "step", f"{requirement_id}.call_chain[{index}]")
            path = cls._required_text(item, "path", f"{requirement_id}.call_chain[{index}]")
            cls._validate_relative_path(path, f"{requirement_id}.call_chain[{index}]")
            marker = cls._required_text(
                item, "marker", f"{requirement_id}.call_chain[{index}]"
            )
            steps.append(ChainStep(step=step, path=path, marker=marker))
        return tuple(steps)

    @classmethod
    def _parse_tests(cls, raw: object, requirement_id: str) -> tuple[TraceTest, ...]:
        if not isinstance(raw, list) or not raw:
            raise TraceError(f"{requirement_id}: tests must be a non-empty list")
        tests: list[TraceTest] = []
        for index, item in enumerate(raw):
            if not isinstance(item, dict):
                raise TraceError(f"{requirement_id}: tests[{index}] must be an object")
            path = cls._required_text(item, "path", f"{requirement_id}.tests[{index}]")
            cls._validate_relative_path(path, f"{requirement_id}.tests[{index}]")
            name = cls._required_text(item, "name", f"{requirement_id}.tests[{index}]")
            exercises = cls._required_text(
                item, "exercises", f"{requirement_id}.tests[{index}]"
            )
            cls._validate_relative_path(
                exercises, f"{requirement_id}.tests[{index}].exercises"
            )
            tests.append(TraceTest(path=path, name=name, exercises=exercises))
        return tuple(tests)

    @staticmethod
    def _required_text(raw: dict, key: str, origin: str) -> str:
        value = raw.get(key)
        if not isinstance(value, str) or not value.strip():
            raise TraceError(f"{origin} is missing required field '{key}'")
        return value.strip()

    @staticmethod
    def _validate_relative_path(value: str, origin: str) -> None:
        path = Path(value)
        if path.is_absolute() or ".." in path.parts:
            raise TraceError(f"{origin}: path must be repository-relative: {value}")


class TraceValidator:
    """Validate a parsed trace document against the working tree."""

    def __init__(self, root: Path) -> None:
        self.root = root

    def validate(self, document: TraceDocument) -> CheckOutcome:
        lines: list[str] = []
        violations: list[str] = []
        for requirement in document.requirements:
            requirement_violations = self._validate_requirement(requirement)
            if requirement_violations:
                violations.extend(requirement_violations)
            else:
                lines.append(f"ok: {requirement.id}")
        output = "\n".join(lines + violations)
        if violations:
            return CheckOutcome(
                "requirement-trace",
                "failed",
                reason=f"{len(violations)} requirement-trace violation(s)",
                returncode=1,
                output=output,
            )
        return CheckOutcome(
            "requirement-trace", "passed", returncode=0, output=output
        )

    def _validate_requirement(self, requirement: RequirementEntry) -> list[str]:
        violations: list[str] = []
        entry = requirement.production_entry
        violations.extend(self._validate_entry_point(requirement.id, entry))
        violations.extend(self._validate_chain(requirement))
        violations.extend(self._validate_tests(requirement))
        return violations

    def _validate_entry_point(
        self, requirement_id: str, entry: EntryPoint
    ) -> list[str]:
        violations: list[str] = []
        if self._is_test_path(entry.path):
            violations.append(
                f"{requirement_id}: {entry.path}: component whose only callers are "
                "tests cannot be runtime complete"
            )
            return violations
        if not self._is_production_entry_point(entry.path):
            violations.append(
                f"{requirement_id}: {entry.path}: production entry must be an "
                "executable production entry point (scripts/ or cygnus/cli.py)"
            )
        text = self._read(entry.path)
        if text is None:
            violations.append(
                f"{requirement_id}: production entry not found: {entry.path}"
            )
            return violations
        for marker in entry.markers:
            if marker not in text:
                violations.append(
                    f"{requirement_id}: {entry.path}: marker not found: {marker!r}"
                )
        return violations

    def _validate_chain(self, requirement: RequirementEntry) -> list[str]:
        violations: list[str] = []
        entry_path = requirement.production_entry.path
        first = requirement.call_chain[0]
        if first.path != entry_path:
            violations.append(
                f"{requirement.id}: call_chain must start at the production entry "
                f"point {entry_path}, got {first.path}"
            )
        for step in requirement.call_chain:
            if self._is_test_path(step.path):
                violations.append(
                    f"{requirement.id}: {step.path}: component whose only callers "
                    "are tests cannot be runtime complete"
                )
                continue
            text = self._read(step.path)
            if text is None:
                violations.append(
                    f"{requirement.id}: call-chain step not found: {step.path}"
                )
                continue
            if step.marker not in text:
                violations.append(
                    f"{requirement.id}: {step.path}: marker not found: {step.marker!r}"
                )
            if step.path != entry_path and not self._has_production_caller(step.path):
                violations.append(
                    f"{requirement.id}: {step.path}: no production caller outside "
                    "tests; a component whose only callers are tests cannot be "
                    "runtime complete"
                )
        return violations

    def _validate_tests(self, requirement: RequirementEntry) -> list[str]:
        violations: list[str] = []
        traced_paths = {requirement.production_entry.path} | {
            step.path for step in requirement.call_chain
        }
        for test in requirement.tests:
            if not self._is_test_path(test.path):
                violations.append(
                    f"{requirement.id}: {test.path}: traced test must live under tests/"
                )
                continue
            text = self._read(test.path)
            if text is None:
                violations.append(
                    f"{requirement.id}: traced test file not found: {test.path}"
                )
                continue
            if not self._defines_test(text, test.name):
                violations.append(
                    f"{requirement.id}: {test.path}: test not found: {test.name}"
                )
            if test.exercises not in traced_paths:
                violations.append(
                    f"{requirement.id}: {test.path}: exercises {test.exercises} "
                    "is not a traced production path"
                )
            if not self._references_path(text, test.exercises):
                violations.append(
                    f"{requirement.id}: {test.path}: test {test.name} does not "
                    f"reference {test.exercises}"
                )
        return violations

    def _read(self, relative: str) -> str | None:
        path = self.root / relative
        if not path.is_file():
            return None
        try:
            return path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return None

    @staticmethod
    def _is_test_path(relative: str) -> bool:
        parts = Path(relative).parts
        return "tests" in parts or Path(relative).name.startswith("test_")

    @staticmethod
    def _is_production_entry_point(relative: str) -> bool:
        return relative.startswith(PRODUCTION_ENTRY_PREFIX) or (
            relative in PRODUCTION_ENTRY_FILES
        )

    def _production_files(self) -> list[Path]:
        found: list[Path] = []
        for root_name in PRODUCTION_ROOTS:
            directory = self.root / root_name
            if not directory.is_dir():
                continue
            for path in directory.rglob("*"):
                if not path.is_file():
                    continue
                if any(part in SKIPPED_DIRECTORIES for part in path.parts):
                    continue
                if path.suffix not in (".py", ".sh", ".patch"):
                    continue
                found.append(path)
        return sorted(found)

    @staticmethod
    def _module_name(relative: str) -> str:
        parts = list(Path(relative).with_suffix("").parts)
        if parts and parts[-1] == "__init__":
            parts = parts[:-1]
        return ".".join(parts)

    @staticmethod
    def _python_references_module(source: str, module: str) -> bool:
        """True when Python source imports the module (never a comment/string)."""
        try:
            tree = ast.parse(source)
        except SyntaxError:
            return False
        parent, _, leaf = module.rpartition(".")
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == module or alias.name.startswith(
                        module + "."
                    ):
                        return True
            elif isinstance(node, ast.ImportFrom):
                if node.level:
                    continue
                imported = node.module or ""
                if imported == module or imported.startswith(module + "."):
                    return True
                if (
                    parent
                    and imported == parent
                    and any(alias.name == leaf for alias in node.names)
                ):
                    return True
        return False

    @staticmethod
    def _python_references_path(source: str, relative: str) -> bool:
        """True when Python code carries the path in a non-docstring string."""
        try:
            tree = ast.parse(source)
        except SyntaxError:
            return False
        docstrings: set[int] = set()
        for node in ast.walk(tree):
            if isinstance(
                node,
                (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef),
            ):
                body = getattr(node, "body", [])
                if (
                    body
                    and isinstance(body[0], ast.Expr)
                    and isinstance(body[0].value, ast.Constant)
                    and isinstance(body[0].value.value, str)
                ):
                    docstrings.add(id(body[0].value))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and id(node) not in docstrings
                and relative in node.value
            ):
                return True
        return False

    @staticmethod
    def _shell_code_lines(text: str) -> list[str]:
        """Shell lines with full-line and trailing comments removed."""
        lines: list[str] = []
        for line in text.splitlines():
            stripped = line.lstrip()
            if not stripped or stripped.startswith("#"):
                continue
            cut = len(line)
            for index, character in enumerate(line):
                if character == "#" and (
                    index == 0 or line[index - 1].isspace()
                ):
                    cut = index
                    break
            code = line[:cut].strip()
            if code:
                lines.append(code)
        return lines

    @classmethod
    def _shell_references(
        cls, text: str, relative: str, module: str | None
    ) -> bool:
        needles = [relative]
        needles.append(module if module is not None else Path(relative).name)
        for line in cls._shell_code_lines(text):
            if any(needle in line for needle in needles):
                return True
        return False

    def _has_production_caller(self, relative: str) -> bool:
        target = (self.root / relative).resolve()
        is_python = Path(relative).suffix == ".py"
        module = self._module_name(relative) if is_python else None
        for path in self._production_files():
            if path.resolve() == target:
                continue
            try:
                text = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            if path.suffix == ".py":
                if module is not None:
                    if self._python_references_module(text, module):
                        return True
                elif self._python_references_path(text, relative):
                    return True
            elif path.suffix == ".sh":
                if self._shell_references(text, relative, module):
                    return True
            elif path.suffix == ".patch" and module is not None:
                if self._patch_references_module(text, module):
                    return True
        return False

    @staticmethod
    def _patch_references_module(source: str, module: str) -> bool:
        """Match executable imports introduced by an audited patch."""
        for line in source.splitlines():
            if not line.startswith("+") or line.startswith("+++"):
                continue
            statement = line[1:].strip()
            if statement.startswith("#"):
                continue
            if TraceValidator._python_references_module(statement, module):
                return True
            try:
                tree = ast.parse(statement)
            except SyntaxError:
                continue
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call):
                    continue
                function = node.func
                if not (
                    isinstance(function, ast.Attribute)
                    and function.attr == "import_module"
                    and isinstance(function.value, ast.Name)
                    and function.value.id == "importlib"
                ):
                    continue
                if not node.args:
                    continue
                argument = node.args[0]
                if isinstance(argument, ast.Constant) and argument.value == module:
                    return True
        return False

    @staticmethod
    def _defines_test(source: str, name: str) -> bool:
        try:
            tree = ast.parse(source)
        except SyntaxError:
            return False
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if node.name == name:
                    return True
        return False

    @staticmethod
    def _references_path(source: str, relative: str) -> bool:
        return relative in source or Path(relative).name in source


class RequirementTraceCheck:
    """Facade check: core requirements trace from production entry to runtime."""

    name = "requirement-trace"

    def run(self, ctx: object) -> CheckOutcome:
        root = Path(getattr(ctx, "root"))
        try:
            document = TraceDocument.load(root)
        except TraceError as error:
            return CheckOutcome(
                self.name,
                "failed",
                reason="invalid requirement trace",
                returncode=1,
                output=str(error),
            )
        if document is None:
            return CheckOutcome(
                self.name,
                "skipped",
                reason=f"no requirement trace document found at {TRACE_PATH}",
            )
        return TraceValidator(root).validate(document)
