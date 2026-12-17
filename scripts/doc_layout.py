"""Deterministic document-layout check driven by the document policy.

The policy file ``docs/agents/document-policy.md`` is the single source of
truth: it carries a fenced ``json doc-layout-policy`` block that lists every
admitted document category (with its path globs) and the path/heading patterns
that identify transient content.  Adding a new category therefore requires an
explicit edit to the policy file; choosing a new directory is not enough.

The check is pure filesystem work: it reads tracked and untracked files from
the working tree (falling back to a directory walk outside Git) and never
talks to the network or to GitHub.
"""

from __future__ import annotations

import fnmatch
import json
from pathlib import Path

from check_support import CheckOutcome, FencedBlock, FileWalk, GitFiles

POLICY_PATH = "docs/agents/document-policy.md"
POLICY_FENCE = "json doc-layout-policy"
DEFAULT_EXTENSIONS = (".md", ".tex")
DEFAULT_CHECKED_ROOTS = ("docs/",)
SKIPPED_DIRS = {
    ".git",
    ".venv",
    ".lake",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "node_modules",
    "__pycache__",
}


class PolicyError(Exception):
    """The document policy is missing a required field or is malformed."""


class DocumentPolicy:
    """Load and validate the machine-readable document policy."""

    @staticmethod
    def extract_block(text: str) -> str:
        return FencedBlock.extract(
            text,
            POLICY_FENCE,
            error_type=PolicyError,
            label="policy block",
        )

    @staticmethod
    def validate(policy: object) -> dict:
        if not isinstance(policy, dict):
            raise PolicyError("policy block must be a JSON object")
        categories = policy.get("categories")
        if not isinstance(categories, list) or not categories:
            raise PolicyError(
                "policy must define a non-empty 'categories' list"
            )
        seen: set[str] = set()
        for index, category in enumerate(categories):
            if not isinstance(category, dict):
                raise PolicyError(f"category #{index} must be an object")
            for field in ("id", "audience", "lifetime", "admission"):
                value = category.get(field)
                if not isinstance(value, str) or not value.strip():
                    raise PolicyError(
                        f"category #{index} is missing required field '{field}'"
                    )
            paths = category.get("paths")
            if (
                not isinstance(paths, list)
                or not paths
                or not all(isinstance(item, str) and item for item in paths)
            ):
                raise PolicyError(
                    f"category '{category['id']}' must list non-empty 'paths'"
                )
            if category["id"] in seen:
                raise PolicyError(f"duplicate category id: {category['id']}")
            seen.add(category["id"])

        transient = policy.get("transient")
        if not isinstance(transient, dict):
            raise PolicyError("policy must define a 'transient' object")
        for field in ("path_patterns", "heading_markers"):
            values = transient.get(field)
            if not isinstance(values, list) or not all(
                isinstance(item, str) for item in values
            ):
                raise PolicyError(
                    f"transient.{field} must be a list of strings"
                )

        extensions = policy.get("document_extensions")
        if not isinstance(extensions, list) or not all(
            isinstance(item, str) for item in extensions
        ):
            raise PolicyError("document_extensions must be a list of strings")
        roots = policy.get("checked_roots")
        if not isinstance(roots, list) or not all(
            isinstance(item, str) for item in roots
        ):
            raise PolicyError("checked_roots must be a list of strings")
        return policy

    @classmethod
    def load(cls, root: Path) -> dict | None:
        """Return the parsed policy, or ``None`` when the policy file is absent."""
        path = root / POLICY_PATH
        if not path.is_file():
            return None
        try:
            text = path.read_text(encoding="utf-8")
        except OSError as error:
            raise PolicyError(f"cannot read {POLICY_PATH}: {error}") from error
        block = cls.extract_block(text)
        try:
            parsed = json.loads(block)
        except json.JSONDecodeError as error:
            raise PolicyError(
                f"policy block is not valid JSON: {error}"
            ) from error
        return cls.validate(parsed)


class DocumentLayoutCheck:
    """Deterministic document-layout check driven by the document policy."""

    name = "doc-layout"

    @staticmethod
    def is_document(
        relative: str, extensions: list[str], roots: list[str]
    ) -> bool:
        if any(relative.startswith(root) for root in roots):
            return True
        return any(relative.endswith(extension) for extension in extensions)

    @staticmethod
    def all_files(root: Path) -> list[str]:
        git_files = GitFiles.all_files(root)
        if git_files is not None:
            return git_files
        return FileWalk.files(root, SKIPPED_DIRS)

    @classmethod
    def document_files(cls, root: Path, policy: dict | None) -> list[str]:
        extensions = (
            list(policy.get("document_extensions", DEFAULT_EXTENSIONS))
            if policy
            else list(DEFAULT_EXTENSIONS)
        )
        roots = (
            list(policy.get("checked_roots", DEFAULT_CHECKED_ROOTS))
            if policy
            else list(DEFAULT_CHECKED_ROOTS)
        )
        return [
            relative
            for relative in cls.all_files(root)
            if cls.is_document(relative, extensions, roots)
        ]

    @staticmethod
    def match_any(relative: str, patterns: list[str]) -> str | None:
        lowered = relative.lower()
        for pattern in patterns:
            if fnmatch.fnmatchcase(
                relative, pattern
            ) or fnmatch.fnmatchcase(lowered, pattern.lower()):
                return pattern
        return None

    @staticmethod
    def heading_violation(text: str, markers: list[str]) -> str | None:
        for line in text.splitlines():
            stripped = line.lstrip()
            if not stripped.startswith("#"):
                continue
            heading = stripped.lstrip("#").strip().lower()
            for marker in markers:
                if marker.lower() in heading:
                    return marker
        return None

    @classmethod
    def classify(cls, relative: str, categories: list[dict]) -> list[str]:
        matched: list[str] = []
        for category in categories:
            if cls.match_any(relative, category["paths"]):
                matched.append(category["id"])
        return matched

    @classmethod
    def check(cls, root: Path) -> CheckOutcome:
        try:
            policy = DocumentPolicy.load(root)
        except PolicyError as error:
            return CheckOutcome(
                cls.name, "failed", reason=str(error), output=str(error)
            )

        if policy is None:
            documents = cls.document_files(root, None)
            if not documents:
                return CheckOutcome(
                    cls.name,
                    "skipped",
                    reason="no document policy and no documents to classify",
                )
            return CheckOutcome(
                cls.name,
                "failed",
                reason=f"document policy not found at {POLICY_PATH}",
                output=(
                    f"document policy not found at {POLICY_PATH}; "
                    f"cannot classify {len(documents)} document(s)"
                ),
            )

        categories = policy["categories"]
        transient = policy["transient"]
        path_patterns = transient["path_patterns"]
        heading_markers = transient["heading_markers"]

        lines: list[str] = []
        violations: list[str] = []

        for relative in cls.document_files(root, policy):
            pattern = cls.match_any(relative, path_patterns)
            if pattern is not None:
                violations.append(
                    f"{relative}: transient document path matches forbidden pattern '{pattern}'"
                )
                continue

            path = root / relative
            try:
                text = path.read_text(encoding="utf-8", errors="replace")
            except OSError as error:
                violations.append(
                    f"{relative}: cannot read document: {error}"
                )
                continue

            marker = cls.heading_violation(text, heading_markers)
            if marker is not None:
                violations.append(
                    f"{relative}: transient document heading contains '{marker}'"
                )
                continue

            matched = cls.classify(relative, categories)
            if not matched:
                violations.append(
                    f"{relative}: unclassified document; no policy category admits this path"
                )
                continue
            if len(matched) > 1:
                violations.append(
                    f"{relative}: ambiguous document classification: {', '.join(matched)}"
                )
                continue
            lines.append(f"ok: {relative} [{matched[0]}]")

        output = "\n".join(lines + violations)
        if violations:
            return CheckOutcome(
                cls.name,
                "failed",
                reason=f"{len(violations)} document-layout violation(s)",
                output=output,
            )
        return CheckOutcome(cls.name, "passed", output=output)
