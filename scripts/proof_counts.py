"""Deterministic consistency check for derived proof-package documentation.

The ``proof-docs`` check recomputes the derived facts in ``proofs/README.md``
from the current Lean sources and TeX writeups:

* theorem declaration counts (total, main statements, ``_rat`` bridge
  corollaries, auxiliary lemmas) and the per-module table;
* the machine-readable auxiliary-lemma classification in
  ``proofs/theorem-classification.json``;
* the TeX label <-> Lean theorem name correspondence, label uniqueness,
  reference resolution, and the TeX entry counts quoted in the README;
* the leaf-module count and umbrella import coverage;
* the absence of a hand-maintained Lake build-job total.

Classification rules (single source of truth:
``proofs/theorem-classification.json``):

* a theorem whose name ends with ``_rat`` is a ``_rat`` bridge corollary;
* a theorem listed in the auxiliary-lemma classification is an auxiliary
  lemma;
* every other theorem is a main statement.

The check is pure filesystem work: no Lean build, no network, no generated
cache.  It is registered in ``scripts/validate.py`` in the ``full`` scope.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

CHECK_NAME = "proof-docs"
CLASSIFICATION_PATH = "proofs/theorem-classification.json"
README_PATH = "proofs/README.md"
FRONTIER_DIR = "proofs/Frontier"
FRONTIER_ROOT = "proofs/Frontier.lean"
TEX_DIR = "proofs/tex"

THEOREM_PATTERN = re.compile(
    r"^(@\[[^\]]*\]\s*)?theorem\s+([A-Za-z0-9_]+)", re.MULTILINE
)
IMPORT_PATTERN = re.compile(r"^import\s+Frontier\.([A-Za-z0-9_.]+)\s*$", re.MULTILINE)
LABEL_PATTERN = re.compile(r"\\label\{thm:([^}]+)\}")
REF_PATTERN = re.compile(r"\\ref\{thm:([^}]+)\}")
ENV_PATTERN = re.compile(
    r"\\begin\{(theorem|lemma|proposition)\}(.*?)\\end\{\1\}", re.DOTALL
)
LEAN_NAME_PATTERN = re.compile(r"\\lean\{([^}]+)\}")

CATEGORY_LABELS = {
    "主陈述": "main",
    "`_rat` 桥接推论": "rat",
    "辅助引理": "auxiliary",
}
TEX_KINDS = ("theorem", "lemma", "proposition")
JOB_TOTAL_PATTERN = re.compile(r"(?i)\b\d[\d,]*\s*jobs?\b")
JOB_HISTORY_PATTERN = re.compile(r"job\s*总数[^。\n]*\d")


@dataclass
class ProofDocsResult:
    name: str
    status: str
    reason: str = ""
    command: list[str] = field(default_factory=list)
    returncode: int | None = None
    output: str = ""


@dataclass(frozen=True)
class TheoremDeclaration:
    module: str
    name: str


@dataclass
class ProofCounts:
    per_module: dict[str, int]
    names: list[str]
    main: list[str]
    rat: list[str]
    auxiliary: list[str]
    leaf_modules: list[str]

    @property
    def total(self) -> int:
        return len(self.names)

    @property
    def rat_names(self) -> set[str]:
        return set(self.rat)

    @property
    def auxiliary_names(self) -> set[str]:
        return set(self.auxiliary)


class ProofDocsCheck:
    """Recompute derived proof-documentation facts and compare them to the README."""

    def run(self, ctx: Any) -> ProofDocsResult:
        root = Path(ctx.root)
        if not (root / "proofs").is_dir():
            return ProofDocsResult(
                name=CHECK_NAME,
                status="skipped",
                reason="no proofs package found",
            )
        errors: list[str] = []
        declarations, modules = self._scan_declarations(root, errors)
        classification = self._load_classification(root, errors)
        counts = self._classify(declarations, modules, classification, errors)
        readme_path = root / README_PATH
        if readme_path.is_file():
            readme = readme_path.read_text(encoding="utf-8")
        else:
            readme = ""
            errors.append(f"missing {README_PATH}")
        if readme:
            self._check_module_table(readme, counts, errors)
            self._check_axiom_table(readme, counts, errors)
            self._check_category_counts(readme, counts, errors)
            self._check_auxiliary_list(readme, classification, counts, errors)
            self._check_module_structure(root, readme, counts, errors)
            self._check_tex(root, readme, counts, errors)
            self._check_build_job_total(readme, errors)
        if errors:
            output = "\n".join(f"- {error}" for error in errors)
            return ProofDocsResult(
                name=CHECK_NAME,
                status="failed",
                reason=f"{len(errors)} inconsistency(ies)",
                returncode=1,
                output=output,
            )
        tex_total = self._tex_label_count(root)
        summary = (
            f"{counts.total} theorems ({len(counts.main)} main, "
            f"{len(counts.rat)} _rat, {len(counts.auxiliary)} auxiliary); "
            f"{len(counts.leaf_modules)} leaf modules; "
            f"{tex_total} TeX labels"
        )
        return ProofDocsResult(
            name=CHECK_NAME,
            status="passed",
            returncode=0,
            output=summary,
        )

    def _scan_declarations(
        self, root: Path, errors: list[str]
    ) -> tuple[list[TheoremDeclaration], list[str]]:
        frontier_dir = root / FRONTIER_DIR
        if not frontier_dir.is_dir():
            errors.append(f"missing {FRONTIER_DIR} directory")
            return [], []
        declarations: list[TheoremDeclaration] = []
        modules: list[str] = []
        for path in sorted(frontier_dir.rglob("*.lean")):
            module = path.relative_to(frontier_dir).with_suffix("").as_posix()
            modules.append(module)
            text = path.read_text(encoding="utf-8")
            for match in THEOREM_PATTERN.finditer(text):
                declarations.append(TheoremDeclaration(module, match.group(2)))
        root_file = root / FRONTIER_ROOT
        if root_file.is_file():
            modules.append("Frontier")
            text = root_file.read_text(encoding="utf-8")
            for match in THEOREM_PATTERN.finditer(text):
                declarations.append(TheoremDeclaration("Frontier", match.group(2)))
        else:
            errors.append(f"missing {FRONTIER_ROOT}")
        duplicates = Counter(declaration.name for declaration in declarations)
        for name, count in sorted(duplicates.items()):
            if count > 1:
                errors.append(f"duplicate Lean theorem name {name} ({count} declarations)")
        return declarations, modules

    def _load_classification(self, root: Path, errors: list[str]) -> dict[str, list[str]]:
        path = root / CLASSIFICATION_PATH
        if not path.is_file():
            errors.append(f"missing {CLASSIFICATION_PATH}")
            return {}
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            errors.append(f"cannot read {CLASSIFICATION_PATH}: {error}")
            return {}
        if not isinstance(payload, dict):
            errors.append(f"{CLASSIFICATION_PATH} must be a JSON object")
            return {}
        if payload.get("version") != 1:
            errors.append(f"{CLASSIFICATION_PATH} must declare version 1")
        auxiliary = payload.get("auxiliary_lemmas")
        if not isinstance(auxiliary, dict):
            errors.append(f"{CLASSIFICATION_PATH} must contain an auxiliary_lemmas object")
            return {}
        classification: dict[str, list[str]] = {}
        seen: set[str] = set()
        for module, names in auxiliary.items():
            if not isinstance(module, str) or not isinstance(names, list):
                errors.append(
                    f"{CLASSIFICATION_PATH} auxiliary_lemmas entries must map module to a list"
                )
                continue
            clean: list[str] = []
            for name in names:
                if not isinstance(name, str):
                    errors.append(
                        f"{CLASSIFICATION_PATH} lists a non-string lemma in {module}"
                    )
                    continue
                if name in seen:
                    errors.append(f"auxiliary lemma {name} is listed more than once")
                seen.add(name)
                clean.append(name)
            classification[module] = clean
        return classification

    def _classify(
        self,
        declarations: list[TheoremDeclaration],
        modules: list[str],
        classification: dict[str, list[str]],
        errors: list[str],
    ) -> ProofCounts:
        by_module: dict[str, list[str]] = {module: [] for module in modules}
        for declaration in declarations:
            by_module.setdefault(declaration.module, []).append(declaration.name)
        names = [declaration.name for declaration in declarations]
        auxiliary_names: set[str] = set()
        for module, listed in classification.items():
            if module not in by_module:
                errors.append(f"classification lists unknown module {module}")
            for name in listed:
                auxiliary_names.add(name)
                if name.endswith("_rat"):
                    errors.append(f"auxiliary lemma {name} also ends with _rat")
                if module in by_module and name not in by_module[module]:
                    errors.append(f"auxiliary lemma {name} is not a theorem in {module}")
        rat_names = {name for name in names if name.endswith("_rat")}
        auxiliary = [name for name in names if name in auxiliary_names]
        main = [
            name
            for name in names
            if name not in rat_names and name not in auxiliary_names
        ]
        per_module = {module: len(module_names) for module, module_names in by_module.items()}
        leaf_modules = sorted(module for module in by_module if module != "Frontier")
        return ProofCounts(
            per_module=per_module,
            names=names,
            main=main,
            rat=[name for name in names if name in rat_names],
            auxiliary=auxiliary,
            leaf_modules=leaf_modules,
        )

    def _section(self, text: str, start: str, end: str | None) -> str | None:
        start_index = text.find(start)
        if start_index == -1:
            return None
        if end is None:
            return text[start_index:]
        end_index = text.find(end, start_index + len(start))
        if end_index == -1:
            return None
        return text[start_index:end_index]

    def _cells(self, line: str) -> list[str]:
        return [cell.strip() for cell in line.strip().strip("|").split("|")]

    def _check_module_table(
        self, readme: str, counts: ProofCounts, errors: list[str]
    ) -> None:
        section = self._section(readme, "## 模块表", "## 定理计数")
        if section is None:
            errors.append("README missing the module table section")
            return
        seen: set[str] = set()
        total_row: int | None = None
        for line in section.splitlines():
            stripped = line.strip()
            if not stripped.startswith("|"):
                continue
            cells = self._cells(stripped)
            if len(cells) < 2:
                continue
            first = cells[0]
            if first == "**合计**":
                match = re.fullmatch(r"\*\*(\d+)\*\*", cells[-1])
                if match is None:
                    errors.append(f"README module table total row is malformed: {stripped}")
                else:
                    total_row = int(match.group(1))
                continue
            if not (first.startswith("`") and first.endswith("`")):
                continue
            path = first.strip("`")
            if not path.endswith(".lean"):
                continue
            if path == "Frontier.lean":
                module = "Frontier"
            elif path.startswith("Frontier/"):
                module = path[len("Frontier/") : -len(".lean")]
            else:
                errors.append(f"README module table has unknown path {path}")
                continue
            if not re.fullmatch(r"\d+", cells[-1]):
                errors.append(f"README module table row for {path} has no count")
                continue
            seen.add(module)
            documented = int(cells[-1])
            actual = counts.per_module.get(module)
            if actual is None:
                errors.append(f"README module table lists unknown module {module}")
            elif documented != actual:
                errors.append(
                    f"README module table count for {module} is {documented}, "
                    f"Lean sources declare {actual}"
                )
        for module in sorted(set(counts.per_module) - seen):
            errors.append(f"README module table is missing module {module}")
        if total_row is None:
            errors.append("README module table is missing the total row")
        elif total_row != counts.total:
            errors.append(
                f"README module table total is {total_row}, Lean sources declare {counts.total}"
            )

    def _check_axiom_table(
        self, readme: str, counts: ProofCounts, errors: list[str]
    ) -> None:
        section = self._section(
            readme, "### `#print axioms` 汇总（按模块）", "### `lean4checker`"
        )
        if section is None:
            section = self._section(
                readme, "### `#print axioms` 汇总（按模块）", None
            )
        if section is None:
            errors.append("README missing the #print axioms module table")
            return
        seen: set[str] = set()
        for line in section.splitlines():
            stripped = line.strip()
            if not stripped.startswith("|"):
                continue
            cells = self._cells(stripped)
            if len(cells) < 2:
                continue
            first = cells[0]
            if not (first.startswith("`") and first.endswith("`")):
                continue
            module = first.strip("`")
            if module == "模块":
                continue
            if not re.fullmatch(r"\d+", cells[1]):
                errors.append(
                    f"README #print axioms row for {module} has no theorem count"
                )
                continue
            seen.add(module)
            documented = int(cells[1])
            actual = counts.per_module.get(module)
            if actual is None:
                errors.append(f"README #print axioms table lists unknown module {module}")
            elif documented != actual:
                errors.append(
                    f"README #print axioms count for {module} is {documented}, "
                    f"Lean sources declare {actual}"
                )
        expected = {
            module for module, count in counts.per_module.items() if count > 0
        }
        for module in sorted(expected - seen):
            errors.append(f"README #print axioms table is missing module {module}")

    def _check_category_counts(
        self, readme: str, counts: ProofCounts, errors: list[str]
    ) -> None:
        section = self._section(readme, "## 定理计数", "## 构建")
        if section is None:
            errors.append("README missing the theorem-count section")
            return
        expected = {
            "main": len(counts.main),
            "rat": len(counts.rat),
            "auxiliary": len(counts.auxiliary),
        }
        found: dict[str, int] = {}
        for line in section.splitlines():
            stripped = line.strip()
            if not stripped.startswith("|"):
                continue
            cells = self._cells(stripped)
            if len(cells) < 2:
                continue
            key = CATEGORY_LABELS.get(cells[0])
            if key is None:
                continue
            match = re.fullmatch(r"\*\*(\d+)\*\*", cells[1])
            if match is None:
                errors.append(f"README category row for {cells[0]} has no count")
                continue
            found[key] = int(match.group(1))
        for key, label in (
            ("main", "主陈述"),
            ("rat", "`_rat` 桥接推论"),
            ("auxiliary", "辅助引理"),
        ):
            if key not in found:
                errors.append(f"README category table is missing {label}")
            elif found[key] != expected[key]:
                errors.append(
                    f"README category count for {label} is {found[key]}, "
                    f"Lean sources yield {expected[key]}"
                )
        sentence = re.search(r"定理声明共\s*\*\*(\d+)\*\*\s*条", section)
        if sentence is None:
            errors.append("README missing the total theorem-count sentence")
        elif int(sentence.group(1)) != counts.total:
            errors.append(
                f"README total theorem count is {sentence.group(1)}, "
                f"Lean sources declare {counts.total}"
            )
        equation = re.search(
            r"合计\s*(\d+)\s*\+\s*(\d+)\s*\+\s*(\d+)\s*=\s*(\d+)", section
        )
        if equation is None:
            errors.append("README missing the category sum equation")
        else:
            values = tuple(int(group) for group in equation.groups())
            wanted = (
                expected["main"],
                expected["rat"],
                expected["auxiliary"],
                counts.total,
            )
            if values != wanted:
                errors.append(
                    f"README category sum equation is {values}, expected {wanted}"
                )

    def _check_auxiliary_list(
        self,
        readme: str,
        classification: dict[str, list[str]],
        counts: ProofCounts,
        errors: list[str],
    ) -> None:
        section = self._section(readme, "## 定理计数", "## 构建")
        if section is None:
            return
        marker = re.search(r"辅助引理\s*\*\*(\d+)\*\*\s*条的精确名单", section)
        if marker is None:
            errors.append("README missing the auxiliary-lemma list heading")
            return
        if int(marker.group(1)) != len(counts.auxiliary):
            errors.append(
                f"README auxiliary-lemma heading says {marker.group(1)}, "
                f"Lean sources yield {len(counts.auxiliary)}"
            )
        index = section.find("条的精确名单")
        tail = section[index:]
        parts = tail.split("\n\n")
        if len(parts) < 2 or not parts[1].strip().startswith("- "):
            errors.append("README auxiliary-lemma list is missing its bullet block")
            return
        bullets: list[str] = []
        current: list[str] = []
        for line in parts[1].strip().splitlines():
            if line.startswith("- "):
                if current:
                    bullets.append("\n".join(current))
                current = [line]
            elif current:
                current.append(line)
        if current:
            bullets.append("\n".join(current))
        documented: dict[str, list[str]] = {}
        for bullet in bullets:
            match = re.match(r"- `([^`]+)`（(\d+)）：(.*)", bullet, re.DOTALL)
            if match is None:
                errors.append(f"README auxiliary-lemma bullet is malformed: {bullet[:60]}")
                continue
            module, stated_text, rest = match.groups()
            names = re.findall(r"`([^`]+)`", rest)
            if int(stated_text) != len(names):
                errors.append(
                    f"README auxiliary-lemma bullet for {module} says {stated_text} "
                    f"but lists {len(names)}"
                )
            documented[module] = names
        for module in sorted(set(documented) - set(classification)):
            errors.append(f"README auxiliary-lemma list has unclassified module {module}")
        for module in sorted(set(classification) - set(documented)):
            errors.append(f"README auxiliary-lemma list is missing module {module}")
        for module in sorted(set(documented) & set(classification)):
            documented_names = set(documented[module])
            classified_names = set(classification[module])
            for name in sorted(documented_names - classified_names):
                errors.append(
                    f"README auxiliary-lemma list includes {name} in {module}, "
                    "but the classification does not"
                )
            for name in sorted(classified_names - documented_names):
                errors.append(
                    f"README auxiliary-lemma list omits {name} in {module}, "
                    "but the classification includes it"
                )
        listed_total = sum(len(names) for names in documented.values())
        if listed_total != len(counts.auxiliary):
            errors.append(
                f"README auxiliary-lemma list contains {listed_total} names, "
                f"Lean sources yield {len(counts.auxiliary)}"
            )

    def _check_module_structure(
        self, root: Path, readme: str, counts: ProofCounts, errors: list[str]
    ) -> None:
        leaf = len(counts.leaf_modules)
        module_section = self._section(readme, "## 模块表", "## 定理计数") or ""
        build_section = (
            self._section(readme, "## 构建", "## TeX 编译")
            or self._section(readme, "## 构建", None)
            or ""
        )
        patterns = (
            (
                module_section,
                r"import\s*全部\s*(\d+)\s*个叶子模块",
                leaf,
                "README leaf-module import count",
            ),
            (
                module_section,
                r"汇总导入（(\d+)\s*个叶子模块",
                leaf,
                "README umbrella row leaf-module count",
            ),
        )
        for text, pattern, expected, label in patterns:
            match = re.search(pattern, text)
            if match is None:
                errors.append(f"missing {label}")
            elif int(match.group(1)) != expected:
                errors.append(
                    f"{label} is {match.group(1)}, Lean sources have {expected}"
                )
        olean = re.search(
            r"(\d+)\s*个\s*`\.olean`（(\d+)\s*个叶子模块\s*\+\s*汇总模块）",
            build_section,
        )
        if olean is None:
            errors.append("README missing the olean artifact count")
        else:
            if int(olean.group(1)) != leaf + 1:
                errors.append(
                    f"README olean count is {olean.group(1)}, expected {leaf + 1}"
                )
            if int(olean.group(2)) != leaf:
                errors.append(
                    f"README olean leaf-module count is {olean.group(2)}, expected {leaf}"
                )
        root_file = root / FRONTIER_ROOT
        if not root_file.is_file():
            return
        imported = {
            match.replace(".", "/")
            for match in IMPORT_PATTERN.findall(root_file.read_text(encoding="utf-8"))
        }
        expected_imports = set(counts.leaf_modules)
        for module in sorted(expected_imports - imported):
            errors.append(f"Frontier.lean does not import leaf module {module}")
        for module in sorted(imported - expected_imports):
            errors.append(f"Frontier.lean imports unknown module {module}")

    def _tex_text(self, root: Path, errors: list[str]) -> str:
        tex_dir = root / TEX_DIR
        if not tex_dir.is_dir():
            errors.append(f"missing {TEX_DIR} directory")
            return ""
        files = sorted(tex_dir.glob("*.tex"))
        if not files:
            errors.append(f"no TeX sources under {TEX_DIR}")
            return ""
        return "\n".join(path.read_text(encoding="utf-8") for path in files)

    def _tex_label_count(self, root: Path) -> int:
        tex_dir = root / TEX_DIR
        if not tex_dir.is_dir():
            return 0
        text = "\n".join(
            path.read_text(encoding="utf-8") for path in sorted(tex_dir.glob("*.tex"))
        )
        return len(LABEL_PATTERN.findall(text))

    def _check_tex(
        self, root: Path, readme: str, counts: ProofCounts, errors: list[str]
    ) -> None:
        text = self._tex_text(root, errors)
        if not text:
            return
        labels = LABEL_PATTERN.findall(text)
        refs = REF_PATTERN.findall(text)
        label_counts = Counter(labels)
        for label, count in sorted(label_counts.items()):
            if count > 1:
                errors.append(f"duplicate TeX label thm:{label} ({count} occurrences)")
        theorem_names = set(counts.names)
        for label in sorted(set(labels) - theorem_names):
            errors.append(f"TeX label thm:{label} does not match any Lean theorem")
        for ref in sorted(set(refs) - set(labels)):
            errors.append(f"TeX reference thm:{ref} has no matching label")
        environments = ENV_PATTERN.findall(text)
        kind_counts = Counter(kind for kind, _ in environments)
        environment_labels: list[str] = []
        for kind, body in environments:
            label_match = LABEL_PATTERN.search(body)
            lean_match = LEAN_NAME_PATTERN.search(body)
            label = label_match.group(1) if label_match else None
            lean_name = lean_match.group(1) if lean_match else None
            if label is None:
                errors.append(f"TeX {kind} environment is missing a thm: label")
            else:
                environment_labels.append(label)
            if lean_name is None:
                errors.append(
                    f"TeX {kind} environment for thm:{label} is missing a \\lean name"
                )
            if label is not None and lean_name is not None and label != lean_name:
                errors.append(
                    f"TeX {kind} label thm:{label} does not match \\lean{{{lean_name}}}"
                )
        for label in sorted(set(labels) - set(environment_labels)):
            errors.append(
                f"TeX label thm:{label} is outside a theorem/lemma/proposition environment"
            )
        if len(environments) != len(labels):
            errors.append(
                f"TeX has {len(environments)} theorem-like environments "
                f"but {len(labels)} thm: labels"
            )
        section = self._section(readme, "## 定理计数", "## 构建")
        if section is None:
            return
        entries = re.search(
            r"TeX 文稿有\s*\*\*(\d+)\*\*\s*个编号条目（(\d+)\s*个\s*`theorem`\s*\+\s*"
            r"(\d+)\s*个\s*`lemma`\s*\+\s*(\d+)\s*个\s*`proposition`）",
            section,
        )
        if entries is None:
            errors.append("README missing the TeX entry-count sentence")
        else:
            total, theorems, lemmas, propositions = (
                int(group) for group in entries.groups()
            )
            if total != len(labels):
                errors.append(
                    f"README TeX entry total is {total}, TeX sources have {len(labels)} labels"
                )
            for kind, documented in (
                ("theorem", theorems),
                ("lemma", lemmas),
                ("proposition", propositions),
            ):
                actual = kind_counts.get(kind, 0)
                if documented != actual:
                    errors.append(
                        f"README TeX {kind} count is {documented}, TeX sources have {actual}"
                    )
        auxiliary_names = counts.auxiliary_names
        expected_aux = sum(1 for label in labels if label in auxiliary_names)
        expected_rat = sum(1 for label in labels if label.endswith("_rat"))
        checks = (
            (
                r"下面\s*(\d+)\s*条标签",
                len(labels),
                "README TeX label count",
            ),
            (
                r"另有\s*(\d+)\s*条辅助引理",
                expected_aux,
                "README TeX auxiliary-lemma count",
            ),
            (
                r"与\s*(\d+)\s*条\s*`_rat`\s*推论",
                expected_rat,
                "README TeX _rat corollary count",
            ),
            (
                r"实际结果：\s*(\d+)\s*个标签",
                len(labels),
                "README TeX label verification result",
            ),
        )
        for pattern, expected, label in checks:
            match = re.search(pattern, section)
            if match is None:
                errors.append(f"missing {label}")
            elif int(match.group(1)) != expected:
                errors.append(
                    f"{label} is {match.group(1)}, TeX sources yield {expected}"
                )

    def _check_build_job_total(self, readme: str, errors: list[str]) -> None:
        for match in JOB_TOTAL_PATTERN.finditer(readme):
            errors.append(
                "README hand-maintains a Lake build-job total: "
                f"{match.group(0)!r}"
            )
        for match in JOB_HISTORY_PATTERN.finditer(readme):
            errors.append(
                "README hand-maintains a Lake build-job history: "
                f"{match.group(0)!r}"
            )
