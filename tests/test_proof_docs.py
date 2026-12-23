"""Derived proof-documentation facts checked against Lean and TeX sources.

These tests drive the ``proof-docs`` check through the shared validation
facade (``scripts/validate.py --scope full --check proof-docs``) in temporary
repository roots, exactly as a maintainer and CI do.  They cover stale counts,
added or removed theorems, auxiliary-lemma classification, TeX label
consistency, and the removal of hand-maintained Lake build-job totals.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VALIDATE = ROOT / "scripts" / "validate.py"
SCRIPTS = (
    "validate.py",
    "check_support.py",
    "contribution_policy.py",
    "doc_layout.py",
    "python_standards.py",
    "proof_counts.py",
    "requirement_trace.py",
)
CLASSIFICATION = "proofs/theorem-classification.json"
README = "proofs/README.md"


class ProofDocsRepo:
    """A temporary repository carrying the real facade and a small proof package."""

    def __init__(self, root: Path) -> None:
        self.root = root
        (root / "scripts").mkdir(parents=True, exist_ok=True)
        (root / "tests").mkdir(parents=True, exist_ok=True)
        for name in SCRIPTS:
            shutil.copy(ROOT / "scripts" / name, root / "scripts" / name)
        self.modules = {
            "Layers/Prob": ["main_one", "E_add", "grid_rat_rat"],
            "Estimator/Variance": ["main_two"],
        }
        self.auxiliary = {"Layers/Prob": ["E_add"]}
        self.tex_entries = [("theorem", "main_one"), ("lemma", "E_add")]
        self.write_sources()
        self.write_tex()
        self.write_classification()
        self.write_readme()

    def write(self, relative: str, content: str) -> Path:
        target = self.root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return target

    def read(self, relative: str) -> str:
        return (self.root / relative).read_text(encoding="utf-8")

    def write_sources(self) -> None:
        for module, names in self.modules.items():
            body = "import Mathlib\n\n" + "".join(
                f"theorem {name} : True := trivial\n" for name in names
            )
            self.write(f"proofs/Frontier/{module}.lean", body)
        imports = "".join(
            f"import Frontier.{module.replace('/', '.')}\n" for module in self.modules
        )
        self.write("proofs/Frontier.lean", imports)

    def write_tex(self) -> None:
        blocks = []
        for kind, name in self.tex_entries:
            blocks.append(
                f"\\begin{{{kind}}}[Lean: \\lean{{{name}}}]\\label{{thm:{name}}}\n"
                "Statement.\n"
                f"\\end{{{kind}}}\n"
            )
        self.write("proofs/tex/main.tex", "\n".join(blocks))

    def write_classification(self) -> None:
        payload = {"version": 1, "auxiliary_lemmas": self.auxiliary}
        self.write(CLASSIFICATION, json.dumps(payload, indent=2) + "\n")

    def counts(self) -> dict[str, int]:
        names = [name for module in self.modules.values() for name in module]
        auxiliary = {name for names in self.auxiliary.values() for name in names}
        rat = [name for name in names if name.endswith("_rat")]
        main = [
            name for name in names if not name.endswith("_rat") and name not in auxiliary
        ]
        return {
            "total": len(names),
            "main": len(main),
            "rat": len(rat),
            "aux": len(auxiliary),
        }

    def write_readme(self) -> None:
        counts = self.counts()
        leaf = len(self.modules)
        module_rows = "\n".join(
            f"| `Frontier/{module}.lean` | 内容 | 层标注 | {len(names)} |"
            for module, names in self.modules.items()
        )
        module_rows += (
            f"\n| `Frontier.lean` | 汇总导入（{leaf} 个叶子模块，无新增断言） | — | 0 |"
        )
        aux_rows = "\n".join(
            f"- `{module}`（{len(names)}）："
            + "、".join(f"`{name}`" for name in names)
            + "；"
            for module, names in self.auxiliary.items()
        )
        axiom_rows = "\n".join(
            f"| `{module}` | {len(names)} | 全部 `[propext]` |"
            for module, names in self.modules.items()
        )
        kinds = {kind: 0 for kind in ("theorem", "lemma", "proposition")}
        for kind, _ in self.tex_entries:
            kinds[kind] += 1
        tex_total = len(self.tex_entries)
        auxiliary_names = {
            name for names in self.auxiliary.values() for name in names
        }
        aux_tex = sum(1 for _, name in self.tex_entries if name in auxiliary_names)
        rat_tex = sum(1 for _, name in self.tex_entries if name.endswith("_rat"))
        text = f"""# Frontier

## 模块表

`Frontier.lean` 是汇总导入，import 全部 {leaf} 个叶子模块。

| 模块 | 内容 | 层标注 | 定理声明数 |
| --- | --- | --- | ---: |
{module_rows}
| **合计** | | | **{counts['total']}** |

## 定理计数

定理声明共 **{counts['total']}** 条，分三类，**互不重叠**（合计 {counts['main']} + {counts['rat']} + {counts['aux']} = {counts['total']}）：

| 类别 | 计数 | 判定方式 |
| --- | ---: | --- |
| 主陈述 | **{counts['main']}** | 下面显式名单之外、且不以 `_rat` 结尾的定理 |
| `_rat` 桥接推论 | **{counts['rat']}** | 名字以 `_rat` 结尾 |
| 辅助引理 | **{counts['aux']}** | 下面显式名单 |

辅助引理 **{counts['aux']}** 条的精确名单（按模块）：

{aux_rows}

TeX 文稿有 **{tex_total}** 个编号条目（{kinds['theorem']} 个 `theorem` + {kinds['lemma']} 个 `lemma` + {kinds['proposition']} 个 `proposition`），
下面 {tex_total} 条标签仅对应 #126 之前的文稿。另有 {aux_tex} 条辅助引理
与 {rat_tex} 条 `_rat` 推论在文稿中展开陈述。
实际结果：{tex_total} 个标签全部命中、无重复、无孤立标签。

## 构建

`lake build` 退出码 0；{leaf + 1} 个 `.olean`（{leaf} 个叶子模块 + 汇总模块）均生成于 `.lake/build/lib/lean/` 下。

### `#print axioms` 汇总（按模块）

| 模块 | 定理数 | 公理集合 |
| --- | ---: | --- |
{axiom_rows}
"""
        self.write(README, text)

    def run_check(self) -> tuple[subprocess.CompletedProcess[str], dict]:
        result = subprocess.run(
            [
                sys.executable,
                str(self.root / "scripts" / "validate.py"),
                "--scope",
                "full",
                "--check",
                "proof-docs",
                "--json",
            ],
            cwd=self.root,
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.stdout.strip(), result.stderr
        payload = json.loads(result.stdout)
        assert [check["name"] for check in payload["checks"]] == ["proof-docs"]
        return result, payload["checks"][0]


def test_repository_proof_docs_check_passes() -> None:
    result = subprocess.run(
        [
            sys.executable,
            str(VALIDATE),
            "--scope",
            "full",
            "--check",
            "proof-docs",
            "--json",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    payload = json.loads(result.stdout)
    check = payload["checks"][0]
    assert check["name"] == "proof-docs"
    assert check["status"] == "passed", check["output"]
    assert "256" in check["output"]
    assert "168" in check["output"]
    assert "30" in check["output"]
    assert "58" in check["output"]


def test_matching_fixture_passes(tmp_path: Path) -> None:
    repo = ProofDocsRepo(tmp_path / "repo")

    result, check = repo.run_check()

    assert result.returncode == 0, check["output"]
    assert check["status"] == "passed"


def test_check_is_skipped_without_a_proofs_package(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    (root / "scripts").mkdir(parents=True)
    for name in SCRIPTS:
        shutil.copy(ROOT / "scripts" / name, root / "scripts" / name)

    completed = subprocess.run(
        [
            sys.executable,
            str(root / "scripts" / "validate.py"),
            "--scope",
            "full",
            "--check",
            "proof-docs",
            "--json",
        ],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    payload = json.loads(completed.stdout)
    check = payload["checks"][0]

    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert check["status"] == "skipped"
    assert check["reason"]


def test_stale_total_in_readme_fails(tmp_path: Path) -> None:
    repo = ProofDocsRepo(tmp_path / "repo")
    readme = repo.read(README)
    repo.write(README, readme.replace("定理声明共 **4** 条", "定理声明共 **5** 条"))

    result, check = repo.run_check()

    assert result.returncode != 0
    assert check["status"] == "failed"
    assert "total" in check["output"].lower() or "238" in check["output"] or "4" in check["output"]


def test_adding_a_theorem_without_updating_readme_fails(tmp_path: Path) -> None:
    repo = ProofDocsRepo(tmp_path / "repo")
    source = repo.read("proofs/Frontier/Layers/Prob.lean")
    repo.write(
        "proofs/Frontier/Layers/Prob.lean",
        source + "theorem brand_new : True := trivial\n",
    )

    result, check = repo.run_check()

    assert result.returncode != 0
    assert check["status"] == "failed"
    assert "Layers/Prob" in check["output"]


def test_removing_a_theorem_without_updating_readme_fails(tmp_path: Path) -> None:
    repo = ProofDocsRepo(tmp_path / "repo")
    source = repo.read("proofs/Frontier/Layers/Prob.lean")
    repo.write(
        "proofs/Frontier/Layers/Prob.lean",
        source.replace("theorem main_one : True := trivial\n", ""),
    )

    result, check = repo.run_check()

    assert result.returncode != 0
    assert check["status"] == "failed"
    assert "Layers/Prob" in check["output"]


def test_category_count_mismatch_fails(tmp_path: Path) -> None:
    repo = ProofDocsRepo(tmp_path / "repo")
    readme = repo.read(README)
    repo.write(README, readme.replace("| 主陈述 | **2** |", "| 主陈述 | **3** |"))

    result, check = repo.run_check()

    assert result.returncode != 0
    assert check["status"] == "failed"
    assert "主陈述" in check["output"]


def test_module_table_count_mismatch_fails(tmp_path: Path) -> None:
    repo = ProofDocsRepo(tmp_path / "repo")
    readme = repo.read(README)
    repo.write(
        README,
        readme.replace(
            "| `Frontier/Estimator/Variance.lean` | 内容 | 层标注 | 1 |",
            "| `Frontier/Estimator/Variance.lean` | 内容 | 层标注 | 2 |",
        ),
    )

    result, check = repo.run_check()

    assert result.returncode != 0
    assert check["status"] == "failed"
    assert "Estimator/Variance" in check["output"]


def test_axiom_table_count_mismatch_fails(tmp_path: Path) -> None:
    repo = ProofDocsRepo(tmp_path / "repo")
    readme = repo.read(README)
    repo.write(
        README,
        readme.replace(
            "| `Estimator/Variance` | 1 | 全部 `[propext]` |",
            "| `Estimator/Variance` | 2 | 全部 `[propext]` |",
        ),
    )

    result, check = repo.run_check()

    assert result.returncode != 0
    assert check["status"] == "failed"
    assert "axiom" in check["output"].lower() or "Estimator/Variance" in check["output"]


def test_auxiliary_list_mismatch_fails(tmp_path: Path) -> None:
    repo = ProofDocsRepo(tmp_path / "repo")
    readme = repo.read(README)
    repo.write(README, readme.replace("`E_add`；", "`E_sub`；"))

    result, check = repo.run_check()

    assert result.returncode != 0
    assert check["status"] == "failed"
    assert "E_add" in check["output"] or "E_sub" in check["output"]


def test_auxiliary_lemma_missing_from_source_fails(tmp_path: Path) -> None:
    repo = ProofDocsRepo(tmp_path / "repo")
    repo.auxiliary = {"Layers/Prob": ["E_add", "missing_lemma"]}
    repo.write_classification()

    result, check = repo.run_check()

    assert result.returncode != 0
    assert check["status"] == "failed"
    assert "missing_lemma" in check["output"]


def test_unknown_tex_label_fails(tmp_path: Path) -> None:
    repo = ProofDocsRepo(tmp_path / "repo")
    tex = repo.read("proofs/tex/main.tex")
    repo.write(
        "proofs/tex/main.tex",
        tex
        + "\\begin{theorem}[Lean: \\lean{no_such_theorem}]\\label{thm:no_such_theorem}\n"
        "Statement.\n\\end{theorem}\n",
    )

    result, check = repo.run_check()

    assert result.returncode != 0
    assert check["status"] == "failed"
    assert "no_such_theorem" in check["output"]


def test_duplicate_tex_label_fails(tmp_path: Path) -> None:
    repo = ProofDocsRepo(tmp_path / "repo")
    tex = repo.read("proofs/tex/main.tex")
    repo.write(
        "proofs/tex/main.tex",
        tex
        + "\\begin{theorem}[Lean: \\lean{main_one}]\\label{thm:main_one}\n"
        "Statement.\n\\end{theorem}\n",
    )

    result, check = repo.run_check()

    assert result.returncode != 0
    assert check["status"] == "failed"
    assert "duplicate" in check["output"].lower()


def test_dangling_tex_reference_fails(tmp_path: Path) -> None:
    repo = ProofDocsRepo(tmp_path / "repo")
    tex = repo.read("proofs/tex/main.tex")
    repo.write("proofs/tex/main.tex", tex + "See \\ref{thm:missing_target}.\n")

    result, check = repo.run_check()

    assert result.returncode != 0
    assert check["status"] == "failed"
    assert "missing_target" in check["output"]


def test_tex_environment_label_and_lean_name_mismatch_fails(tmp_path: Path) -> None:
    repo = ProofDocsRepo(tmp_path / "repo")
    tex = repo.read("proofs/tex/main.tex")
    repo.write(
        "proofs/tex/main.tex",
        tex.replace(
            "\\begin{theorem}[Lean: \\lean{main_one}]\\label{thm:main_one}",
            "\\begin{theorem}[Lean: \\lean{main_two}]\\label{thm:main_one}",
        ),
    )

    result, check = repo.run_check()

    assert result.returncode != 0
    assert check["status"] == "failed"
    assert "main_one" in check["output"] and "main_two" in check["output"]


def test_tex_count_mismatch_in_readme_fails(tmp_path: Path) -> None:
    repo = ProofDocsRepo(tmp_path / "repo")
    readme = repo.read(README)
    repo.write(README, readme.replace("TeX 文稿有 **2** 个编号条目", "TeX 文稿有 **3** 个编号条目"))

    result, check = repo.run_check()

    assert result.returncode != 0
    assert check["status"] == "failed"
    assert "TeX" in check["output"]


def test_hand_maintained_build_job_total_fails(tmp_path: Path) -> None:
    repo = ProofDocsRepo(tmp_path / "repo")
    readme = repo.read(README)
    repo.write(README, readme + "\n实际构建：**18308 jobs**。\n")

    result, check = repo.run_check()

    assert result.returncode != 0
    assert check["status"] == "failed"
    assert "job" in check["output"].lower()


def test_repository_readme_does_not_hand_maintain_build_job_total() -> None:
    readme = (ROOT / README).read_text(encoding="utf-8")

    assert not re.search(r"(?i)\b\d[\d,]*\s*jobs?\b", readme)
    assert "18308" not in readme
    assert "18282" not in readme
    assert "临时脚本" not in readme
    assert "proof-docs" in readme


def test_repository_classification_is_machine_readable() -> None:
    payload = json.loads((ROOT / CLASSIFICATION).read_text(encoding="utf-8"))

    assert payload["version"] == 1
    auxiliary = payload["auxiliary_lemmas"]
    assert isinstance(auxiliary, dict)
    assert sum(len(names) for names in auxiliary.values()) == 58


def test_repository_tex_labels_match_lean_theorems() -> None:
    sources = "\n".join(
        path.read_text(encoding="utf-8")
        for path in sorted((ROOT / "proofs" / "Frontier").rglob("*.lean"))
    )
    lean_names = set(
        re.findall(r"^(@\[[^\]]*\]\s*)?theorem\s+([A-Za-z0-9_]+)", sources, re.M)
    )
    lean_names = {name for _, name in lean_names}
    tex = "\n".join(
        path.read_text(encoding="utf-8")
        for path in sorted((ROOT / "proofs" / "tex").glob("*.tex"))
    )
    labels = re.findall(r"\\label\{thm:([^}]+)\}", tex)
    refs = re.findall(r"\\ref\{thm:([^}]+)\}", tex)

    assert len(labels) == len(set(labels)) == 84
    assert set(labels) <= lean_names
    assert set(refs) <= set(labels)
