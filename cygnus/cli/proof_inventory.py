"""Reconcile independently classified targets with Microscopium manifest relations.

Coverage is structural only. The proof and test verdicts belong to the runner.
"""
from __future__ import annotations

import argparse
import ast
import json
import re
from pathlib import Path

if __package__:
    from cygnus.cli.proof_policy import ProofPolicy
else:
    from proof_policy import ProofPolicy


class PythonTargets:
    """Include private, nested and asynchronous definitions, including adapters."""

    def __init__(self, module: str):
        self.module = module

    def collect(self, node: ast.AST, parent: str | None = None):
        prefix = self.module if parent is None else parent
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            prefix = f"{prefix}.{node.name}"
            if not isinstance(node, ast.ClassDef):
                yield prefix
        for child in ast.iter_child_nodes(node):
            yield from self.collect(child, prefix)


class LeanSource:
    """Recognize the project's declaration syntax, rejecting ambiguous declarations."""

    NAME = r"[\w']+(?:\.[\w']+)*"
    NAMESPACE = re.compile(rf"namespace\s+({NAME})")
    SECTION = re.compile(
        r"(?:@\[expose\]\s*)?(?:public\s+)?(?:noncomputable\s+)?(?:meta\s+)?"
        rf"section(?:\s+({NAME}))?"
    )
    END = re.compile(rf"end(?:\s+({NAME}))?")
    UNSUPPORTED = re.compile(
        r"\b(?:namespace|theorem|lemma)\b|(?:^|\s)(?:section|end|mutual)(?=\s|$)"
    )
    DECLARATION = re.compile(
        r"(?:@\[[^]]*\]\s*)*(?:(?:private|protected|public|noncomputable)\s+)*"
        r"(?:theorem|lemma)\s+([\w'.]+)(?=\s|[:({\[]|$)"
    )

    def lines(self, path):
        depth = 0
        for raw in path.read_text().splitlines():
            code = []
            for token in re.findall(r'/-|-/|--|"(?:\\.|[^"\\])*"|.', raw):
                if token == "/-":
                    depth += 1
                    code.append(" ")
                elif depth:
                    if token == "-/":
                        depth -= 1
                elif token == "--":
                    break
                else:
                    code.append(token if not token.startswith('"') else " ")
            yield "".join(code).strip()
        if depth:
            raise ValueError(f"unterminated Lean comment in {path}")


class ProofInventory:
    def __init__(self, root: Path):
        self.root = root

    def _python(self):
        names = set()
        for path in (self.root / "cygnus").rglob("*.py"):
            module = ".".join(path.relative_to(self.root).with_suffix("").parts)
            targets = PythonTargets(module.removesuffix(".__init__"))
            names.update(targets.collect(ast.parse(path.read_text(), filename=str(path))))
        return names

    def _lean(self):
        modules = {}
        proofs = self.root / "proofs"
        for path in (proofs / "Frontier").rglob("*.lean"):
            module = ".".join(path.relative_to(proofs).with_suffix("").parts)
            # Lean pushes one scope per dotted component. Anonymous scopes
            # have an empty label and only they can close with a bare end.
            scope = []
            for number, line in enumerate(LeanSource().lines(path), 1):
                if len(re.findall(r"\b(?:theorem|lemma)\b", line)) > 1:
                    raise ValueError(f"unsupported multiple declarations in {path}: {line}")
                if match := LeanSource.NAMESPACE.fullmatch(line):
                    scope.extend(("namespace", part) for part in match[1].split("."))
                elif match := LeanSource.SECTION.fullmatch(line):
                    scope.extend(("section", part) for part in (match[1] or "").split("."))
                elif line == "mutual":
                    scope.append(("mutual", ""))
                elif match := LeanSource.END.fullmatch(line):
                    labels = (match[1] or "").split(".")
                    if [label for _, label in scope[-len(labels):]] != labels:
                        raise ValueError(f"unmatched Lean end in {path}:{number}: {line}")
                    del scope[-len(labels):]
                elif match := LeanSource.DECLARATION.match(line):
                    namespace = [label for kind, label in scope if kind == "namespace"]
                    name = ".".join([*namespace, match[1]])
                    if name in modules:
                        raise ValueError(f"duplicate theorem {name}")
                    modules[name] = module
                elif LeanSource.UNSUPPORTED.search(line):
                    raise ValueError(f"unsupported declaration in {path}: {line}")
        return modules

    def report(self, relations):
        policy = ProofPolicy().load(self.root)
        modules = self._lean()
        found = {"python": self._python(), "lean": set(modules)}
        errors = []
        migration = {}
        result = {"schema_version": 1, "errors": errors, "migration": migration}
        bindings = {"python": set(), "lean": set()}
        for row in relations:
            if (row["function"] not in found["python"] or row["project"] != "cygnus"
                    or modules.get(row["theorem"]) != row["module"]):
                errors.append(f"unknown binding endpoint: {row['id']}")
                continue
            bindings["python"].add(row["function"])
            bindings["lean"].add(row["theorem"])
        for side, targets in found.items():
            rows = result[side] = {}
            for name, classification in policy[side].items():
                owner, reason = classification["owner"], classification["reason"]
                if name not in targets:
                    status = "stale"
                elif name in bindings[side]:
                    status = "bound"
                    if not owner:
                        errors.append(f"binding on excluded target: {name}")
                elif owner:
                    status = "gap"
                else:
                    status = "engineering" if side == "python" else "standalone"
                rows[name] = dict(status=status, reason=reason, owner=owner)
            for name in sorted(targets - rows.keys()):
                rows[name] = dict(status="unclassified", reason="classification required", owner=ProofPolicy.DEFAULT_OWNER)
            if not targets or not any(row["owner"] for row in rows.values()):
                errors.append(f"missing {side} scope or required targets")
            for name, row in sorted(rows.items()):
                if row["status"] in {"gap", "stale", "unclassified"}:
                    owner = row["owner"] or ProofPolicy.DEFAULT_OWNER
                    queue = migration.setdefault(owner, {"python": [], "lean": []})
                    queue[side].append(name)
        result["passed"] = not errors and not migration
        return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="Microscopium manifest or enclosing pilot report")
    payload = json.loads(parser.parse_args().manifest.read_text())
    manifest = payload.get("manifest", payload)
    report = ProofInventory(Path(__file__).resolve().parents[2]).report(manifest["relations"])
    print(json.dumps(report, indent=2))
    return int(not report["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
