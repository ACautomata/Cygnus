"""AST/module-graph audit for independent recomputation scripts."""

from __future__ import annotations

import ast
from pathlib import Path


class RecomputeDependencyAudit:
    """Computes direct and transitive imports of a script without regex text checks."""

    def __init__(self, root: Path) -> None:
        self.root = root.resolve()

    def imports_of(self, path: Path) -> set[str]:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        modules: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    modules.add(alias.name)
            elif isinstance(node, ast.ImportFrom):
                if node.level:
                    modules.add("." * node.level + (node.module or ""))
                elif node.module:
                    modules.add(node.module)
        return modules

    def _module_path(self, module: str) -> Path | None:
        if module.startswith("."):
            return None
        relative = Path(*module.split("."))
        file_candidate = self.root / relative.with_suffix(".py")
        if file_candidate.is_file():
            return file_candidate
        package_candidate = self.root / relative / "__init__.py"
        if package_candidate.is_file():
            return package_candidate
        return None

    def project_dependencies(self, script: Path) -> tuple[str, ...]:
        pending = [script.resolve()]
        visited: set[Path] = set()
        dependencies: set[str] = set()
        while pending:
            current = pending.pop()
            if current in visited:
                continue
            visited.add(current)
            for module in self.imports_of(current):
                top = module.split(".")[0]
                if top in ("cygnus", "scripts", "tests"):
                    dependencies.add(module)
                    continue
                local = self._module_path(module)
                if local is not None:
                    pending.append(local)
        return tuple(sorted(dependencies))
