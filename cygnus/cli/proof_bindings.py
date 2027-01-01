"""Collect logical Microscopium bindings from a single isolated checkout."""

import ast
import sys
from pathlib import Path

from microscopium import Manifest, SpecRegistry


class ProofBindings:
    def __init__(self, root):
        self.root = root
        self.projects = {"cygnus": root / "proofs"}

    def _imports_bindings(self, tree):
        verifier = {"CheckRunner", "Manifest", "SpecRegistry", "SuiteResult", "Verdict"}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                if any(item.name.split(".")[0] == "microscopium" for item in node.names):
                    return True
            elif isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] == "microscopium":
                if any(item.name not in verifier for item in node.names):
                    return True
        return False

    def collect(self):
        package = self.root / "cygnus"
        registry = SpecRegistry()
        # The verl adapter needs optional external runtime packages absent from
        # proof environments and declares no @check bindings of its own.
        registry.collect(package, exclude=("verl", "verlplugin.py"))
        # SpecRegistry._visit skips property objects, so visit fget explicitly.
        for module in list(sys.modules.values()):
            path = getattr(module, "__file__", None)
            if not path or not Path(path).resolve().is_relative_to(package.resolve()):
                continue
            source = Path(path)
            if not self._imports_bindings(ast.parse(source.read_text(), filename=str(source))):
                continue
            for value in vars(module).values():
                if isinstance(value, type) and value.__module__ == module.__name__:
                    for member in vars(value).values():
                        if isinstance(member, property) and member.fget is not None:
                            registry.collect(member.fget)
        return registry.bindings


def main():
    collector = ProofBindings(Path.cwd())
    manifest = Manifest.build(collector.collect(), projects=collector.projects)
    print(manifest.to_json())


if __name__ == "__main__":
    main()
