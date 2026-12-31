"""Collect logical Microscopium bindings from a single isolated checkout."""

import ast
import json
from importlib import import_module
from pathlib import Path

from microscopium import Manifest, SpecRegistry


class ProofBindings:
    def __init__(self, root):
        self.root = root
        self.projects = {"cygnus": root / "proofs"}

    def _imports_bindings(self, tree):
        # Archived verifiers may require dev dependencies. Only skip known
        # runner imports, keeping aliases, wildcard and module imports eligible.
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
        registry = SpecRegistry()
        policy = self.root / "cygnus/cli/proof_policy.json"
        groups = json.loads(policy.read_text())["python"] if policy.exists() else []
        targets = tuple(name for group in groups if group["owner"] for name in group["targets"])
        for path in sorted((self.root / "cygnus").rglob("*.py")):
            tree = ast.parse(path.read_text(), filename=str(path))
            name = ".".join(path.relative_to(self.root).with_suffix("").parts).removesuffix(".__init__")
            if not any(key.startswith(name + ".") for key in targets) and not self._imports_bindings(tree):
                continue
            module = import_module(name)
            if Path(module.__file__).resolve() != path.resolve():
                raise ValueError(f"unexpected import outside checkout: {name}")
            registry.collect_module(module)
            for node in tree.body:
                if isinstance(node, ast.ClassDef):
                    for member in vars(getattr(module, node.name)).values():
                        if isinstance(member, property) and member.fget:
                            registry.collect(member.fget)
        return registry.bindings


def main():
    collector = ProofBindings(Path.cwd())
    manifest = Manifest.build(collector.collect(), projects=collector.projects)
    print(manifest.to_json())


if __name__ == "__main__":
    main()
