"""Independent target classifications shared by inventory and change review."""

import json
from pathlib import Path


class ProofPolicy:
    SIDES = ("python", "lean")
    DEFAULT_OWNER = "#240"
    OWNERS = (None, "#239", "#246", "#247")
    FILE = Path("cygnus/cli/proof_policy.json")

    def load(self, root):
        policy = json.loads((root / self.FILE).read_text())
        if not isinstance(policy, dict) or set(policy) != set(self.SIDES):
            raise ValueError("invalid proof policy schema")
        return {side: self.classifications(policy[side]) for side in self.SIDES}

    def classifications(self, groups):
        if not isinstance(groups, list):
            raise ValueError("invalid classification list")
        rows = {}
        for group in groups:
            if (not isinstance(group, dict) or set(group) != {"owner", "reason", "targets"}
                    or group["owner"] not in self.OWNERS
                    or not isinstance(group["reason"], str) or not group["reason"].strip()
                    or not isinstance(group["targets"], list)):
                raise ValueError(f"invalid classification: {group}")
            for name in group["targets"]:
                if not isinstance(name, str) or not name.strip() or name in rows:
                    raise ValueError(f"invalid or duplicate classification: {name}")
                rows[name] = {"owner": group["owner"], "reason": group["reason"]}
        return rows
