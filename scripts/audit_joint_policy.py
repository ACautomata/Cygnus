"""Exact finite joint-policy audit for spec #127; no online generation or training."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

SOURCE_ROOT = Path(__file__).resolve().parents[1]
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

from cygnus.adapters.joint_policy import JointPolicyDocumentReader, JointPolicyReport


class JointPolicyAuditCommand:
    def run(self, argv: list[str] | None = None) -> int:
        parser = argparse.ArgumentParser(description="Audit exact finite joint-policy bridge propositions.")
        parser.add_argument("--input", required=True)
        parser.add_argument("--output", required=True)
        parser.add_argument("--reward-comparison", action="store_true")
        args = parser.parse_args(argv)
        try:
            document = JointPolicyDocumentReader().read(Path(args.input))
            report = JointPolicyReport().build(document, include_rewards=args.reward_comparison)
        except (OSError, KeyError, TypeError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            print(json.dumps({"status": "error", "error": str(exc)}, ensure_ascii=False))
            return 2
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(JointPolicyReport.render(report))
        return 1 if report["status"] == "refuted" and not args.reward_comparison else 0


def main() -> None:
    raise SystemExit(JointPolicyAuditCommand().run())


if __name__ == "__main__":
    main()
