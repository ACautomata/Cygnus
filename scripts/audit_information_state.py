"""Offline frozen-rollout information-state research audit (spec #126).

Usage::

    python scripts/audit_information_state.py \
        --input examples/audit/det-verifier-minimal.json \
        --output /path/outside/repo/report.json

The command enumerates the declared finite joint law with exact rational
arithmetic. It never calls an online generator, training server, or implicit
environment configuration, and never modifies the production reward entry.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Sequence

SOURCE_ROOT = Path(__file__).resolve().parents[1]
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

from cygnus.adapters.information_audit import AuditReportSerializer, ClaimDocumentReader
from cygnus.audit.evaluation import JointExpectationEvaluator
from cygnus.audit.model import AuditDeclarationError
from cygnus.audit.service import InformationStateAuditor


class InformationAuditCommand:
    """Command-line adapter for the frozen information-state audit use case."""

    def run(self, argv: Sequence[str] | None = None) -> int:
        args = self.build_parser().parse_args(argv)
        input_path = Path(args.input)
        output_path = Path(args.output)
        try:
            loaded = ClaimDocumentReader().read(input_path)
            outcome = InformationStateAuditor(JointExpectationEvaluator()).audit(
                loaded.witness, loaded.reward, loaded.claims
            )
            serializer = AuditReportSerializer(SOURCE_ROOT)
            report = serializer.build_report(loaded, outcome)
        except (OSError, KeyError, TypeError, ValueError) as exc:
            message = str(exc) or type(exc).__name__
            print(f"error: {message}", file=sys.stderr)
            print(
                json.dumps(
                    {"status": "error", "error": message},
                    ensure_ascii=False,
                    sort_keys=True,
                )
            )
            return 2

        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        print(serializer.render_human(report))
        return 1 if outcome.has_refutation else 0

    def build_parser(self) -> argparse.ArgumentParser:
        parser = argparse.ArgumentParser(
            description=(
                "Enumerate a frozen finite joint law and audit conditional Brier "
                "risk, expected paper reward, and information-state claims."
            )
        )
        parser.add_argument("--input", required=True, help="explicit JSON witness declaration")
        parser.add_argument("--output", required=True, help="machine-readable JSON output path")
        return parser


def main(argv: Sequence[str] | None = None) -> int:
    return InformationAuditCommand().run(argv)


if __name__ == "__main__":
    raise SystemExit(main())
