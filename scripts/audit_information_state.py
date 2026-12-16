"""Offline frozen-rollout research audit (spec #126 / #129).

Usage::

    python scripts/audit_information_state.py \
        --input examples/audit/det-verifier-minimal.json \
        --output /path/outside/repo/report.json

    # T4 frozen-rollout policy-gradient estimator comparison
    python scripts/audit_information_state.py \
        --input examples/audit/t4-det-baseline.json \
        --output /path/outside/repo/t4-det-baseline.report.json
    python scripts/recompute_estimator_study.py \
        --input examples/audit/t4-det-baseline.json \
        --report /path/outside/repo/t4-det-baseline.report.json

The command enumerates the declared finite joint law with exact rational
arithmetic. It never calls an online generator, training server, or implicit
environment configuration, and never modifies the production reward entry.

When the input is a ``real_material_audit`` declaration (T6), the same command
audits whether unaggregated training rollouts exist.  Without a verified
trajectory input it reports ``insufficient_evidence``, records missing fields
and per-field capability downgrades, and emits no substitute numbers.

When the declaration carries an ``estimator_study`` block, the same command also
runs the T4 estimator arms (self-inclusive, ``K/(K-1)`` scale compensation,
leave-one-out, declared weighted baselines, and exact confidence expectation)
on one frozen sample and reports expected gradient, bias, gradient second
moment, variance and SNR together with a single recommendation.

When the declaration carries a ``policy_optimization`` block (T5), the command
runs a finite-policy gradient optimization study: an exact reference path that
enumerates every K-rollout group, and a common-random-number Monte Carlo path
over the same initialisation, action space, steps and step size.  Each step
records the objective, expected gradient, bias, variance, accuracy, conditional
and marginal calibration, confidence distribution and degeneration flags; the
report distinguishes the static optimum from the iteratively reachable endpoint.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

SOURCE_ROOT = Path(__file__).resolve().parents[1]
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

from cygnus.adapters.information_audit import AuditReportSerializer, ClaimDocumentReader
from cygnus.adapters.real_material_audit import (
    RealMaterialDocumentReader,
    RealMaterialReportSerializer,
)
from cygnus.audit.evaluation import JointExpectationEvaluator
from cygnus.audit.policy_optimization import PolicyOptimizationRunner
from cygnus.audit.real_material import RealMaterialAuditor
from cygnus.audit.service import InformationStateAuditor
from cygnus.audit.study import EstimatorStudyRunner


class InformationAuditCommand:
    """Command-line adapter for the frozen information-state audit use case."""

    def run(self, argv: Sequence[str] | None = None) -> int:
        args = self.build_parser().parse_args(argv)
        input_path = Path(args.input)
        output_path = Path(args.output)
        try:
            real_reader = RealMaterialDocumentReader()
            if real_reader.matches(input_path):
                real_loaded = real_reader.read(input_path)
                result = RealMaterialAuditor().audit(real_loaded.declaration)
                serializer = RealMaterialReportSerializer(SOURCE_ROOT)
                report = serializer.build_report(real_loaded, result)
                output_path.parent.mkdir(parents=True, exist_ok=True)
                output_path.write_text(
                    json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8",
                )
                print(serializer.render_human(report))
                return 0
            loaded = ClaimDocumentReader().read(input_path)
            outcome = InformationStateAuditor(JointExpectationEvaluator()).audit(
                loaded.witness, loaded.reward, loaded.claims
            )
            study = (
                EstimatorStudyRunner().run(
                    loaded.witness, loaded.reward, loaded.estimator_study
                )
                if loaded.estimator_study is not None
                else None
            )
            optimization = (
                PolicyOptimizationRunner(
                    loaded.policy_optimization, loaded.witness
                ).run()
                if loaded.policy_optimization is not None
                else None
            )
            serializer = AuditReportSerializer(SOURCE_ROOT)
            report = serializer.build_report(
                loaded, outcome, study, optimization
            )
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
        parser.add_argument(
            "--input",
            required=True,
            help="explicit JSON witness declaration or real-material audit declaration",
        )
        parser.add_argument("--output", required=True, help="machine-readable JSON output path")
        return parser


def main(argv: Sequence[str] | None = None) -> int:
    return InformationAuditCommand().run(argv)


if __name__ == "__main__":
    raise SystemExit(main())
