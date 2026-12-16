"""Unified offline frozen-rollout research audit (spec #125; tickets #126-#131).

This is the single Python user entry point for every research-audit mode.  All
modes consume an explicit JSON declaration and write machine-readable evidence
plus a human-readable summary; nothing calls an online generator, training
server, implicit environment configuration, or production reward entry.

Modes are selected by the declaration itself:

* T1 information-state claim (default claim document), optionally with T4
  ``estimator_study`` and T5 ``policy_optimization`` blocks;
* T2 joint-policy bridge declaration (``environment_id`` + ``information_states``);
* T3 reward-shape comparison (the same T2 declaration carrying a
  ``reward_comparison`` block, or passed with ``--reward-comparison``);
* T6 real-material audit (``declaration_kind == "real_material_audit"``).

Exit codes: ``0`` means no refutation (or an evidence-gate report),
``1`` means the audited claim is refuted (including T2/T3 reports),
``2`` means an invalid or incompatible declaration.

Usage::

    python scripts/audit_information_state.py \
        --input examples/audit/det-verifier-minimal.json \
        --output /path/outside/repo/report.json
    python scripts/audit_information_state.py \
        --input examples/audit/joint-policy-stochastic-inversion.json \
        --output /path/outside/repo/t2.json
    python scripts/audit_information_state.py \
        --input examples/audit/reward-comparison-study.json \
        --output /path/outside/repo/t3.json --reward-comparison
    python scripts/audit_information_state.py \
        --input examples/audit/real-material-spec125.json \
        --output /path/outside/repo/t6.json

T2 reports check fixed-information-state optimality, marginal-to-conditional
bridge counterexamples, and joint-policy accuracy inversion.  T3 derives its
candidate set from T2 defects confirmed on the same frozen finite law and
evaluates each candidate on identical atoms with exact rational arithmetic.

T4 adds an ``estimator_study`` block: self-inclusive, ``K/(K-1)`` scale
compensation, leave-one-out, declared weighted baselines, and exact confidence
expectation on one frozen sample, reporting expected gradient, bias, gradient
second moment, variance and SNR with a single recommendation.

T5 adds a ``policy_optimization`` block: an exact reference path enumerates
every K-rollout group while a Monte Carlo path uses the same seed and per-step
draw order across arms; policies and sampled actions may diverge after updates.
The report distinguishes the static optimum from the iteratively reachable state.

T6 audits whether unaggregated trajectory material exists.  With no trajectory
input it reports ``insufficient_evidence``, records missing fields and
per-field capability downgrades, and emits no substitute numbers.  With
explicitly supplied trajectory inputs it validates every declared field, computes
the confirmed counterexample-mechanism frequency and, when token/logprob/mask
are present, the frozen actor gradient; missing fields degrade field-by-field.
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
from cygnus.adapters.joint_policy import JointPolicyDocumentReader, JointPolicyReport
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
                result = RealMaterialAuditor().audit(
                    real_loaded.declaration, real_loaded.trajectory_material
                )
                serializer = RealMaterialReportSerializer(SOURCE_ROOT)
                report = serializer.build_report(real_loaded, result)
                output_path.parent.mkdir(parents=True, exist_ok=True)
                output_path.write_text(
                    json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8",
                )
                print(serializer.render_human(report))
                return 0
            if self._is_joint_policy_document(input_path):
                document = JointPolicyDocumentReader().read(input_path)
                include_rewards = args.reward_comparison or document.reward_comparison is not None
                joint_report = JointPolicyReport().build(
                    document, include_rewards=include_rewards
                )
                output_path.parent.mkdir(parents=True, exist_ok=True)
                output_path.write_text(
                    json.dumps(joint_report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8",
                )
                print(JointPolicyReport.render(joint_report))
                return 1 if joint_report["status"] == "refuted" else 0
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
        parser.add_argument(
            "--reward-comparison",
            action="store_true",
            help="require and run the T3 reward_comparison block on a joint-policy declaration",
        )
        return parser

    @staticmethod
    def _is_joint_policy_document(path: Path) -> bool:
        try:
            payload = json.loads(path.read_bytes().decode("utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            return False
        return (
            isinstance(payload, dict)
            and "environment_id" in payload
            and "information_states" in payload
        )


def main(argv: Sequence[str] | None = None) -> int:
    return InformationAuditCommand().run(argv)


if __name__ == "__main__":
    raise SystemExit(main())
