"""Reconcile saved health rollouts with their original aggregate metrics.

Usage::

    python scripts/audit_health.py --run-dir /persistent/run --step 10

The command reads JSONL artifacts only. It never starts generation, loads a
checkpoint, or connects to training. Historical aggregate-only checkpoints
return a machine-readable ``insufficient_evidence`` report instead of
inventing per-sample statistics. Use ``--strict-evidence`` to make that state
a non-zero exit for automated evidence gates.

Replay rebuilds the reward shape and tau the audit rows recorded and refuses
any other value, so auditing a bimodal arm needs that shape and tau in the
process environment::

    CYGNUS_REWARD_SHAPE=bimodal CYGNUS_REWARD_TAU=0.3 \
        python scripts/audit_health.py --run-dir /persistent/run --step 10

``--reward-shape`` and ``--reward-tau`` set the same two values for this
command without exporting them for anything else.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Sequence

# Keep direct ``python scripts/audit_health.py`` usable from a source checkout
# as well as from an installed package. This is entry-point path setup only.
SOURCE_ROOT = Path(__file__).resolve().parents[1]
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

from cygnus.adapters.health_reconciliation import (
    HealthAuditReconciler,
    HealthObservationReader,
)
from cygnus.adapters.reward_entry import RewardEntryFactory


class HealthAuditCommand:
    """Command-line adapter for the offline health reconciliation use case."""

    def run(self, argv: Sequence[str] | None = None) -> int:
        args = self.build_parser().parse_args(argv)
        run_dir = Path(args.run_dir)
        try:
            result = HealthAuditReconciler(
                observation_reader=HealthObservationReader(
                    entry_factory=RewardEntryFactory(
                        shape=args.reward_shape, tau=args.reward_tau
                    )
                )
            ).reconcile(
                audit_path=Path(args.audit) if args.audit else (
                    run_dir / "health_rollouts.jsonl"
                ),
                metrics_path=Path(args.metrics) if args.metrics else (
                    run_dir / "health_metrics.jsonl"
                ),
                step=args.step,
                allow_aggregate_only=not args.strict_evidence,
                tolerance=args.tolerance,
                attempt_id=args.attempt_id,
            )
        except (OSError, ValueError) as error:
            print(json.dumps({
                "status": "error",
                "step": args.step,
                "message": str(error),
            }, ensure_ascii=False, sort_keys=True))
            return 2
        print(json.dumps(result.as_row(), ensure_ascii=False, sort_keys=True))
        return 0

    def build_parser(self) -> argparse.ArgumentParser:
        parser = argparse.ArgumentParser(
            description=(
                "Recompute original health metrics from saved rollouts; "
                "never infer missing per-sample evidence."
            )
        )
        parser.add_argument("--run-dir", required=True)
        parser.add_argument("--step", required=True, type=int)
        parser.add_argument("--audit", help="override health_rollouts.jsonl")
        parser.add_argument("--metrics", help="override health_metrics.jsonl")
        parser.add_argument(
            "--attempt-id",
            help="select one complete aggregate and its matching audit rows",
        )
        parser.add_argument(
            "--tolerance",
            type=float,
            default=HealthAuditReconciler.DEFAULT_TOLERANCE,
            help="absolute floating-point comparison tolerance (default 1e-12)",
        )
        parser.add_argument(
            "--strict-evidence",
            action="store_true",
            help="reject aggregate-only history instead of reporting it",
        )
        parser.add_argument(
            "--reward-shape",
            choices=("paper", "bimodal"),
            default=None,
            help=(
                "reward shape to replay with; defaults to CYGNUS_REWARD_SHAPE"
            ),
        )
        parser.add_argument(
            "--reward-tau",
            type=float,
            default=None,
            help=(
                "bimodal gate width to replay with; defaults to "
                "CYGNUS_REWARD_TAU"
            ),
        )
        return parser


def main(argv: Sequence[str] | None = None) -> int:
    return HealthAuditCommand().run(argv)


if __name__ == "__main__":
    raise SystemExit(main())
