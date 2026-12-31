"""Independent exact-rational recomputation of an information-state audit.

This verifier intentionally shares NO code with the main audit package. It
reads the raw finite joint law and recomputes conditional Brier risks and
expected paper-code rewards directly from the defining sums using
``fractions.Fraction``.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import sys
from typing import Any, Sequence


@dataclass(frozen=True)
class PaperCodeRewardRule:
    """Paper code reward (ADR-0002) evaluated directly from its defining formula."""

    format_valid: bool

    def reward(self, outcome: int, confidence: Fraction) -> Fraction:
        if not self.format_valid:
            return Fraction(0)
        return (
            Fraction(1, 2)
            + Fraction(outcome, 2)
            + Fraction(1, 2) * (1 - (Fraction(outcome) - confidence) ** 2)
        )


@dataclass(frozen=True)
class WitnessRecomputer:
    """Recompute a finite joint-law witness and compare it with a saved report."""

    claim: dict[str, Any]
    report: dict[str, Any]
    source_path: Path

    def conditional_rate(self, segment: str) -> Fraction:
        environment = self.claim["environment"]
        kind = environment["kind"]
        if kind == "deterministic_verifier":
            return Fraction(environment["verifier"]["mapping"][segment])
        if kind == "stochastic_latent_correctness":
            return Fraction(environment["conditional_laws"][segment]["p_cond"])
        raise ValueError(f"unsupported environment kind: {kind!r}")

    def run(self) -> dict[str, Any]:
        reward_rule = PaperCodeRewardRule(
            format_valid=bool(self.claim["reward"].get("format_valid", True))
        )
        raw_atoms = self.claim["joint_distribution"]
        total_weight = Fraction(0)
        exp_brier = Fraction(0)
        min_brier = Fraction(0)
        exp_reward = Fraction(0)
        opt_reward = Fraction(0)
        mismatches: list[str] = []

        for atom in raw_atoms:
            segment = atom["solve_segment"]
            q = Fraction(atom["confidence"]["value"])
            w = Fraction(atom["weight"])
            p = self.conditional_rate(segment)
            total_weight += w
            risk = p * (1 - q) ** 2 + (1 - p) * q ** 2
            var = p * (1 - p)
            reward = p * reward_rule.reward(1, q) + (1 - p) * reward_rule.reward(0, q)
            best = p * reward_rule.reward(1, p) + (1 - p) * reward_rule.reward(0, p)
            exp_brier += w * risk
            min_brier += w * var
            exp_reward += w * reward
            opt_reward += w * best

            saved_slice = self.report["summary"]["by_information_state"][segment]
            if Fraction(saved_slice["conditional_brier_risk"]) != risk:
                mismatches.append(f"{segment}:conditional_brier_risk")
            if Fraction(saved_slice["expected_reward"]) != reward:
                mismatches.append(f"{segment}:expected_reward")

        for key, value in (
            ("expected_brier_risk", exp_brier),
            ("minimum_expected_brier_risk", min_brier),
            ("expected_reward", exp_reward),
            ("optimal_expected_reward", opt_reward),
        ):
            if Fraction(self.report["summary"][key]) != value:
                mismatches.append(key)

        digest = hashlib.sha256(self.source_path.read_bytes()).hexdigest()
        if digest != self.report["input_sha256"]:
            mismatches.append("input_sha256")

        status = "match" if not mismatches else "mismatch"
        return {
            "status": status,
            "witness_id": self.claim["witness_id"],
            "input_sha256": digest,
            "atom_count": len(raw_atoms),
            "total_weight": str(total_weight),
            "expected_brier_risk": str(exp_brier),
            "minimum_expected_brier_risk": str(min_brier),
            "expected_reward": str(exp_reward),
            "optimal_expected_reward": str(opt_reward),
            "mismatches": mismatches,
        }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Independently recompute exact rational risks and rewards."
    )
    parser.add_argument("--input", required=True)
    parser.add_argument("--report", required=True)
    args = parser.parse_args(argv)

    input_path = Path(args.input)
    claim = json.loads(input_path.read_text(encoding="utf-8"))
    report = json.loads(Path(args.report).read_text(encoding="utf-8"))
    recomputer = WitnessRecomputer(
        claim=claim, report=report, source_path=input_path
    )
    result = recomputer.run()
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if result["status"] == "match" else 1


if __name__ == "__main__":
    raise SystemExit(main())
