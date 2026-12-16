"""Independent exact-rational rediscovery; deliberately imports no project code.

This verifier groups raw atoms by their declared reporting state, computes
conditional rates from the full finite outcome distribution, and independently
maximizes confidence on the declared grid. With --rediscover it also searches
small rational-grid witnesses instead of reading an author's counterexample.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from fractions import Fraction
from pathlib import Path
from typing import Any


class IndependentFiniteLaw:
    """Raw finite outcomes and their direct exact-rational calculations."""

    def __init__(self, claim: dict[str, Any]) -> None:
        self.claim = claim
        self.atoms = claim["joint_distribution"]
        self.actions = tuple(Fraction(q) for q in claim["reporting_actions"])

    @staticmethod
    def eq8(c: int, q: Fraction) -> Fraction:
        return Fraction(c) - (q - c) ** 2

    def group(self, rows: list[dict[str, Any]], field: str) -> dict[str, list[dict[str, Any]]]:
        groups: dict[str, list[dict[str, Any]]] = {}
        for atom in rows:
            groups.setdefault(atom.get(field, atom["atom_id"]), []).append(atom)
        return groups

    def best_q(self, rows: list[dict[str, Any]]) -> Fraction:
        mass = sum(Fraction(row["weight"]) for row in rows)
        rate = sum(Fraction(row["weight"]) * row["outcome"] for row in rows) / mass
        return max(
            self.actions,
            key=lambda q: rate * self.eq8(1, q) + (1 - rate) * self.eq8(0, q),
        )

    def optimize(self, rows: list[dict[str, Any]], field: str) -> dict[str, Fraction]:
        mass = sum(Fraction(row["weight"]) for row in rows)
        reports = {}
        for group in self.group(rows, field).values():
            q = self.best_q(group)
            for row in group:
                reports[row["atom_id"]] = q
        return {
            "reward": Fraction(1) + sum(
                Fraction(row["weight"]) * self.eq8(row["outcome"], reports[row["atom_id"]])
                for row in rows
            ) / 2,
            "accuracy": sum(Fraction(row["weight"]) * row["outcome"] for row in rows) / mass,
            "brier": sum(
                Fraction(row["weight"]) * (reports[row["atom_id"]] - row["outcome"]) ** 2
                for row in rows
            ) / mass,
        }

    def candidates(self) -> dict[str, dict[str, Fraction]]:
        if self.claim.get("policy_space") != "deterministic_complete_joint_policies":
            return {}
        answers = self.claim["candidate_answers"]
        output = {}
        for answer in answers:
            rows = [row for row in self.atoms if row["solve_segment"] == answer]
            mass = sum(Fraction(row["weight"]) for row in rows)
            normalized = [dict(row, weight=str(Fraction(row["weight"]) / mass)) for row in rows]
            output[answer] = self.optimize(normalized, "analysis")
        return output

    def recompute(self, report: dict[str, Any]) -> dict[str, Any]:
        mismatches = []
        marginal_field = {"prompt": "prompt", "answer": "solve_segment"}.get(
            self.claim["marginal_information"]
        )
        if marginal_field is None:
            raise ValueError("unsupported marginal_information")
        for field, saved_key in (("analysis", "conditional_optimum"), (marginal_field, "marginal_optimum")):
            actual = self.optimize(self.atoms, field)
            saved = report["counterexample"][saved_key]
            for key, name in (("reward", "expected_reward"), ("accuracy", "accuracy"), ("brier", "expected_brier_risk")):
                if actual[key] != Fraction(saved[name]):
                    mismatches.append(f"{saved_key}:{name}")
        candidates = self.candidates()
        comparison = report["counterexample"]["joint_accuracy_inversion"]
        independently_computed = {}
        if candidates:
            reward_answer = max(candidates, key=lambda answer: candidates[answer]["reward"])
            accuracy_answer = max(candidates, key=lambda answer: candidates[answer]["accuracy"])
            independently_computed = {
                "reward_optimal_expected_reward": str(candidates[reward_answer]["reward"]),
                "accuracy_optimal_expected_reward": str(candidates[accuracy_answer]["reward"]),
                "reward_optimal_accuracy": str(candidates[reward_answer]["accuracy"]),
                "accuracy_optimal_accuracy": str(candidates[accuracy_answer]["accuracy"]),
            }
            for key, saved_key in (
                ("reward_optimal_expected_reward", ("reward_optimal_policy", "expected_reward")),
                ("accuracy_optimal_expected_reward", ("accuracy_optimal_policy", "expected_reward")),
                ("reward_optimal_accuracy", ("reward_optimal_policy", "accuracy")),
                ("accuracy_optimal_accuracy", ("accuracy_optimal_policy", "accuracy")),
            ):
                if Fraction(independently_computed[key]) != Fraction(comparison[saved_key[0]][saved_key[1]]):
                    mismatches.append(key)
        return {"mismatches": mismatches, "independently_computed": independently_computed}

    def rediscover_marginal_counterexample(self) -> dict[str, Any]:
        """Independently enumerate two-prompt/shared-answer verifier outcomes."""
        for first, second in itertools.product((0, 1), repeat=2):
            if first == second:
                continue
            outcomes = (first, second)
            marginal_q = Fraction(first + second, 2)
            marginal_reward = sum(
                (Fraction(1) + self.eq8(c, marginal_q) / 2) / 2 for c in outcomes
            )
            conditional_reward = sum(
                (Fraction(1) + self.eq8(c, Fraction(c)) / 2) / 2 for c in outcomes
            )
            if conditional_reward > marginal_reward:
                return {
                    "found": True,
                    "atoms": [
                        {"prompt": "x1", "answer": "shared", "weight": "1/2", "outcome": first},
                        {"prompt": "x2", "answer": "shared", "weight": "1/2", "outcome": second},
                    ],
                    "marginal_q": str(marginal_q),
                    "conditional_q": [str(first), str(second)],
                    "marginal_reward": str(marginal_reward),
                    "conditional_reward": str(conditional_reward),
                }
        return {"found": False}

    def rediscover(self) -> dict[str, str | bool] | None:
        """Search a small integer grid and return the first complete witness."""
        grid = [Fraction(i, 4) for i in range(5)]
        for a0, a1, b in itertools.product(grid, repeat=3):
            for wa0, wa1 in itertools.product(grid, repeat=2):
                if wa0 + wa1 == 0 or a0 == a1:
                    continue
                a_accuracy = (wa0 * a0 + wa1 * a1) / (wa0 + wa1)
                a_reward = 1 + (wa0 * a0**2 + wa1 * a1**2) / (2 * (wa0 + wa1))
                b_reward = 1 + b**2 / 2
                if a_accuracy < b and a_reward > b_reward:
                    return {
                        "found": True,
                        "A_reporting_states": [
                            {
                                "weight_within_A": str(wa0 / (wa0 + wa1)),
                                "p_cond": str(a0), "optimal_q": str(a0),
                                "outcome_weights_within_A": {
                                    "correct": str(wa0 * a0 / (wa0 + wa1)),
                                    "wrong": str(wa0 * (1 - a0) / (wa0 + wa1)),
                                },
                            },
                            {
                                "weight_within_A": str(wa1 / (wa0 + wa1)),
                                "p_cond": str(a1), "optimal_q": str(a1),
                                "outcome_weights_within_A": {
                                    "correct": str(wa1 * a1 / (wa0 + wa1)),
                                    "wrong": str(wa1 * (1 - a1) / (wa0 + wa1)),
                                },
                            },
                        ],
                        "B_reporting_states": [{
                            "weight_within_B": "1", "p_cond": str(b), "optimal_q": str(b),
                            "outcome_weights_within_B": {"correct": str(b), "wrong": str(1 - b)},
                        }],
                        "A_accuracy": str(a_accuracy),
                        "B_accuracy": str(b),
                        "A_reward": str(a_reward),
                        "B_reward": str(b_reward),
                    }
        return {"found": False}


class IndependentVerificationCommand:
    def run(self, argv: list[str] | None = None) -> int:
        parser = argparse.ArgumentParser(description="Independently recompute and rediscover exact joint-policy witnesses.")
        parser.add_argument("--input", required=True)
        parser.add_argument("--report", required=True)
        parser.add_argument("--rediscover", action="store_true")
        args = parser.parse_args(argv)
        source = Path(args.input)
        claim = json.loads(source.read_text(encoding="utf-8"))
        report = json.loads(Path(args.report).read_text(encoding="utf-8"))
        result = IndependentFiniteLaw(claim).recompute(report)
        if hashlib.sha256(source.read_bytes()).hexdigest() != report["input_sha256"]:
            result["mismatches"].append("input_sha256")
        rediscovery = IndependentFiniteLaw(claim).rediscover() if args.rediscover else None
        result["rediscovered_inversion"] = bool(rediscovery and rediscovery["found"])
        result["rediscovered_witness"] = rediscovery
        marginal_rediscovery = IndependentFiniteLaw(claim).rediscover_marginal_counterexample() if args.rediscover else None
        result["rediscovered_marginal_counterexample"] = bool(
            marginal_rediscovery and marginal_rediscovery["found"]
        )
        result["rediscovered_marginal_witness"] = marginal_rediscovery
        if args.rediscover and not result["rediscovered_marginal_counterexample"]:
            result["mismatches"].append("independent search found no marginal counterexample")
        if args.rediscover and not result["rediscovered_inversion"]:
            result["mismatches"].append("independent search found no inversion")
        result["status"] = "match" if not result["mismatches"] else "mismatch"
        print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
        return 0 if result["status"] == "match" else 1


def main() -> None:
    raise SystemExit(IndependentVerificationCommand().run())


if __name__ == "__main__":
    main()
