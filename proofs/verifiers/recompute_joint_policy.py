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



class IndependentRewardComparison:
    """Independent T3 recomputation with derived candidates and exact polynomials.

    Candidate membership, provenance and exclusions are derived from T2 defects
    confirmed on the declared finite law plus explicit declaration extensions.
    Brier-family candidates are recomputed exactly in full; non-polynomial
    candidates are checked for provenance/decision and self-consistent reported
    optima, without importing project code.
    """

    def __init__(self, claim: dict[str, Any], report: dict[str, Any], base_dir: Path) -> None:
        self.claim = claim
        self.report = report
        self.base_dir = base_dir
        self.actions = tuple(Fraction(q) for q in claim["reporting_actions"])
        self.atoms = claim["joint_distribution"]

    @staticmethod
    def reward(outcome: int, q: Fraction, weight: Fraction) -> Fraction:
        return Fraction(1) + Fraction(outcome, 2) - (1 + weight) * (q - outcome) ** 2 / 2

    @staticmethod
    def expected(rate: Fraction, q: Fraction, weight: Fraction) -> Fraction:
        return Fraction(1) + (rate - (1 + weight) * (rate * (1 - q) ** 2 + (1 - rate) * q ** 2)) / 2

    def best_q(self, rate: Fraction, weight: Fraction) -> Fraction:
        return max(self.actions, key=lambda q: (self.expected(rate, q, weight), -q))

    @staticmethod
    def state_key(atom: dict[str, Any]) -> str:
        return atom.get("analysis") or atom["atom_id"]

    @staticmethod
    def marginal_key(atom: dict[str, Any], field: str) -> str:
        return atom.get(field, atom["atom_id"])

    def optimize_level(self, atoms: list[dict[str, Any]], group_field: str, weight: Fraction, level: str) -> dict[str, Any]:
        active = [atom for atom in atoms if Fraction(atom["weight"]) > 0]
        groups: dict[str, list[dict[str, Any]]] = {}
        for atom in active:
            key = self.state_key(atom) if group_field == "analysis" else self.marginal_key(atom, group_field)
            groups.setdefault(key, []).append(atom)
        reports: dict[str, Fraction] = {}
        for key, members in groups.items():
            mass = sum((Fraction(atom["weight"]) for atom in members), Fraction(0))
            if mass == 0:
                continue
            rate = sum((Fraction(atom["weight"]) * atom["outcome"] for atom in members), Fraction(0)) / mass
            reports[key] = self.best_q(rate, weight)
        total = sum((Fraction(atom["weight"]) for atom in active), Fraction(0))
        reward = sum(
            (Fraction(atom["weight"]) * self.reward(atom["outcome"], reports[self.state_key(atom) if group_field == "analysis" else self.marginal_key(atom, group_field)], weight)
             for atom in active),
            Fraction(0),
        )
        accuracy = sum((Fraction(atom["weight"]) * atom["outcome"] for atom in active), Fraction(0)) / total
        risk = sum(
            (Fraction(atom["weight"]) * (reports[self.state_key(atom) if group_field == "analysis" else self.marginal_key(atom, group_field)] - atom["outcome"]) ** 2
             for atom in active),
            Fraction(0),
        ) / total
        return {
            "answer": level,
            "expected_reward": str(reward),
            "accuracy": str(accuracy),
            "expected_brier_risk": str(risk),
            "confidence_by_information_state": {str(key): str(value) for key, value in reports.items()},
        }

    def policies(self, weight: Fraction) -> list[dict[str, Any]]:
        if self.claim.get("policy_space") != "deterministic_complete_joint_policies":
            raise ValueError("reward comparison needs deterministic_complete_joint_policies")
        answers = self.claim.get("candidate_answers") or list(dict.fromkeys(atom["solve_segment"] for atom in self.claim["joint_distribution"]))
        evaluations = []
        for answer in answers:
            subset = [atom for atom in self.atoms if atom["solve_segment"] == answer]
            mass = sum((Fraction(atom["weight"]) for atom in subset), Fraction(0))
            if mass == 0:
                continue
            normalized = [dict(atom, weight=str(Fraction(atom["weight"]) / mass)) for atom in subset]
            optimized = self.optimize_level(normalized, "analysis", weight, answer)
            optimized["answer"] = answer
            evaluations.append(optimized)
        return evaluations

    @staticmethod
    def _joint_pair(evaluations: list[dict[str, Any]]) -> tuple[dict[str, Any], dict[str, Any]]:
        best_reward_value = max(Fraction(item["expected_reward"]) for item in evaluations)
        reward_contenders = [item for item in evaluations if Fraction(item["expected_reward"]) == best_reward_value]
        reward_best = min(reward_contenders, key=lambda item: item["answer"])
        best_accuracy = max(Fraction(item["accuracy"]) for item in evaluations)
        accuracy_contenders = [item for item in evaluations if Fraction(item["accuracy"]) == best_accuracy]
        accuracy_best = min(accuracy_contenders, key=lambda item: item["answer"])
        return reward_best, accuracy_best

    @staticmethod
    def _check(mismatches: list[str], prefix: str, field: str, actual: object, saved: object) -> None:
        if str(actual) != str(saved):
            mismatches.append(f"{prefix}:{field}")

    def _check_evaluation(self, mismatches: list[str], prefix: str, actual: dict[str, Any], saved: dict[str, Any]) -> None:
        for field in ("answer", "expected_reward", "accuracy", "expected_brier_risk"):
            self._check(mismatches, prefix, field, actual[field], saved[field])
        if actual["confidence_by_information_state"] != saved["confidence_by_information_state"]:
            mismatches.append(f"{prefix}:confidence_by_information_state")

    def _load_environment(self, name: str) -> dict[str, Any]:
        return json.loads((self.base_dir / name).read_text(encoding="utf-8"))

    def _confirmed_defects(self) -> list[str]:
        """Independently confirm T2 defects on the declared finite law."""
        defects: list[str] = []
        evaluations = self.policies(Fraction(0))
        reward_best, accuracy_best = self._joint_pair(evaluations)
        if Fraction(reward_best["accuracy"]) < Fraction(accuracy_best["accuracy"]):
            defects.append("joint_accuracy_inversion")
        marginal_level = self.claim["marginal_information"]
        marginal_field = {"prompt": "prompt", "answer": "solve_segment"}.get(
            marginal_level
        )
        if marginal_field is None:
            raise ValueError("unsupported marginal_information")
        reporting = self.optimize_level(
            self.atoms, "analysis", Fraction(0), "reporting"
        )
        marginal = self.optimize_level(
            self.atoms, marginal_field, Fraction(0), marginal_level
        )
        if Fraction(reporting["expected_reward"]) > Fraction(
            marginal["expected_reward"]
        ):
            defects.append("marginal_to_conditional_bridge_failure")
        return defects

    @staticmethod
    def _brier_candidate_id(weight: Fraction) -> str:
        return "paper_code" if weight == 0 else f"brier_extra_{weight}"

    @staticmethod
    def _extension_spec(kind: str, parameter: object) -> tuple[str, Fraction | None]:
        if kind == "brier_extra":
            weight = Fraction(str(parameter))
            return f"brier_extra_{weight}", weight
        if kind == "bimodal":
            tau = Fraction(str(parameter))
            return f"bimodal_tau_{tau}", None
        if kind in ("logarithmic", "spherical"):
            return kind, None
        raise ValueError(f"unsupported extra candidate kind {kind!r}")

    def _expected_candidates(
        self, declaration: dict[str, Any]
    ) -> tuple[list[dict[str, Any]], list[dict[str, str]], list[str]]:
        defects = self._confirmed_defects()
        defect_ids = set(defects)
        derived: list[dict[str, Any]] = [
            {
                "candidate_id": "paper_code",
                "origin": "baseline",
                "targeted_defect": None,
                "family": "brier",
                "weight": Fraction(0),
            }
        ]
        if "joint_accuracy_inversion" in defect_ids:
            derived.append(
                {
                    "candidate_id": "logarithmic",
                    "origin": "derived_from_confirmed_defect",
                    "targeted_defect": "joint_accuracy_inversion",
                    "family": "logarithmic",
                    "weight": None,
                }
            )
            derived.append(
                {
                    "candidate_id": "spherical",
                    "origin": "derived_from_confirmed_defect",
                    "targeted_defect": "joint_accuracy_inversion",
                    "family": "spherical",
                    "weight": None,
                }
            )
        for text in declaration.get("extra_brier_weights", []):
            weight = Fraction(text)
            derived.append(
                {
                    "candidate_id": f"brier_extra_{weight}",
                    "origin": "declaration_extension",
                    "targeted_defect": (
                        "joint_accuracy_inversion"
                        if "joint_accuracy_inversion" in defect_ids
                        else None
                    ),
                    "family": "brier",
                    "weight": weight,
                }
            )
        bridge_defect = (
            "marginal_to_conditional_bridge_failure"
            if "marginal_to_conditional_bridge_failure" in defect_ids
            else None
        )
        for text in declaration.get("bimodal_taus", []):
            tau = Fraction(text)
            derived.append(
                {
                    "candidate_id": f"bimodal_tau_{tau}",
                    "origin": "declaration_extension",
                    "targeted_defect": bridge_defect,
                    "family": "bimodal",
                    "weight": None,
                }
            )
        for item in declaration.get("extra_candidates", []):
            kind = item["kind"]
            raw_parameter = item.get("weight") if kind == "brier_extra" else item.get("tau")
            candidate_id, weight = self._extension_spec(kind, raw_parameter)
            derived.append(
                {
                    "candidate_id": candidate_id,
                    "origin": "declaration_extension",
                    "targeted_defect": sorted(defect_ids)[0] if defect_ids else None,
                    "family": "brier" if kind == "brier_extra" else kind,
                    "weight": weight,
                }
            )
        exclusions = list(declaration.get("exclude_candidates", []))
        final: list[dict[str, Any]] = []
        excluded_rows: list[dict[str, str]] = []
        for item in derived:
            if item["candidate_id"] in exclusions and item["origin"] != "baseline":
                excluded_rows.append(
                    {
                        "candidate_id": item["candidate_id"],
                        "origin": item["origin"],
                        "targeted_defect": item["targeted_defect"] or "none",
                        "reason": "excluded_by_declaration",
                    }
                )
                continue
            final.append(item)
        known_ids = {row["candidate_id"] for row in excluded_rows} | {"paper_code"}
        unknown = sorted(set(exclusions) - known_ids)
        return final, excluded_rows, unknown

    def _verify_derivation(
        self,
        reward_report: dict[str, Any],
        declaration: dict[str, Any],
        defects: list[str],
        excluded_rows: list[dict[str, str]],
        unknown_exclusions: list[str],
        mismatches: list[str],
    ) -> None:
        derivation = reward_report.get("candidate_derivation")
        if not isinstance(derivation, dict):
            mismatches.append("candidate_derivation:missing")
            return
        saved_defects = [
            item.get("defect_id")
            for item in derivation.get("confirmed_defects", [])
            if isinstance(item, dict)
        ]
        if saved_defects != defects:
            mismatches.append("candidate_derivation:confirmed_defects")
        if derivation.get("excluded_candidates") != excluded_rows:
            mismatches.append("candidate_derivation:excluded_candidates")
        if derivation.get("baseline") != "paper_code":
            mismatches.append("candidate_derivation:baseline")
        extensions = derivation.get("extensions", {})
        expected_extensions = {
            "extra_brier_weights": list(declaration.get("extra_brier_weights", [])),
            "bimodal_taus": list(declaration.get("bimodal_taus", [])),
            "extra_candidates": [
                {
                    "kind": item["kind"],
                    "parameter": (
                        item.get("weight")
                        if item["kind"] == "brier_extra"
                        else item.get("tau")
                        if item["kind"] == "bimodal"
                        else None
                    ),
                }
                for item in declaration.get("extra_candidates", [])
            ],
            "exclude_candidates": list(declaration.get("exclude_candidates", [])),
        }
        if extensions != expected_extensions:
            mismatches.append("candidate_derivation:extensions")
        if unknown_exclusions:
            mismatches.append(
                "candidate_derivation:unknown_exclusions:"
                + ",".join(unknown_exclusions)
            )

    def _verify_non_brier_candidate(
        self,
        saved: dict[str, Any],
        spec: dict[str, Any],
        mismatches: list[str],
    ) -> None:
        candidate_id = spec["candidate_id"]
        if saved.get("candidate_origin") != spec["origin"]:
            mismatches.append(f"{candidate_id}:candidate_origin")
        if saved.get("targeted_defect") != spec["targeted_defect"]:
            mismatches.append(f"{candidate_id}:targeted_defect")
        if saved.get("decision") != "eliminate":
            mismatches.append(f"{candidate_id}:decision")
        if saved.get("decision_reason") != saved.get("elimination_reason"):
            mismatches.append(f"{candidate_id}:elimination_reason")
        if not saved.get("decision_reason"):
            mismatches.append(f"{candidate_id}:decision_reason")
        joint = saved.get("joint_optimum", {})
        accuracy = saved.get("accuracy_optimum", {})
        inversion = False
        if "accuracy" in joint and "accuracy" in accuracy:
            inversion = Fraction(joint["accuracy"]) < Fraction(accuracy["accuracy"])
        if saved.get("joint_accuracy_inversion") is not inversion:
            mismatches.append(f"{candidate_id}:joint_accuracy_inversion")

    def recompute(self) -> dict[str, Any]:
        mismatches: list[str] = []
        reward_report = self.report.get("reward_comparison")
        declaration = self.claim.get("reward_comparison")
        if reward_report is None or declaration is None:
            return {"mismatches": ["reward_comparison:missing_report_or_declaration"], "checked_candidates": []}
        saved_rows = reward_report.get("candidates", [])
        saved_candidates = {row["candidate_id"]: row for row in saved_rows}
        specs, excluded_rows, unknown_exclusions = self._expected_candidates(declaration)
        defects = self._confirmed_defects()
        self._verify_derivation(
            reward_report,
            declaration,
            defects,
            excluded_rows,
            unknown_exclusions,
            mismatches,
        )
        expected_ids = [spec["candidate_id"] for spec in specs]
        saved_ids = [row.get("candidate_id") for row in saved_rows]
        if saved_ids != expected_ids:
            mismatches.append("candidates:list")
        if reward_report.get("candidate_count") != len(expected_ids):
            mismatches.append("candidate_count")
        if reward_report.get("randomness") != (
            "none; deterministic exact enumeration with no resampling"
        ):
            mismatches.append("randomness")
        checked: list[str] = []
        primary_claim, primary_atoms, primary_actions = self.claim, self.atoms, self.actions
        marginal_level = self.claim["marginal_information"]
        marginal_field = {"prompt": "prompt", "answer": "solve_segment"}.get(marginal_level)
        if marginal_field is None:
            raise ValueError("unsupported marginal_information")
        paired_atoms = [
            atom for atom in self.atoms
            if Fraction(atom["weight"]) > 0 and atom.get("outcome") is not None
        ]
        control_claim = self._load_environment(declaration["deterministic_control_input"])
        control_ids = [
            row.get("candidate_id")
            for row in reward_report.get("deterministic_verifier_control", {}).get(
                "candidates", []
            )
        ]
        if control_ids != expected_ids:
            mismatches.append("deterministic_control:candidates")
        for spec in specs:
            candidate_id = spec["candidate_id"]
            weight = spec["weight"]
            checked.append(candidate_id)
            if candidate_id not in saved_candidates:
                mismatches.append(f"{candidate_id}:missing_candidate")
                continue
            saved = saved_candidates[candidate_id]
            if saved.get("candidate_origin") != spec["origin"]:
                mismatches.append(f"{candidate_id}:candidate_origin")
            if saved.get("targeted_defect") != spec["targeted_defect"]:
                mismatches.append(f"{candidate_id}:targeted_defect")
            expected_decision = (
                "retain_baseline" if candidate_id == "paper_code" else "eliminate"
            )
            if saved.get("decision") != expected_decision:
                mismatches.append(f"{candidate_id}:decision")
            if spec["family"] != "brier":
                self._verify_non_brier_candidate(saved, spec, mismatches)
                continue
            assert weight is not None
            conditional = self.optimize_level(self.atoms, "analysis", weight, "reporting")
            self._check_evaluation(mismatches, f"{candidate_id}:conditional", conditional, saved["conditional"])
            marginal = self.optimize_level(self.atoms, marginal_field, weight, marginal_level)
            self._check_evaluation(mismatches, f"{candidate_id}:marginal", marginal, saved["marginal"])
            evaluations = self.policies(weight)
            reward_best, accuracy_best = self._joint_pair(evaluations)
            self._check_evaluation(mismatches, f"{candidate_id}:joint_optimum", reward_best, saved["joint_optimum"])
            self._check_evaluation(mismatches, f"{candidate_id}:accuracy_optimum", accuracy_best, saved["accuracy_optimum"])
            inversion = Fraction(reward_best["accuracy"]) < Fraction(accuracy_best["accuracy"])
            self._check(mismatches, f"{candidate_id}:joint_accuracy_inversion", "value", inversion, saved["joint_accuracy_inversion"])

            rewards = []
            for outcome in (0, 1):
                for q in (Fraction(0), Fraction(1)):
                    value = self.reward(outcome, q, weight)
                    rewards.append({"outcome": outcome, "confidence": str(q), "value": str(value)})
            if rewards != saved["boundary_rewards"]:
                mismatches.append(f"{candidate_id}:boundary_rewards")

            gradients = []
            for outcome in (0, 1):
                for q in (Fraction(0), Fraction(1)):
                    value = -(1 + weight) * (q - outcome)
                    gradients.append({"outcome": outcome, "confidence": str(q), "value": str(value)})
            if gradients != saved["boundary_gradients"]:
                mismatches.append(f"{candidate_id}:boundary_gradients")

            incentives = []
            for q in (Fraction(0), Fraction(1, 2), Fraction(1)):
                slope = (1 - (1 + weight) * (1 - 2 * q)) / 2
                incentives.append({"confidence": str(q), "d_reward_d_rate": str(slope)})
            if incentives != saved["correctness_incentive"]:
                mismatches.append(f"{candidate_id}:correctness_incentive")

            rates = (Fraction(0), Fraction(1, 20), Fraction(1, 10), Fraction(1, 4), Fraction(1, 2))
            zero = self.expected(Fraction(0), Fraction(0), weight)
            wrong = self.reward(0, Fraction(0), weight)
            previous: Fraction | None = None
            low_rows = []
            for rate in rates:
                value = self.expected(rate, rate, weight)
                paper_value = Fraction(1) + rate**2 / 2
                below_zero = value < zero
                step_reversal = previous is not None and value < previous
                low_rows.append({
                    "rate": str(rate),
                    "paper_value": str(paper_value),
                    "candidate_value": str(value),
                    "own_zero_rate_value": str(zero),
                    "below_own_zero_rate_reward": below_zero,
                    "step_reversal_from_previous_rate": step_reversal,
                    "strict_accuracy_reversal": bool(below_zero or step_reversal),
                    "paper_relative_lower": value < paper_value,
                    "negative_wrong_low_confidence_reward": wrong < 0,
                })
                previous = value
            if low_rows != saved["low_rate_monotonicity"]:
                mismatches.append(f"{candidate_id}:low_rate_monotonicity")

            certain_wrong = self.expected(Fraction(0), Fraction(0), weight)
            half_rate = self.expected(Fraction(1, 2), Fraction(1, 2), weight)
            degenerate = {
                "certain_wrong_honest_reward": str(certain_wrong),
                "half_rate_honest_reward": str(half_rate),
                "certain_wrong_beats_half_rate": bool(certain_wrong > half_rate),
                "conditional_reward_unbounded_below": False,
                "unbounded_boundary": False,
            }
            if degenerate != saved["degenerate_policies"]:
                mismatches.append(f"{candidate_id}:degenerate_policies")

            paired = []
            left_values = []
            right_values = []
            for atom in paired_atoms:
                q = Fraction(atom.get("confidence", "0"))
                left_value = self.reward(atom["outcome"], q, Fraction(0))
                right_value = self.reward(atom["outcome"], q, weight)
                left_values.append(left_value)
                right_values.append(right_value)
                paired.append({
                    "atom_id": atom["atom_id"],
                    "outcome": atom["outcome"],
                    "weight": str(Fraction(atom["weight"])),
                    "confidence": str(q),
                    "left": str(left_value),
                    "right": str(right_value),
                })
            total_mass = sum((Fraction(atom["weight"]) for atom in paired_atoms), Fraction(0))
            left_mean = sum((left_values[i] * Fraction(atom["weight"]) for i, atom in enumerate(paired_atoms)), Fraction(0)) / total_mass
            right_mean = sum((right_values[i] * Fraction(atom["weight"]) for i, atom in enumerate(paired_atoms)), Fraction(0)) / total_mass
            left_order = sorted(range(len(paired)), key=lambda i: left_values[i])
            right_order = sorted(range(len(paired)), key=lambda i: right_values[i])
            for index, row in enumerate(paired):
                row["advantage_delta"] = str(right_values[index] - right_mean - (left_values[index] - left_mean))
                row["rank_change"] = left_order.index(index) - right_order.index(index)
                row["left_finite"] = True
                row["right_finite"] = True
            if paired != saved["paired_against_paper"]:
                mismatches.append(f"{candidate_id}:paired_against_paper")

            counter_saved = saved.get("counterexample_results", [])
            counter_actual = []
            for name in declaration.get("counterexample_inputs", []):
                other = self._load_environment(name)
                self.claim = other
                self.atoms = other["joint_distribution"]
                self.actions = tuple(Fraction(q) for q in other["reporting_actions"])
                other_evaluations = self.policies(weight)
                other_reward, other_accuracy = self._joint_pair(other_evaluations)
                counter_actual.append({
                    "input_name": name,
                    "environment_id": other["environment_id"],
                    "reward_optimal_answer": other_reward["answer"],
                    "accuracy_optimal_answer": other_accuracy["answer"],
                    "reward_optimal_accuracy": other_reward["accuracy"],
                    "accuracy_optimal_accuracy": other_accuracy["accuracy"],
                    "strict_accuracy_inversion": Fraction(other_reward["accuracy"]) < Fraction(other_accuracy["accuracy"]),
                })
            self.claim, self.atoms, self.actions = primary_claim, primary_atoms, primary_actions
            if counter_actual != counter_saved:
                mismatches.append(f"{candidate_id}:counterexample_results")

            self.actions = tuple(Fraction(q) for q in control_claim["reporting_actions"])
            self.atoms = control_claim["joint_distribution"]
            self.claim = control_claim
            control_evaluations = self.policies(weight)
            control_reward, control_accuracy = self._joint_pair(control_evaluations)
            saved_control = next(
                (row for row in reward_report["deterministic_verifier_control"]["candidates"]
                 if row["candidate_id"] == candidate_id),
                None,
            )
            if saved_control is None:
                mismatches.append(f"{candidate_id}:deterministic_control_missing")
            else:
                expected_control = {
                    "candidate_id": candidate_id,
                    "reward_answer": control_reward["answer"],
                    "accuracy_answer": control_accuracy["answer"],
                    "preserved": Fraction(control_reward["accuracy"]) >= Fraction(control_accuracy["accuracy"]),
                }
                if expected_control != saved_control:
                    mismatches.append(f"{candidate_id}:deterministic_control")
            self.claim, self.atoms, self.actions = primary_claim, primary_atoms, primary_actions

        lean_grid_witness = self._lean_grid_witness()
        static_low_rate_witness = self._static_low_rate_witness()
        if lean_grid_witness != {
            "accuracy_a": "1/4", "accuracy_b": "2/5",
            "paper_policy_a": "17/16", "paper_policy_b": "27/25",
            "weight1_policy_a": "1", "weight1_policy_b": "24/25",
        }:
            mismatches.append("lean_grid_witness_mismatch")
        if static_low_rate_witness != {"rate": "1/4", "zero_rate": "1", "value": "15/16"}:
            mismatches.append("static_low_rate_witness_mismatch")
        return {
            "mismatches": mismatches,
            "checked_candidates": checked,
            "confirmed_defects": defects,
            "excluded_candidates": excluded_rows,
            "lean_grid_witness": lean_grid_witness,
            "static_low_rate_witness": static_low_rate_witness,
        }

    def _lean_grid_witness(self) -> dict[str, str]:
        path = self.base_dir / "reward-brier-weight-inversion.json"
        claim = json.loads(path.read_text(encoding="utf-8"))
        saved_claim, saved_atoms, saved_actions = self.claim, self.atoms, self.actions
        self.claim = claim
        self.atoms = claim["joint_distribution"]
        self.actions = tuple(Fraction(q) for q in claim["reporting_actions"])
        paper = {row["answer"]: row for row in self.policies(Fraction(0))}
        weight1 = {row["answer"]: row for row in self.policies(Fraction(1))}
        witness = {
            "paper_policy_a": paper["a"]["expected_reward"],
            "paper_policy_b": paper["b"]["expected_reward"],
            "weight1_policy_a": weight1["a"]["expected_reward"],
            "weight1_policy_b": weight1["b"]["expected_reward"],
            "accuracy_a": paper["a"]["accuracy"],
            "accuracy_b": paper["b"]["accuracy"],
        }
        self.claim, self.atoms, self.actions = saved_claim, saved_atoms, saved_actions
        return witness

    def _static_low_rate_witness(self) -> dict[str, str]:
        weight = Fraction(1)
        zero_rate = self.expected(Fraction(0), Fraction(0), weight)
        value = self.expected(Fraction(1, 4), Fraction(1, 4), weight)
        return {"rate": "1/4", "zero_rate": str(zero_rate), "value": str(value)}

class IndependentVerificationCommand:
    def run(self, argv: list[str] | None = None) -> int:
        parser = argparse.ArgumentParser(description="Independently recompute and rediscover exact joint-policy witnesses.")
        parser.add_argument("--input", required=True)
        parser.add_argument("--report", required=True)
        parser.add_argument("--rediscover", action="store_true")
        parser.add_argument("--reward-comparison", action="store_true")
        args = parser.parse_args(argv)
        source = Path(args.input)
        claim = json.loads(source.read_text(encoding="utf-8"))
        report = json.loads(Path(args.report).read_text(encoding="utf-8"))
        result = IndependentFiniteLaw(claim).recompute(report)
        if hashlib.sha256(source.read_bytes()).hexdigest() != report["input_sha256"]:
            result["mismatches"].append("input_sha256")
        if args.reward_comparison:
            reward_result = IndependentRewardComparison(claim, report, source.parent).recompute()
            result["reward_comparison"] = reward_result
            result["mismatches"].extend(reward_result["mismatches"])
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
