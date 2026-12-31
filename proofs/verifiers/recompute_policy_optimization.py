"""Independent exact-rational recomputation of a T5 policy-optimization report.

This verifier shares NO code with the main package: it re-reads the raw JSON
declaration and recomputes the static optimum, every exact reference-path step
(policy metrics, enumerated group moments, gradient bias/variance, conditional
confidence variance, updates and flags), and the Monte Carlo trajectory drawn
under the same seed and per-position uniform stream order (which does not couple
action trajectories after policies diverge) straight from the definitions with
``fractions.Fraction``.
"""

from __future__ import annotations

import argparse
import itertools
import json
import random
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Sequence


@dataclass(frozen=True)
class PolicyOptimizationProblem:
    """Parsed immutable policy-optimization declaration used by recomputation."""

    study: dict[str, Any]
    actions: tuple[dict[str, Any], ...]
    action_index: dict[str, int]
    initial: tuple[Fraction, ...]
    group_size: int
    steps: int
    step_size: Fraction

    def index_of(self, action_id: str) -> int:
        return self.action_index[action_id]

    @classmethod
    def build(cls, declaration: dict[str, Any]) -> "PolicyOptimizationProblem":
        study = declaration["policy_optimization"]
        rows = []
        for raw in study["actions"]:
            rows.append(
                {
                    "action_id": raw["action_id"],
                    "segment": raw["solve_segment"],
                    "support": tuple(
                        (
                            Fraction(entry["value"]),
                            Fraction(entry.get("weight", "1")),
                        )
                        for entry in raw["confidence_law"]
                    ),
                }
            )
        actions = tuple(rows)
        return cls(
            study=study,
            actions=actions,
            action_index={
                action["action_id"]: index
                for index, action in enumerate(actions)
            },
            initial=tuple(
                Fraction(study["initial_weights"][action["action_id"]])
                for action in actions
            ),
            group_size=int(study["group_size"]),
            steps=int(study["steps"]),
            step_size=Fraction(study["step_size"]),
        )


class PolicyOptimizationRecomputer:
    """Recompute a T5 report from its raw declaration."""

    def __init__(
        self, declaration: dict[str, Any], report: dict[str, Any]
    ) -> None:
        self.declaration = declaration
        self.report = report
        self.problem = PolicyOptimizationProblem.build(declaration)
        self.saved = report["policy_optimization"]
        self.mismatches: list[str] = []
        self.checked_steps = 0
        self.checked_mc_steps = 0
        self.outcome_cache: dict[str, int] = {}

    def _outcome_law(self, segment: str) -> tuple[tuple[int, Fraction], ...]:
        environment = self.declaration["environment"]
        if environment["kind"] == "deterministic_verifier":
            if segment not in self.outcome_cache:
                self.outcome_cache[segment] = int(
                    environment["verifier"]["mapping"][segment]
                )
            return ((self.outcome_cache[segment], Fraction(1)),)
        rate = Fraction(environment["conditional_laws"][segment]["p_cond"])
        if rate == 0:
            return ((0, Fraction(1)),)
        if rate == 1:
            return ((1, Fraction(1)),)
        return ((1, rate), (0, 1 - rate))

    @staticmethod
    def _reward(spec: dict[str, Any], outcome: int, confidence: Fraction) -> Fraction:
        c = Fraction(outcome)
        q = confidence
        kind = spec["kind"]
        if kind == "paper_code":
            return Fraction(1, 2) + c / 2 + Fraction(1, 2) * (1 - (q - c) ** 2)
        if kind == "paper_eq8":
            return c - (q - c) ** 2
        if kind == "brier_extra":
            weight = Fraction(spec["extra_weight"])
            return 1 + c / 2 - ((1 + weight) / 2) * (q - c) ** 2
        raise ValueError(f"unknown reward kind {kind!r}")

    def _action_statistics(self, reward: dict[str, Any]) -> list[dict[str, Fraction]]:
        rows = []
        for action in self.problem.actions:
            law = self._outcome_law(action["segment"])
            accuracy = sum(
                (Fraction(outcome) * weight for outcome, weight in law),
                Fraction(0),
            )
            mean_confidence = sum(
                (value * weight for value, weight in action["support"]),
                Fraction(0),
            )
            brier = Fraction(0)
            mean_reward = Fraction(0)
            for outcome, outcome_weight in law:
                for value, confidence_weight in action["support"]:
                    joint = outcome_weight * confidence_weight
                    brier += joint * (value - outcome) ** 2
                    mean_reward += joint * self._reward(reward, outcome, value)
            rows.append(
                {
                    "reward": mean_reward,
                    "accuracy": accuracy,
                    "confidence": mean_confidence,
                    "brier": brier,
                }
            )
        return rows

    def _metrics(
        self, weights: tuple[Fraction, ...], stats: list[dict[str, Fraction]]
    ) -> dict[str, Any]:
        objective = sum(
            (weight * row["reward"] for weight, row in zip(weights, stats)),
            Fraction(0),
        )
        accuracy = sum(
            (weight * row["accuracy"] for weight, row in zip(weights, stats)),
            Fraction(0),
        )
        confidence = sum(
            (weight * row["confidence"] for weight, row in zip(weights, stats)),
            Fraction(0),
        )
        brier = sum(
            (weight * row["brier"] for weight, row in zip(weights, stats)),
            Fraction(0),
        )
        distribution: dict[Fraction, Fraction] = {}
        for action, weight in zip(self.problem.actions, weights):
            if weight == 0:
                continue
            for value, channel_weight in action["support"]:
                distribution[value] = (
                    distribution.get(value, Fraction(0)) + weight * channel_weight
                )
        segments = []
        for segment in dict.fromkeys(action["segment"] for action in self.problem.actions):
            members = [
                (weight, row)
                for action, weight, row in zip(self.problem.actions, weights, stats)
                if action["segment"] == segment
            ]
            mass = sum((weight for weight, _ in members), Fraction(0))
            if mass == 0:
                continue
            rate = sum(
                (weight * row["accuracy"] for weight, row in members), Fraction(0)
            ) / mass
            mean_conf = sum(
                (weight * row["confidence"] for weight, row in members), Fraction(0)
            ) / mass
            cond_brier = sum(
                (weight * row["brier"] for weight, row in members), Fraction(0)
            ) / mass
            segments.append(
                {
                    "segment": segment,
                    "mass": mass,
                    "conditional_correctness_rate": rate,
                    "conditional_mean_confidence": mean_conf,
                    "conditional_calibration_gap": abs(mean_conf - rate),
                    "conditional_brier_risk": cond_brier,
                }
            )
        weighted_gap = sum(
            (row["mass"] * row["conditional_calibration_gap"] for row in segments),
            Fraction(0),
        )
        max_gap = max(
            (row["conditional_calibration_gap"] for row in segments),
            default=Fraction(0),
        )
        return {
            "objective": objective,
            "accuracy": accuracy,
            "confidence": confidence,
            "brier": brier,
            "distribution": distribution,
            "segments": segments,
            "weighted_gap": weighted_gap,
            "max_gap": max_gap,
            "marginal_gap": abs(confidence - accuracy),
        }

    def _leaves(
        self,
        weights: tuple[Fraction, ...],
        reward: dict[str, Any],
        mode: str,
    ) -> list[dict[str, Any]]:
        leaves = []
        for index, (action, action_weight) in enumerate(zip(self.problem.actions, weights)):
            if action_weight == 0:
                continue
            for outcome, outcome_weight in self._outcome_law(action["segment"]):
                if mode == "sampled":
                    for value, confidence_weight in action["support"]:
                        leaves.append(
                            {
                                "index": index,
                                "outcome": outcome,
                                "confidence": value,
                                "reward": self._reward(reward, outcome, value),
                                "weight": action_weight * outcome_weight * confidence_weight,
                            }
                        )
                else:
                    expected_reward = sum(
                        (
                            confidence_weight
                            * self._reward(reward, outcome, value)
                            for value, confidence_weight in action["support"]
                        ),
                        Fraction(0),
                    )
                    leaves.append(
                        {
                            "index": index,
                            "outcome": outcome,
                            "confidence": None,
                            "reward": expected_reward,
                            "weight": action_weight * outcome_weight,
                        }
                    )
        return leaves

    def _target(
        self, weights: tuple[Fraction, ...], stats: list[dict[str, Fraction]]
    ) -> dict[str, Fraction]:
        objective = sum(
            (weight * row["reward"] for weight, row in zip(weights, stats)),
            Fraction(0),
        )
        return {
            action["action_id"]: weight * (row["reward"] - objective)
            for action, weight, row in zip(self.problem.actions, weights, stats)
        }

    def _expected_gradient(
        self,
        weights: tuple[Fraction, ...],
        target: dict[str, Fraction],
        baseline: str,
    ) -> dict[str, Fraction]:
        k = self.problem.group_size
        if baseline == "self_inclusive":
            factor = Fraction(k - 1, k)
        elif baseline == "scale_compensated":
            factor = Fraction(k - 2, k - 1)
        elif baseline == "leave_one_out":
            factor = Fraction(1)
        else:
            raise ValueError(f"unknown baseline {baseline!r}")
        return {
            action["action_id"]: factor * target[action["action_id"]]
            for action in self.problem.actions
        }

    def _group_gradient(
        self,
        weights: tuple[Fraction, ...],
        action_indices: list[int],
        rewards: list[Fraction],
        baseline: str,
    ) -> list[Fraction]:
        k = self.problem.group_size
        total = sum(rewards, Fraction(0))
        if baseline == "self_inclusive":
            baselines = [total / k] * k
        elif baseline == "scale_compensated":
            baselines = [total / (k - 1)] * k
        elif baseline == "leave_one_out":
            baselines = [(total - reward) / (k - 1) for reward in rewards]
        else:
            raise ValueError(f"unknown baseline {baseline!r}")
        gradient = [Fraction(0)] * len(self.problem.actions)
        for position, weight in enumerate(weights):
            component = Fraction(0)
            for i in range(k):
                score = (Fraction(1) if action_indices[i] == position else Fraction(0)) - weight
                component += (rewards[i] - baselines[i]) * score
            gradient[position] = component / k
        return gradient

    def _enumerated_stats(
        self,
        weights: tuple[Fraction, ...],
        stats: list[dict[str, Fraction]],
        reward: dict[str, Any],
        baseline: str,
        mode: str,
    ) -> dict[str, Any]:
        leaves = self._leaves(weights, reward, mode)
        count = len(self.problem.actions)
        expected = [Fraction(0)] * count
        second = [Fraction(0)] * count
        all_equal_reward = Fraction(0)
        any_equal_reward = Fraction(0)
        all_equal_conf = Fraction(0)
        any_equal_conf = Fraction(0)
        ties_defined = all(leaf["confidence"] is not None for leaf in leaves)
        groups = 0
        for group in itertools.product(leaves, repeat=self.problem.group_size):
            weight = Fraction(1)
            for leaf in group:
                weight *= leaf["weight"]
            if weight == 0:
                continue
            groups += 1
            indices = [leaf["index"] for leaf in group]
            rewards = [leaf["reward"] for leaf in group]
            gradient = self._group_gradient(weights, indices, rewards, baseline)
            for position, value in enumerate(gradient):
                expected[position] += weight * value
                second[position] += weight * value * value
            distinct_rewards = len(set(rewards))
            if distinct_rewards == 1:
                all_equal_reward += weight
            if distinct_rewards < self.problem.group_size:
                any_equal_reward += weight
            if ties_defined:
                distinct_conf = len({leaf["confidence"] for leaf in group})
                if distinct_conf == 1:
                    all_equal_conf += weight
                if distinct_conf < self.problem.group_size:
                    any_equal_conf += weight
        target = self._target(weights, stats)
        expected_map = {
            action["action_id"]: value
            for action, value in zip(self.problem.actions, expected)
        }
        bias_map = {
            action_id: expected_map[action_id] - target[action_id]
            for action_id in target
        }
        variance = sum(
            (moment - mean * mean for moment, mean in zip(second, expected)),
            Fraction(0),
        )
        signal_sq = sum((value * value for value in expected), Fraction(0))
        return {
            "target": target,
            "expected": expected_map,
            "bias": bias_map,
            "bias_l2_squared": sum((value * value for value in bias_map.values()), Fraction(0)),
            "second_moment_trace": sum(second, Fraction(0)),
            "variance_trace": variance,
            "squared_signal_to_noise": signal_sq / variance if variance > 0 else None,
            "zero_signal": all(value == 0 for value in expected),
            "enumerated_groups": groups,
            "rollout_leaves": len(leaves),
            "group_ties": {
                "all_equal_reward_probability": all_equal_reward,
                "any_equal_reward_probability": any_equal_reward,
                "all_equal_confidence_probability": all_equal_conf if ties_defined else None,
                "any_equal_confidence_probability": any_equal_conf if ties_defined else None,
            },
        }

    def _update(
        self, weights: tuple[Fraction, ...], gradients: dict[str, Fraction]
    ) -> tuple[tuple[Fraction, ...], list[str]]:
        raw = []
        clipped = []
        for action, weight in zip(self.problem.actions, weights):
            gradient = gradients[action["action_id"]]
            factor = 1 + self.problem.step_size * gradient
            if factor <= 0:
                if weight > 0:
                    clipped.append(action["action_id"])
                factor = Fraction(0)
            raw.append(weight * factor)
        total = sum(raw, Fraction(0))
        if total <= 0:
            raise ValueError("degenerate update")
        return tuple(value / total for value in raw), clipped

    def _check_rational(
        self, arm_id: str, path: str, saved: Any, expected: Fraction
    ) -> None:
        try:
            actual = Fraction(saved)
        except (TypeError, ValueError, ZeroDivisionError):
            self.mismatches.append(f"{arm_id}:{path}:unparseable:{saved!r}")
            return
        if actual != expected:
            self.mismatches.append(f"{arm_id}:{path}:expected={expected} got={saved}")

    def _check_optional_rational(
        self, arm_id: str, path: str, saved: Any, expected: Fraction | None
    ) -> None:
        if expected is None:
            if saved is not None:
                self.mismatches.append(f"{arm_id}:{path}:expected=None got={saved}")
            return
        if saved is None:
            self.mismatches.append(f"{arm_id}:{path}:expected={expected} got=None")
            return
        self._check_rational(arm_id, path, saved, expected)

    def _check_map(
        self, arm_id: str, path: str, saved: dict[str, Any], expected: dict[str, Fraction]
    ) -> None:
        if set(saved) != set(expected):
            self.mismatches.append(f"{arm_id}:{path}:keys expected={sorted(expected)} got={sorted(saved)}")
            return
        for key, value in expected.items():
            self._check_rational(arm_id, f"{path}.{key}", saved[key], value)

    def _check_metrics(
        self, arm_id: str, prefix: str, saved: dict[str, Any], expected: dict[str, Any]
    ) -> None:
        self._check_rational(arm_id, f"{prefix}.expected_objective", saved["expected_objective"], expected["objective"])
        self._check_rational(arm_id, f"{prefix}.expected_accuracy", saved["expected_accuracy"], expected["accuracy"])
        self._check_rational(arm_id, f"{prefix}.expected_confidence", saved["expected_confidence"], expected["confidence"])
        self._check_rational(arm_id, f"{prefix}.expected_brier_risk", saved["expected_brier_risk"], expected["brier"])
        self._check_rational(arm_id, f"{prefix}.marginal_calibration_gap", saved["marginal_calibration_gap"], expected["marginal_gap"])
        self._check_rational(
            arm_id,
            f"{prefix}.conditional_calibration.weighted_gap",
            saved["conditional_calibration"]["weighted_gap"],
            expected["weighted_gap"],
        )
        self._check_rational(
            arm_id,
            f"{prefix}.conditional_calibration.max_gap",
            saved["conditional_calibration"]["max_gap"],
            expected["max_gap"],
        )
        saved_segments = saved["conditional_calibration"]["by_segment"]
        if len(saved_segments) != len(expected["segments"]):
            self.mismatches.append(f"{arm_id}:{prefix}.conditional_segments:length")
            return
        for index, (saved_row, expected_row) in enumerate(
            zip(saved_segments, expected["segments"])
        ):
            field = f"{prefix}.conditional_segments[{index}]"
            if saved_row["segment"] != expected_row["segment"]:
                self.mismatches.append(f"{arm_id}:{field}.segment")
            for key in (
                "mass",
                "conditional_correctness_rate",
                "conditional_mean_confidence",
                "conditional_calibration_gap",
                "conditional_brier_risk",
            ):
                self._check_rational(
                    arm_id, f"{field}.{key}", saved_row[key], expected_row[key]
                )
        saved_dist = saved["confidence_distribution"]
        expected_dist = {
            str(value): weight for value, weight in sorted(expected["distribution"].items())
        }
        if set(saved_dist) != set(expected_dist):
            self.mismatches.append(f"{arm_id}:{prefix}.confidence_distribution:keys")
        else:
            for key, value in expected_dist.items():
                self._check_rational(
                    arm_id, f"{prefix}.confidence_distribution.{key}", saved_dist[key], value
                )

    def _check_static(
        self,
        arm: dict[str, Any],
        static_saved: dict[str, Any],
        stats: list[dict[str, Fraction]],
    ) -> None:
        arm_id = arm["arm_id"]
        reward = arm["reward"]
        rewards = [row["reward"] for row in stats]
        best_reward = max(rewards)
        optimal = sorted(
            self.problem.actions[index]["action_id"]
            for index, value in enumerate(rewards)
            if value == best_reward
        )
        self._check_rational(arm_id, "static.max_expected_reward", static_saved["max_expected_reward"], best_reward)
        saved_optimal = [row["action_id"] for row in static_saved["reward_optimal_actions"]]
        if saved_optimal != optimal:
            self.mismatches.append(f"{arm_id}:static.reward_optimal_actions:expected={optimal} got={saved_optimal}")
        if static_saved["chosen_action"] != optimal[0]:
            self.mismatches.append(f"{arm_id}:static.chosen_action")
        best_accuracy = max(row["accuracy"] for row in stats)
        accuracy_optimal = sorted(
            self.problem.actions[index]["action_id"]
            for index, row in enumerate(stats)
            if row["accuracy"] == best_accuracy
        )
        self._check_rational(
            arm_id, "static.accuracy_optimal_max", static_saved["accuracy_optimal_max"], best_accuracy
        )
        if static_saved["accuracy_optimal_actions"] != accuracy_optimal:
            self.mismatches.append(f"{arm_id}:static.accuracy_optimal_actions")
        chosen_index = self.problem.index_of(static_saved["chosen_action"])
        vertex = tuple(
            Fraction(1) if index == chosen_index else Fraction(0)
            for index in range(len(self.problem.actions))
        )
        expected_metrics = self._metrics(vertex, stats)
        self._check_metrics(arm_id, "static.metrics", static_saved["metrics"], expected_metrics)

    def _check_exact_trace(
        self,
        arm: dict[str, Any],
        arm_saved: dict[str, Any],
        stats: list[dict[str, Fraction]],
        static_saved: dict[str, Any],
    ) -> None:
        arm_id = arm["arm_id"]
        reward = arm["reward"]
        baseline = arm["baseline"]
        mode = arm["confidence_mode"]
        static_max = Fraction(static_saved["max_expected_reward"])
        accuracy_max = Fraction(static_saved["accuracy_optimal_max"])
        weights = self.problem.initial
        trace_saved = arm_saved["exact_reference"]["trace"]
        if len(trace_saved) != self.problem.steps + 1:
            self.mismatches.append(f"{arm_id}:exact.trace_length")
            return
        initial_metrics = self._metrics(weights, stats)
        initial_accuracy = initial_metrics["accuracy"]
        previous_accuracy: Fraction | None = None
        thresholds = self.problem.study.get("thresholds", {})
        low_max = Fraction(thresholds.get("low_confidence_max", "1/10"))
        saturation_min = Fraction(thresholds.get("saturation_min", "9/10"))
        for step, saved in enumerate(trace_saved):
            if saved["step"] != step:
                self.mismatches.append(f"{arm_id}:exact[{step}].step")
            expected_weights = {
                action["action_id"]: weight
                for action, weight in zip(self.problem.actions, weights)
            }
            self._check_map(arm_id, f"exact[{step}].weights", saved["weights"], expected_weights)
            metrics = self._metrics(weights, stats)
            self._check_metrics(arm_id, f"exact[{step}].metrics", saved["metrics"], metrics)
            stats_exact = self._enumerated_stats(weights, stats, reward, baseline, mode)
            target = stats_exact["target"]
            expected_grad = stats_exact["expected"]
            self._check_map(arm_id, f"exact[{step}].target", saved["gradient_target"], target)
            self._check_map(arm_id, f"exact[{step}].expected", saved["gradient_expected"], expected_grad)
            self._check_map(arm_id, f"exact[{step}].bias", saved["gradient_bias"], stats_exact["bias"])
            self._check_rational(arm_id, f"exact[{step}].bias_l2", saved["gradient_bias_l2_squared"], stats_exact["bias_l2_squared"])
            self._check_rational(arm_id, f"exact[{step}].second_moment", saved["gradient_second_moment_trace"], stats_exact["second_moment_trace"])
            self._check_rational(arm_id, f"exact[{step}].variance", saved["gradient_variance_trace"], stats_exact["variance_trace"])
            self._check_optional_rational(
                arm_id,
                f"exact[{step}].snr",
                saved["gradient_squared_signal_to_noise"],
                stats_exact["squared_signal_to_noise"],
            )
            if saved["enumerated_groups"] != stats_exact["enumerated_groups"]:
                self.mismatches.append(f"{arm_id}:exact[{step}].enumerated_groups")
            if saved["rollout_leaves"] != stats_exact["rollout_leaves"]:
                self.mismatches.append(f"{arm_id}:exact[{step}].rollout_leaves")
            for key in (
                "all_equal_reward_probability",
                "any_equal_reward_probability",
                "all_equal_confidence_probability",
                "any_equal_confidence_probability",
            ):
                self._check_optional_rational(
                    arm_id,
                    f"exact[{step}].group_ties.{key}",
                    saved["group_ties"][key],
                    stats_exact["group_ties"][key],
                )
            self._check_rational(arm_id, f"exact[{step}].static_reward_gap", saved["static_reward_gap"], static_max - metrics["objective"])
            self._check_rational(arm_id, f"exact[{step}].static_accuracy_gap", saved["static_accuracy_gap"], accuracy_max - metrics["accuracy"])
            ties = stats_exact["group_ties"]
            expected_flags = {
                "zero_expected_gradient": stats_exact["zero_signal"],
                "low_confidence": metrics["confidence"] <= low_max,
                "low_confidence_degenerate": metrics["confidence"] <= low_max and metrics["accuracy"] <= Fraction(1, 2),
                "confidence_saturated": metrics["confidence"] >= saturation_min,
                "accuracy_dropped": previous_accuracy is not None and metrics["accuracy"] < previous_accuracy,
                "accuracy_below_initial": metrics["accuracy"] < initial_accuracy,
                "within_group_all_equal_reward": ties["all_equal_reward_probability"] == 1,
                "within_group_any_equal_reward": ties["any_equal_reward_probability"] == 1,
                "within_group_confidence_tie": (
                    ties["any_equal_confidence_probability"] is not None
                    and ties["any_equal_confidence_probability"] == 1
                ),
            }
            for key, value in expected_flags.items():
                if saved["flags"].get(key) != value:
                    self.mismatches.append(f"{arm_id}:exact[{step}].flags.{key}:expected={value} got={saved['flags'].get(key)}")
            if mode == "exact_expectation":
                sampled_stats = self._enumerated_stats(weights, stats, reward, baseline, "sampled")
                conditional = sampled_stats["variance_trace"] - stats_exact["variance_trace"]
                share = (
                    conditional / sampled_stats["variance_trace"]
                    if sampled_stats["variance_trace"] > 0
                    else None
                )
                saved_cv = saved.get("confidence_conditional_variance")
                if saved_cv is None:
                    self.mismatches.append(f"{arm_id}:exact[{step}].conditional_variance:missing")
                else:
                    self._check_rational(arm_id, f"exact[{step}].cv.sampled", saved_cv["sampled_variance_trace"], sampled_stats["variance_trace"])
                    self._check_rational(arm_id, f"exact[{step}].cv.exact", saved_cv["exact_variance_trace"], stats_exact["variance_trace"])
                    self._check_rational(arm_id, f"exact[{step}].cv.conditional", saved_cv["conditional_variance_trace"], conditional)
                    self._check_optional_rational(arm_id, f"exact[{step}].cv.share", saved_cv["conditional_variance_share"], share)
            previous_accuracy = metrics["accuracy"]
            if step < self.problem.steps:
                next_weights, clipped = self._update(weights, expected_grad)
                if saved["clipped_actions"] != clipped:
                    self.mismatches.append(f"{arm_id}:exact[{step}].clipped_actions:expected={clipped} got={saved['clipped_actions']}")
                expected_next = {
                    action["action_id"]: weight
                    for action, weight in zip(self.problem.actions, next_weights)
                }
                self._check_map(arm_id, f"exact[{step}].next_weights", saved["next_weights"], expected_next)
                weights = next_weights
            self.checked_steps += 1

    def _draw_index(
        self, weights: tuple[Fraction, ...], uniform: Fraction
    ) -> int:
        cumulative = Fraction(0)
        last = 0
        for index, weight in enumerate(weights):
            if weight <= 0:
                continue
            last = index
            cumulative += weight
            if uniform < cumulative:
                return index
        return last

    @staticmethod
    def _draw_discrete(support, uniform: Fraction):
        cumulative = Fraction(0)
        for value, weight in support:
            cumulative += weight
            if uniform < cumulative:
                return value
        return support[-1][0]

    def _check_mc_trace(
        self,
        arm: dict[str, Any],
        arm_saved: dict[str, Any],
        stats: list[dict[str, Fraction]],
        static_saved: dict[str, Any],
    ) -> None:
        arm_id = arm["arm_id"]
        reward = arm["reward"]
        baseline = arm["baseline"]
        mode = arm["confidence_mode"]
        static_max = Fraction(static_saved["max_expected_reward"])
        accuracy_max = Fraction(static_saved["accuracy_optimal_max"])
        mc = self.problem.study.get("monte_carlo", {})
        rng = random.Random(int(mc.get("seed", 20261216)))
        groups_per_step = int(mc.get("groups_per_step", 1))
        weights = self.problem.initial
        trace_saved = arm_saved["monte_carlo"]["trace"]
        if len(trace_saved) != self.problem.steps + 1:
            self.mismatches.append(f"{arm_id}:mc.trace_length")
            return
        for step, saved in enumerate(trace_saved):
            expected_weights = {
                action["action_id"]: weight
                for action, weight in zip(self.problem.actions, weights)
            }
            self._check_map(arm_id, f"mc[{step}].weights", saved["weights"], expected_weights)
            metrics = self._metrics(weights, stats)
            self._check_rational(arm_id, f"mc[{step}].objective", saved["metrics"]["expected_objective"], metrics["objective"])
            self._check_rational(arm_id, f"mc[{step}].accuracy", saved["metrics"]["expected_accuracy"], metrics["accuracy"])
            self._check_rational(arm_id, f"mc[{step}].static_reward_gap", saved["static_reward_gap"], static_max - metrics["objective"])
            self._check_rational(arm_id, f"mc[{step}].static_accuracy_gap", saved["static_accuracy_gap"], accuracy_max - metrics["accuracy"])
            target = self._target(weights, stats)
            closed = self._expected_gradient(weights, target, baseline)
            self._check_map(arm_id, f"mc[{step}].gradient_expected", saved["gradient_expected"], closed)
            if step < self.problem.steps:
                gradient_total = [Fraction(0)] * len(self.problem.actions)
                tie_counts = {
                    "total_groups": 0,
                    "all_equal_reward_groups": 0,
                    "any_equal_reward_groups": 0,
                    "confidence_tie_groups": 0,
                }
                for _ in range(groups_per_step):
                    indices = []
                    rewards = []
                    confidences = []
                    for _ in range(self.problem.group_size):
                        action_uniform = Fraction(rng.random()).limit_denominator(10**9)
                        outcome_uniform = Fraction(rng.random()).limit_denominator(10**9)
                        confidence_uniform = Fraction(rng.random()).limit_denominator(10**9)
                        index = self._draw_index(weights, action_uniform)
                        action = self.problem.actions[index]
                        law = self._outcome_law(action["segment"])
                        outcome = self._draw_discrete(law, outcome_uniform)
                        confidence = self._draw_discrete(action["support"], confidence_uniform)
                        if mode == "sampled":
                            reward_value = self._reward(reward, outcome, confidence)
                        else:
                            reward_value = sum(
                                (
                                    confidence_weight
                                    * self._reward(reward, outcome, value)
                                    for value, confidence_weight in action["support"]
                                ),
                                Fraction(0),
                            )
                        indices.append(index)
                        rewards.append(reward_value)
                        confidences.append(confidence)
                    gradient = self._group_gradient(weights, indices, rewards, baseline)
                    for position, component in enumerate(gradient):
                        gradient_total[position] += component
                    tie_counts["total_groups"] += 1
                    if len(set(rewards)) == 1:
                        tie_counts["all_equal_reward_groups"] += 1
                    if len(set(rewards)) < self.problem.group_size:
                        tie_counts["any_equal_reward_groups"] += 1
                    if len(set(confidences)) < self.problem.group_size:
                        tie_counts["confidence_tie_groups"] += 1
                sampled = {
                    action["action_id"]: gradient_total[position] / groups_per_step
                    for position, action in enumerate(self.problem.actions)
                }
                self._check_map(arm_id, f"mc[{step}].gradient_sampled", saved["gradient_sampled"], sampled)
                if saved["group_ties"] != tie_counts:
                    self.mismatches.append(f"{arm_id}:mc[{step}].group_ties:expected={tie_counts} got={saved['group_ties']}")
                next_weights, clipped = self._update(weights, sampled)
                expected_next = {
                    action["action_id"]: weight
                    for action, weight in zip(self.problem.actions, next_weights)
                }
                self._check_map(arm_id, f"mc[{step}].next_weights", saved["next_weights"], expected_next)
                if saved["clipped_actions"] != clipped:
                    self.mismatches.append(f"{arm_id}:mc[{step}].clipped_actions")
                weights = next_weights
            self.checked_mc_steps += 1

    def run(self) -> dict[str, Any]:
        initial_saved = self.saved.get("initial_policy", {})
        for action, weight in zip(self.problem.actions, self.problem.initial):
            self._check_rational(
                "study", f"initial_policy.{action['action_id']}", initial_saved.get(action["action_id"]), weight
            )
        arms_saved = self.saved.get("arms", [])
        if len(arms_saved) != len(self.problem.study["arms"]):
            self.mismatches.append("arms:length")
            return self._result()
        for raw_arm, arm_saved in zip(self.problem.study["arms"], arms_saved):
            arm = {
                "arm_id": raw_arm["arm_id"],
                "reward": raw_arm["reward"],
                "baseline": raw_arm["baseline"],
                "confidence_mode": raw_arm["confidence_mode"],
            }
            if arm_saved["arm"]["arm_id"] != arm["arm_id"]:
                self.mismatches.append(f"{arm['arm_id']}:arm_id_order")
                continue
            stats = self._action_statistics(arm["reward"])
            self._check_static(arm, arm_saved["static_optimum"], stats)
            self._check_exact_trace(arm, arm_saved, stats, arm_saved["static_optimum"])
            self._check_mc_trace(arm, arm_saved, stats, arm_saved["static_optimum"])
        recommendation = self.saved.get("recommendation", {})
        allowed = {
            "keep_original",
            "candidate_estimator",
            "candidate_reward",
            "both",
            "insufficient_evidence",
        }
        if recommendation.get("choice") not in allowed:
            self.mismatches.append("recommendation.choice")
        arm_ids = {raw["arm_id"] for raw in self.problem.study["arms"]}
        preferred = recommendation.get("preferred_arm")
        if preferred is not None and preferred not in arm_ids:
            self.mismatches.append("recommendation.preferred_arm")
        return self._result()

    def _result(self) -> dict[str, Any]:
        return {
            "status": "match" if not self.mismatches else "mismatch",
            "mismatches": self.mismatches,
            "checked_arms": len(self.problem.study["arms"]),
            "checked_exact_steps": self.checked_steps,
            "checked_static_optima": len(self.problem.study["arms"]),
            "checked_monte_carlo_steps": self.checked_mc_steps,
            "recommendation": {
                "choice": self.saved.get("recommendation", {}).get("choice"),
                "preferred_arm": self.saved.get("recommendation", {}).get("preferred_arm"),
            },
        }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Independently recompute exact policy-optimization quantities."
    )
    parser.add_argument("--input", required=True)
    parser.add_argument("--report", required=True)
    args = parser.parse_args(argv)
    declaration = json.loads(Path(args.input).read_text(encoding="utf-8"))
    report = json.loads(Path(args.report).read_text(encoding="utf-8"))
    result = PolicyOptimizationRecomputer(declaration, report).run()
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if result["status"] == "match" else 1


if __name__ == "__main__":
    raise SystemExit(main())
