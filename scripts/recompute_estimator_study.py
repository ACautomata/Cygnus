"""Independent exact-rational recomputation of a T4 estimator study.

This verifier intentionally shares NO code with the audit package: it re-reads the
raw JSON declaration and recomputes the frozen group-gradient expectations,
second moments, weighted-baseline condition and Rao–Blackwell decomposition
straight from the definitions using ``fractions.Fraction``.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import random
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Sequence


@dataclass(frozen=True)
class FrozenAtom:
    segment: str
    score: Fraction
    weight: Fraction
    support: tuple[tuple[Fraction, Fraction], ...]


class EstimatorStudyRecomputer:
    """Recompute an estimator-study report from its raw declaration."""

    def __init__(self, claim: dict[str, Any], report: dict[str, Any], source: Path) -> None:
        self.claim = claim
        self.report = report
        self.source = source
        self.mismatches: list[str] = []
        self.checked_arms = 0
        self.checked_monte_carlo = 0
        self.deterministic_verifier_calls = 0
        self._outcome_cache: dict[str, int] = {}

    def reward(self, outcome: int, confidence: Fraction) -> Fraction:
        if not self.claim["reward"].get("format_valid", True):
            return Fraction(0)
        return (
            Fraction(1, 2)
            + Fraction(outcome, 2)
            + Fraction(1, 2) * (1 - (Fraction(outcome) - confidence) ** 2)
        )

    def outcome_law(self, segment: str) -> tuple[tuple[int, Fraction], ...]:
        environment = self.claim["environment"]
        if environment["kind"] == "deterministic_verifier":
            if segment not in self._outcome_cache:
                self._outcome_cache[segment] = int(
                    environment["verifier"]["mapping"][segment]
                )
                self.deterministic_verifier_calls += 1
            return ((self._outcome_cache[segment], Fraction(1)),)
        rate = Fraction(environment["conditional_laws"][segment]["p_cond"])
        if rate in (0, 1):
            return ((int(rate), Fraction(1)),)
        return ((1, rate), (0, 1 - rate))

    def atoms(self) -> tuple[FrozenAtom, ...]:
        result = []
        for raw in self.claim["estimator_study"]["policy_atoms"]:
            support = tuple(
                (Fraction(entry["value"]), Fraction(entry.get("weight", "1")))
                for entry in raw["confidence_law"]
            )
            result.append(
                FrozenAtom(
                    segment=raw["solve_segment"],
                    score=Fraction(raw["log_prob_score"]),
                    weight=Fraction(raw["weight"]),
                    support=support,
                )
            )
        return tuple(result)

    def target(self, atoms: tuple[FrozenAtom, ...]) -> Fraction:
        total = Fraction(0)
        for atom in atoms:
            expectation = Fraction(0)
            for outcome, outcome_weight in self.outcome_law(atom.segment):
                for confidence, confidence_weight in atom.support:
                    expectation += (
                        outcome_weight * confidence_weight * self.reward(outcome, confidence)
                    )
            total += atom.weight * atom.score * expectation
        return total

    def expand(self, atoms: tuple[FrozenAtom, ...], exact: bool):
        space = []
        for index, atom in enumerate(atoms):
            for outcome, outcome_weight in self.outcome_law(atom.segment):
                if exact:
                    space.append((atom.weight * outcome_weight, index, outcome, None))
                else:
                    for confidence, confidence_weight in atom.support:
                        space.append(
                            (
                                atom.weight * outcome_weight * confidence_weight,
                                index,
                                outcome,
                                confidence,
                            )
                        )
        return space

    def gradient(
        self,
        kind: str,
        draw,
        atoms: tuple[FrozenAtom, ...],
        weighting: dict[str, Any] | None = None,
    ) -> Fraction:
        size = len(draw)
        rewards = []
        for _, index, outcome, confidence in draw:
            atom = atoms[index]
            if confidence is None:
                rewards.append(
                    sum(
                        weight * self.reward(outcome, value)
                        for value, weight in atom.support
                    )
                )
            else:
                rewards.append(self.reward(outcome, confidence))
        total = sum(rewards, Fraction(0))
        if weighting is not None:
            weights = [self.weight_of(weighting, atoms[index], confidence) for _, index, _, confidence in draw]
            normaliser = sum(weights, Fraction(0))
        result = Fraction(0)
        for position, (_, index, _, _) in enumerate(draw):
            if weighting is not None:
                baseline = sum(
                    (w * r for w, r in zip(weights, rewards)), Fraction(0)
                ) / normaliser
            elif kind == "self_inclusive":
                baseline = total / size
            elif kind == "scale_compensated":
                baseline = Fraction(size, size - 1) * (total / size)
            elif kind == "leave_one_out":
                baseline = (total - rewards[position]) / (size - 1)
            else:
                raise ValueError(kind)
            result += (rewards[position] - baseline) * atoms[index].score / size
        return result

    @staticmethod
    def weight_of(weighting: dict[str, Any], atom: FrozenAtom, confidence: Fraction | None) -> Fraction:
        kind = weighting["kind"]
        if kind == "uniform":
            return Fraction(1)
        if kind == "segment":
            return Fraction(weighting["weights"][atom.segment])
        if kind == "confidence":
            return 1 + confidence
        raise ValueError(kind)

    def enumerate_arm(
        self,
        atoms: tuple[FrozenAtom, ...],
        kind: str,
        exact: bool,
        weighting: dict[str, Any] | None = None,
    ) -> tuple[Fraction, Fraction, int]:
        size = self.claim["estimator_study"]["group_size"]
        space = self.expand(atoms, exact)
        expectation = Fraction(0)
        second = Fraction(0)
        count = 0
        for draw in itertools.product(space, repeat=size):
            weight = Fraction(1)
            for item in draw:
                weight *= item[0]
            value = self.gradient(kind, draw, atoms, weighting)
            expectation += weight * value
            second += weight * value ** 2
            count += 1
        return expectation, second, count

    def run(self) -> dict[str, Any]:
        atoms = self.atoms()
        target = self.target(atoms)
        study = self.report["estimator_study"]
        if Fraction(study["target_gradient"]) != target:
            self.mismatches.append("target_gradient")
        digest = hashlib.sha256(self.source.read_bytes()).hexdigest()
        if digest != self.report["input_sha256"]:
            self.mismatches.append("input_sha256")

        arms = {arm["arm_id"]: arm for arm in study["arms"]}
        for arm_id, arm in arms.items():
            exact = arm_id.endswith("_exact_confidence")
            base_id = arm_id[: -len("_exact_confidence")] if exact else arm_id
            weighting = None
            kind = base_id
            if base_id.startswith("weighted_"):
                label = base_id[len("weighted_"):]
                weighting = next(
                    entry
                    for entry in self.claim["estimator_study"]["weighted_baselines"]
                    if entry.get("id", entry["kind"]) == label
                )
                kind = "weighted"
            expectation, second, count = self.enumerate_arm(atoms, kind, exact, weighting)
            variance = second - expectation ** 2
            self.checked_arms += 1
            if Fraction(arm["expected_gradient"]) != expectation:
                self.mismatches.append(f"{arm_id}:expected_gradient")
            if Fraction(arm["gradient_second_moment"]) != second:
                self.mismatches.append(f"{arm_id}:gradient_second_moment")
            if Fraction(arm["gradient_variance"]) != variance:
                self.mismatches.append(f"{arm_id}:gradient_variance")
            if Fraction(arm["bias"]) != expectation - target:
                self.mismatches.append(f"{arm_id}:bias")
            if arm["enumerated_groups"] != count:
                self.mismatches.append(f"{arm_id}:enumerated_groups")
            snr = arm["squared_signal_to_noise"]
            expected_snr = None if variance == 0 else expectation ** 2 / variance
            if (snr is None) != (expected_snr is None) or (
                snr is not None and Fraction(snr) != expected_snr
            ):
                self.mismatches.append(f"{arm_id}:squared_signal_to_noise")
            if exact:
                sampled_id = base_id
                sampled_variance = Fraction(arms[sampled_id]["gradient_variance"])
                conditional = sampled_variance - variance
                if Fraction(arm["conditional_variance"]) != conditional:
                    self.mismatches.append(f"{arm_id}:conditional_variance")
                share = None if sampled_variance == 0 else conditional / sampled_variance
                saved_share = arm["conditional_variance_share"]
                if (share is None) != (saved_share is None) or (
                    share is not None and Fraction(saved_share) != share
                ):
                    self.mismatches.append(f"{arm_id}:conditional_variance_share")
            if weighting is not None:
                self.check_weighted(atoms, arm_id, arm, weighting)

        self.check_monte_carlo(atoms, study)
        return {
            "status": "match" if not self.mismatches else "mismatch",
            "witness_id": self.claim["witness_id"],
            "input_sha256": digest,
            "checked_arms": self.checked_arms,
            "checked_monte_carlo": self.checked_monte_carlo,
            "target_gradient": str(target),
            "mismatches": self.mismatches,
        }

    def check_monte_carlo(
        self, atoms: tuple[FrozenAtom, ...], study: dict[str, Any]
    ) -> None:
        """Independent sampler for the shared-frozen-sample MC rows.

        Random variates are rounded to nine decimal places, matching the public
        sampling contract without importing the production estimator.
        """
        declaration = self.claim["estimator_study"]
        replicates = declaration.get("monte_carlo_replicates", 0)
        if not replicates:
            if study["monte_carlo"]:
                self.mismatches.append("monte_carlo:unexpected_rows")
            return
        seed = declaration.get("monte_carlo_seed", 20261216)
        exact_arms = {arm["arm_id"]: arm for arm in study["arms"]}
        for row in study["monte_carlo"]:
            arm_id = row["arm_id"]
            exact = arm_id.endswith("_exact_confidence")
            kind = arm_id[: -len("_exact_confidence")] if exact else arm_id
            rng = random.Random(seed)
            gradients = []
            outcome_replicates = 0
            for _ in range(replicates):
                draw = []
                for _ in range(declaration["group_size"]):
                    atom_index = self.draw_index(
                        [(atom.weight, i) for i, atom in enumerate(atoms)], rng
                    )
                    atom = atoms[atom_index]
                    law = self.outcome_law(atom.segment)
                    if len(law) == 1:
                        outcome = law[0][0]
                    else:
                        outcome_replicates += 1
                        uniform = Fraction(rng.random()).limit_denominator(10**9)
                        outcome = law[0][0] if uniform < law[0][1] else law[1][0]
                    confidence = self.draw_index([(w, v) for v, w in atom.support], rng)
                    draw.append((None, atom_index, outcome, None if exact else confidence))
                gradients.append(self.gradient(kind, draw, atoms))
            mean = sum(gradients, Fraction(0)) / replicates
            spread = sum((value - mean) ** 2 for value in gradients) / replicates
            variance = spread if exact else spread / replicates
            self.checked_monte_carlo += 1
            if Fraction(row["mean_gradient"]) != mean:
                self.mismatches.append(f"{arm_id}:monte_carlo_mean")
            if Fraction(row["variance_of_estimator"]) != variance:
                self.mismatches.append(f"{arm_id}:monte_carlo_variance")
            if row["replicates"] != replicates:
                self.mismatches.append(f"{arm_id}:monte_carlo_replicates")
            if row["rollout_draws"] != replicates * declaration["group_size"]:
                self.mismatches.append(f"{arm_id}:monte_carlo_rollout_draws")
            if row["stochastic_outcome_replicates"] != outcome_replicates:
                self.mismatches.append(f"{arm_id}:monte_carlo_outcome_replicates")
            if Fraction(row["exact_gradient_variance"]) != Fraction(
                exact_arms[arm_id]["gradient_variance"]
            ):
                self.mismatches.append(f"{arm_id}:monte_carlo_exact_variance")
        expected_calls = len(self._outcome_cache)
        if study["deterministic_verifier_calls"] != expected_calls:
            self.mismatches.append("deterministic_verifier_calls")

    @staticmethod
    def draw_index(support, rng: random.Random):
        threshold = Fraction(rng.random()).limit_denominator(10**9)
        cumulative = Fraction(0)
        for weight, value in support:
            cumulative += weight
            if threshold < cumulative:
                return value
        return support[-1][1]

    def check_weighted(
        self,
        atoms: tuple[FrozenAtom, ...],
        arm_id: str,
        arm: dict[str, Any],
        weighting: dict[str, Any],
    ) -> None:
        size = self.claim["estimator_study"]["group_size"]
        space = self.expand(atoms, False)
        cross = Fraction(0)
        for draw in itertools.product(space, repeat=size):
            weight = Fraction(1)
            for item in draw:
                weight *= item[0]
            rewards = [
                self.reward(outcome, confidence) for _, _, outcome, confidence in draw
            ]
            weights = [
                self.weight_of(weighting, atoms[index], confidence)
                for _, index, _, confidence in draw
            ]
            baseline = sum((w * r for w, r in zip(weights, rewards)), Fraction(0)) / sum(
                weights, Fraction(0)
            )
            mean_score = sum((atoms[index].score for _, index, _, _ in draw), Fraction(0)) / size
            cross += weight * baseline * mean_score
        saved = arm["weighted_diagnostics"]["E_baseline_times_mean_score"]
        if Fraction(saved) != cross:
            self.mismatches.append(f"{arm_id}:E_baseline_times_mean_score")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Independently recompute exact rational estimator-study quantities."
    )
    parser.add_argument("--input", required=True)
    parser.add_argument("--report", required=True)
    args = parser.parse_args(argv)

    input_path = Path(args.input)
    claim = json.loads(input_path.read_text(encoding="utf-8"))
    report = json.loads(Path(args.report).read_text(encoding="utf-8"))
    result = EstimatorStudyRecomputer(claim, report, input_path).run()
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if result["status"] == "match" else 1


if __name__ == "__main__":
    raise SystemExit(main())
