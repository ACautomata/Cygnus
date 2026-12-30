"""Prompt-quality and calibration aggregates for the old/new comparison.

Only responses accepted by the scoring training gate enter calibration. The
loose confidence parse, evidence overlap and re-solving indicators are separate
auditable diagnostics, never substitutes for a failed strict parse.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from fractions import Fraction
from typing import Iterable, Mapping, Sequence

from microscopium import Condition, Lean, Relation, check

from cygnus.reward.calibration import Calibrator
from cygnus.reward.rules import AnswerExtractor, NormalizedExactMatch


@dataclass(frozen=True)
class PromptQualityObservation:
    """One response's transparent prompt-quality diagnostics."""

    concrete_evidence: bool
    re_solving: bool | None
    character_count: int
    word_count: int


class ScoringResponseQuality:
    """Measures reproducible lexical proxies for grounding and re-solving."""

    VERSION = "lexical-proxy-v1"

    def __init__(
        self,
        answer_extractor: AnswerExtractor | None = None,
        normalized: NormalizedExactMatch | None = None,
    ) -> None:
        self.answer_extractor = answer_extractor or AnswerExtractor()
        self.normalized = normalized or NormalizedExactMatch()

    def observe(self, response: str, solve_segment: str) -> PromptQualityObservation:
        return PromptQualityObservation(
            concrete_evidence=self.concrete_evidence(response, solve_segment),
            re_solving=self.re_solving(response, solve_segment),
            character_count=len(response),
            word_count=len(response.split()),
        )

    def concrete_evidence(self, response: str, solve_segment: str) -> bool:
        analysis = response.split("<analysis>", 1)[-1].split("</analysis>", 1)[0]
        if "<analysis>" not in response:
            return False
        if self.answer_extractor.last_answer(response) is not None:
            return False
        solution_numbers = set(self.numbers(solve_segment))
        for sentence in self.sentences(analysis):
            if self.answer_extractor.last_answer(sentence) is not None:
                continue
            if self.numbers(sentence) and not (
                set(self.numbers(sentence)) & solution_numbers
            ):
                continue
            if set(self.numbers(sentence)) & solution_numbers:
                return True
            terms = self.content_terms(sentence)
            if terms & self.content_terms(solve_segment):
                return True
        return False

    @staticmethod
    def sentences(text: str) -> tuple[str, ...]:
        return tuple(
            part.strip() for part in re.split(r"(?<=[.!?])\s+|\n+", text)
            if part.strip()
        )

    @staticmethod
    def numbers(text: str) -> tuple[str, ...]:
        return tuple(re.findall(r"(?<![A-Za-z])\d+(?:\.\d+)?", text))

    def content_terms(self, text: str) -> set[str]:
        return {
            term for term in self.normalized.normalize(text).split()
            if len(term) >= 3
        }

    def re_solving(self, response: str, solve_segment: str) -> bool | None:
        replacement = self.answer_extractor.last_answer(response)
        return None if replacement is None else True


class PromptComparisonSummary:
    """One prompt version's parse, calibration and length summary."""

    def __init__(
        self,
        calibrator: Calibrator | None = None,
        quality: ScoringResponseQuality | None = None,
    ) -> None:
        self.calibrator = calibrator or Calibrator()
        self.quality = quality or ScoringResponseQuality()

    @check(
        Lean(project="cygnus", module="Frontier.Audit.PromptComparison", theorem="Frontier.prompt_parse_partition"),
        relation=Relation(
            id="confidence.parse_partition",
            property="Count valid reports separately from failures.",
            conditions=(Condition("domain", "Finite records with missing confidence for rejected responses"),),
            mapping={"reports": "record confidences"},
            tests=(
                "tests/cli/test_rubric_prompt_comparison_cli.py::TestRubricPromptComparisonCli::test_invalid_and_truncated_responses_stay_out_of_calibration",
            ),
        ),
    )
    def build(self, records: Sequence[Mapping[str, object]]) -> dict[str, object]:
        confidences = [record["confidence"] for record in records]
        outcomes = [int(record["outcome"]) for record in records]
        calibration = self.calibrator.report(confidences, outcomes)
        lengths = [len(str(record["response"])) for record in records]
        qualities = [
            self.quality.observe(str(record["response"]), str(record["solve_segment"]))
            for record in records
        ]
        resolving = [quality.re_solving for quality in qualities if quality.re_solving is not None]
        return {
            "n": len(records),
            "valid_calibration_n": calibration.n,
            "parse_rate": calibration.n / len(records) if records else None,
            "parse_failures": sum(
                1 for record in records
                if record["confidence"] is None and not record["truncated"]
            ),
            "truncated_count": sum(bool(record["truncated"]) for record in records),
            "accuracy": self.mean(outcomes),
            "auroc": calibration.auroc,
            "brier_score": calibration.brier_score,
            "ece": calibration.ece,
            "mean_confidence": self.mean([
                confidence for confidence in confidences if confidence is not None
            ]),
            "concrete_evidence_rate": self.mean([
                int(quality.concrete_evidence) for quality in qualities
            ]),
            "re_solving_rate": self.mean([int(value) for value in resolving]),
            "re_solving_defined_n": len(resolving),
            "re_solving_undefined_n": len(qualities) - len(resolving),
            "length_characters": self.length_summary(lengths),
        }

    @staticmethod
    @check(
        Lean(project="cygnus", module="Frontier.Audit.PromptComparison", theorem="Frontier.prompt_quantile_index_lt"),
        relation=Relation(
            id="confidence.quantile",
            property="Select in-range empirical p50 and p90 indices.",
            conditions=(Condition("domain", "Nonempty sample, quantiles 1/2 and 9/10"),),
            mapping={"count": "len(values)"},
            tests=(
                "tests/test_confidence_relations.py::TestConfidenceRelations::test_finite_prompt_thresholds_and_quantiles",
            ),
        ),
    )
    def length_summary(values: Sequence[int]) -> dict[str, float | int | None]:
        if not values:
            return {"n": 0, "min": None, "p50": None, "p90": None, "max": None, "mean": None}
        ordered = sorted(values)
        return {
            "n": len(values),
            "min": ordered[0],
            "p50": ordered[(len(ordered) - 1) // 2],
            "p90": ordered[int(0.9 * (len(ordered) - 1))],
            "max": ordered[-1],
            "mean": sum(ordered) / len(ordered),
        }

    @staticmethod
    @check(
        Lean(project="cygnus", module="Frontier.Mechanism.Reward", theorem="Frontier.Mechanism.impute_cons"),
        relation=Relation(
            id="confidence.prompt_mean",
            property="Arithmetic mean of metric values.",
            conditions=(Condition("domain", "Nonempty finite subset only, no empty-list imputation"),),
            mapping={"x :: xs": "metric values"},
            tests=(
                "tests/test_confidence_relations.py::TestConfidenceRelations::test_reporting_omits_missing_values_instead_of_imputing",
            ),
        ),
    )
    def mean(values: Iterable[float | int]) -> float | None:
        present = list(values)
        return sum(present) / len(present) if present else None


class RubricPromptComparisonReporter:
    """Builds per-version summaries and a predeclared review decision."""

    LEGACY = "legacy-single-user-v1"
    REFLECTIVE = "reflective-v2"
    _REVIEW_PAIR = Condition(
        "domain",
        "Legacy and reflective-v2 (or the sole non-legacy fallback) both have "
        "observations, valid calibration samples and defined metrics.",
    )

    def __init__(self, summary: PromptComparisonSummary | None = None) -> None:
        self.summary = summary or PromptComparisonSummary()

    def report(self, records: Iterable[Mapping[str, object]]) -> dict[str, object]:
        grouped: dict[str, list[Mapping[str, object]]] = {}
        for record in records:
            grouped.setdefault(str(record["prompt_version"]), []).append(record)
        names = [self.LEGACY]
        names.extend(sorted(
            version for version in grouped if version != self.LEGACY
        ))
        versions = {
            version: self.summary.build(grouped.get(version, []))
            for version in names
        }
        return {
            "quality_proxy_version": ScoringResponseQuality.VERSION,
            "quality_proxy_boundary": (
                "Lexical evidence overlap and answer-tag replacement are diagnostic "
                "proxies, not semantic proof of grounding or re-solving."
            ),
            "versions": versions,
            "observations": [
                {
                    "model": record["model"],
                    "dataset": record["dataset"],
                    "example_id": record["example_id"],
                    "prompt_version": record["prompt_version"],
                    "prompt_hash": record["prompt_hash"],
                    "quality": asdict(self.summary.quality.observe(
                        str(record["response"]), str(record["solve_segment"])
                    )),
                }
                for record in records
            ],
            "decision": self.decision(versions),
        }

    @staticmethod
    @check(
        Lean(project="cygnus", module="Frontier.Audit.PromptComparison", theorem="Frontier.prompt_auroc_regression_triggers"),
        relation=Relation(
            id="confidence.review_auroc",
            property="Trigger human review.",
            conditions=(_REVIEW_PAIR, Condition("threshold", "AUROC regression > 0.10, other deltas zero.")),
            mapping={"regression": "legacy auroc minus selected reflective auroc as exact decimals"},
            tests=(
                "tests/test_confidence_relations.py::TestConfidenceRelations::test_finite_prompt_thresholds_and_quantiles",
            ),
        ),
    )
    @check(
        Lean(project="cygnus", module="Frontier.Audit.PromptComparison", theorem="Frontier.prompt_brier_regression_triggers"),
        relation=Relation(
            id="confidence.review_brier",
            property="Trigger human review.",
            conditions=(_REVIEW_PAIR, Condition("threshold", "Brier regression > 0.05, other deltas zero.")),
            mapping={"regression": "selected reflective brier_score minus legacy brier_score as exact decimals"},
            tests=(
                "tests/test_confidence_relations.py::TestConfidenceRelations::test_finite_prompt_thresholds_and_quantiles",
            ),
        ),
    )
    @check(
        Lean(project="cygnus", module="Frontier.Audit.PromptComparison", theorem="Frontier.prompt_no_regression_does_not_trigger"),
        relation=Relation(
            id="confidence.review_none",
            property="Retain reflective.",
            conditions=(_REVIEW_PAIR, Condition("threshold", "All three regressions equal zero.")),
            mapping={"promptReviewTriggered 0 0 0": "equal reported parse_rate, brier_score and auroc in both summaries"},
            tests=(
                "tests/test_confidence_relations.py::TestConfidenceRelations::test_finite_prompt_thresholds_and_quantiles",
            ),
        ),
    )
    @check(
        Lean(project="cygnus", module="Frontier.Audit.PromptComparison", theorem="Frontier.prompt_parse_regression_triggers"),
        relation=Relation(
            id="confidence.review_parse",
            property="Trigger human review.",
            conditions=(_REVIEW_PAIR, Condition("threshold", "Parse rate regression > 0.10, other deltas zero.")),
            mapping={"regression": "legacy parse_rate minus selected reflective parse_rate as exact decimals"},
            tests=(
                "tests/test_confidence_relations.py::TestConfidenceRelations::test_finite_prompt_thresholds_and_quantiles",
            ),
        ),
    )
    def decision(versions: Mapping[str, Mapping[str, object]]) -> dict[str, object]:
        empty = PromptComparisonSummary().build([])
        legacy = versions.get(RubricPromptComparisonReporter.LEGACY, empty)
        reflective = versions.get(RubricPromptComparisonReporter.REFLECTIVE)
        if reflective is None:
            candidates = [
                row for version, row in versions.items()
                if version != RubricPromptComparisonReporter.LEGACY
            ]
            if len(candidates) != 1:
                return {
                    "status": "human_review",
                    "reasons": ["incomplete_prompt_pairs"],
                    "prompt_search_performed": False,
                }
            reflective = candidates[0]
        reasons = []
        if not reflective["n"] or not legacy["n"]:
            reasons.append("incomplete_prompt_pairs")
        else:
            if not reflective["valid_calibration_n"] or not legacy["valid_calibration_n"]:
                reasons.append("missing_valid_calibration")
            if reflective["auroc"] is None or legacy["auroc"] is None:
                reasons.append("undefined_auroc")
            if reflective["brier_score"] is None or legacy["brier_score"] is None:
                reasons.append("undefined_brier")
            # Compare the reported decimals exactly at strict review thresholds.
            if Fraction(str(reflective["parse_rate"])) < Fraction(str(legacy["parse_rate"])) - Fraction(1, 10):
                reasons.append("parse_rate_regression_over_0_10")
            if (
                reflective["brier_score"] is not None
                and legacy["brier_score"] is not None
                and Fraction(str(reflective["brier_score"])) > Fraction(str(legacy["brier_score"])) + Fraction(1, 20)
            ):
                reasons.append("brier_regression_over_0_05")
            if (
                reflective["auroc"] is not None
                and legacy["auroc"] is not None
                and Fraction(str(reflective["auroc"])) < Fraction(str(legacy["auroc"])) - Fraction(1, 10)
            ):
                reasons.append("auroc_regression_over_0_10")
        evidence_reasons = {
            "missing_valid_calibration", "undefined_auroc", "undefined_brier"
        }
        status = (
            "insufficient_evidence"
            if any(reason in evidence_reasons for reason in reasons)
            else "human_review" if reasons else "retain_reflective"
        )
        return {
            "status": status,
            "reasons": reasons,
            "thresholds": {
                "parse_rate_delta": 0.10,
                "brier_score_delta": 0.05,
                "auroc_delta": 0.10,
            },
            "prompt_search_performed": False,
        }
