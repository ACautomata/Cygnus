"""Compose saved #27/#28 analyses with question-cluster paired bootstrap.

The composer is the public library API for #29. It reads only saved health
artifacts. No generator, reward path, training process, GPU, or remote service
is involved. Original health and upstream labels remain separate in both the
full and train-overlap-deduplicated views.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from cygnus.adapters.health_audit import HealthAuditReader
from cygnus.adapters.health_comparison import HealthUpstreamComparison
from cygnus.adapters.health_confidence import HealthConfidenceAnalysis
from cygnus.health.bootstrap import (
    BootstrapConfig,
    ClusterPairedBootstrapReport,
    HealthBootstrapRollout,
    QuestionClusterPairedBootstrap,
)
from cygnus.health.comparison import SavedConfidenceReadout, confidence_for_view
from cygnus.health.evidence import CheckpointEvidenceView


@dataclass(frozen=True)
class HistoricalAurocCriterion:
    """Immutable historical facts, not retrospective per-sample estimates."""

    criterion: str = "AUROC >= 0.6"
    run_name: str = "rubric-rlcr-t10"
    scope: str = "historical T10 context only; unrelated to the analyzed run"
    status: str = "historical facts preserved, not recomputed"
    facts: tuple[dict[str, object], ...] = (
        {"step": 0, "auroc": 0.5497600, "meets_criterion": False},
        {"step": 10, "auroc": 0.5893516, "meets_criterion": False},
    )


@dataclass(frozen=True)
class CheckpointEvidence:
    """One checkpoint's saved original/upstream and confidence analyses."""

    step: int
    record_count: int
    comparison: dict[str, object]
    confidence: dict[str, object]


@dataclass(frozen=True)
class HealthEvidenceReport:
    """Complete paired evidence or an explicit insufficient-evidence result."""

    schema_version: int
    status: str
    analysis: str
    before: CheckpointEvidence | None
    after: CheckpointEvidence | None
    paired_outcomes: dict[str, object] | None
    views: dict[str, dict[str, object]] | None
    bootstrap: dict[str, dict[str, dict[str, object]]] | None
    configuration: dict[str, object]
    provenance: dict[str, object]
    historical_auroc_criterion: HistoricalAurocCriterion
    unavailable_analyses: tuple[str, ...] = ()

    def as_row(self) -> dict[str, object]:
        """Return a stable JSON-compatible row without hiding null results."""
        return {
            "schema_version": self.schema_version,
            "status": self.status,
            "analysis": self.analysis,
            "before": asdict(self.before) if self.before else None,
            "after": asdict(self.after) if self.after else None,
            "paired_outcomes": self.paired_outcomes,
            "views": self.views,
            "bootstrap": self.bootstrap,
            "configuration": self.configuration,
            "provenance": self.provenance,
            "historical_auroc_criterion": asdict(self.historical_auroc_criterion),
            "unavailable_analyses": list(self.unavailable_analyses),
        }


class InputProvenance:
    """Small non-secret local artifact description with no absolute paths."""

    def describe(
        self,
        before: str | Path | None,
        after: str | Path | None,
        history: str | Path | None,
        train: str | Path | None,
    ) -> dict[str, object]:
        rows = {}
        for name, path in (
            ("before_audit", before),
            ("after_audit", after),
            ("history_aggregate", history),
            ("train_questions", train),
        ):
            if path is None:
                rows[name] = None
                continue
            artifact = Path(path)
            rows[name] = {
                "name": artifact.name,
                "exists": artifact.is_file(),
                "size_bytes": artifact.stat().st_size if artifact.is_file() else 0,
            }
        rows["external_access"] = False
        rows["response_regenerated"] = False
        return rows


class SavedRunConfiguration:
    """Select non-secret slice/decoding facts from saved run summaries."""

    def read(self, audit_path: str | Path, audits) -> dict[str, object]:
        path = Path(audit_path).with_name("health_summary.json")
        summary = {}
        if path.is_file():
            with path.open(encoding="utf-8") as handle:
                saved = json.load(handle)
            if isinstance(saved, dict):
                summary = {
                    name: {
                        key: value
                        for key, value in saved[name].items()
                        if key != "path"
                    }
                    for name in ("slice", "decoding")
                    if isinstance(saved.get(name), dict)
                }
        return {
            **summary,
            "run_names": sorted({record.run_name for record in audits}),
            "attempt_ids": sorted({record.attempt_id for record in audits}),
            "source_revisions": sorted({record.source_revision for record in audits}),
            "slice_indexes": sorted({record.slice_index for record in audits}),
            "question_hashes": sorted({record.question_hash for record in audits}),
        }


class HealthEvidenceComposer:
    """Compose full and deduplicated evidence for two saved checkpoints."""

    def __init__(
        self,
        comparison: HealthUpstreamComparison | None = None,
        confidence: HealthConfidenceAnalysis | None = None,
        bootstrap: QuestionClusterPairedBootstrap | None = None,
    ) -> None:
        self.comparison = comparison or HealthUpstreamComparison()
        self.confidence = confidence or HealthConfidenceAnalysis()
        self.bootstrap = bootstrap or QuestionClusterPairedBootstrap()

    def compose(
        self,
        before_audits,
        after_audits,
        train_questions: Iterable[str],
        before_path: str | Path,
        after_path: str | Path,
        before_step: int,
        after_step: int,
        config: BootstrapConfig,
        provenance: dict[str, object],
        before_attempt_id: str | None = None,
        after_attempt_id: str | None = None,
        selection: Mapping[str, Mapping[str, object]] | None = None,
    ) -> HealthEvidenceReport:
        before_comparison = self.comparison.compare(
            before_path, before_step, train_questions, before_attempt_id
        )
        after_comparison = self.comparison.compare(
            after_path, after_step, train_questions, after_attempt_id
        )
        before_confidence = self.confidence.analyze(before_audits).as_row()
        after_confidence = self.confidence.analyze(after_audits).as_row()
        saved = SavedRunConfiguration()
        before_view = CheckpointEvidenceView.create(before_audits, before_comparison)
        after_view = CheckpointEvidenceView.create(after_audits, after_comparison)
        subsets = {
            view: (
                tuple(
                    record
                    for record, _ in before_view.labeled(
                        deduplicated=view == "deduplicated"
                    )
                ),
                tuple(
                    record
                    for record, _ in after_view.labeled(
                        deduplicated=view == "deduplicated"
                    )
                ),
            )
            for view in ("full", "deduplicated")
        }
        bootstrap = {}
        views = {}
        for view, (before, after) in subsets.items():
            paired = self.confidence.compare(before, after).as_row()
            views[view] = {"paired_outcomes": paired}
            bootstrap[view] = {}
            for protocol in ("train", "upstream"):
                bootstrap[view][protocol] = {}
                for confidence_view in ("group_imputed", "parse_failure_zero"):
                    try:
                        result = self._bootstrap_view(
                            before_view,
                            after_view,
                            view == "deduplicated",
                            protocol,
                            confidence_view,
                            config,
                        ).as_row()
                    except ValueError as error:
                        if "insufficient paired evidence" not in str(error):
                            raise
                        result = {
                            "status": "insufficient_paired_evidence",
                            "confidence_view": confidence_view,
                            "cluster_key": "question_hash",
                            "pair_key": "(question_hash, rollout_index)",
                            "seed": config.seed,
                            "resample_count": config.resample_count,
                            "confidence_level": config.confidence_level,
                            "effective_rollout_count": 0,
                            "metrics": None,
                            "reason": str(error),
                        }
                    bootstrap[view][protocol][confidence_view] = result
        selection = dict(selection or {})
        complete_attempts = all(
            not item.get("mode") == "explicit" or item.get("complete_aggregate")
            for item in selection.values()
        )
        return HealthEvidenceReport(
            schema_version=1,
            status="complete" if complete_attempts else "incomplete_attempt_evidence",
            analysis="question_cluster_paired_bootstrap",
            before=CheckpointEvidence(
                before_step,
                len(before_audits),
                before_comparison.as_row(),
                before_confidence,
            ),
            after=CheckpointEvidence(
                after_step,
                len(after_audits),
                after_comparison.as_row(),
                after_confidence,
            ),
            paired_outcomes=views["full"]["paired_outcomes"],
            views=views,
            bootstrap=bootstrap,
            configuration={
                "before_step": before_step,
                "after_step": after_step,
                "before_saved": saved.read(before_path, before_audits),
                "after_saved": saved.read(after_path, after_audits),
                "selection": selection,
                "bootstrap": asdict(config),
                "deduplication": "question_hash_excludes_train_overlap",
                "undefined_policy": "excluded_from_percentiles_counted_separately",
            },
            provenance=provenance,
            historical_auroc_criterion=HistoricalAurocCriterion(),
        )

    def _bootstrap_view(
        self,
        before_comparison,
        after_comparison,
        deduplicated,
        protocol,
        confidence_view,
        config,
    ) -> ClusterPairedBootstrapReport:
        def convert(view):
            return [
                HealthBootstrapRollout(
                    audit.question_hash,
                    audit.rollout_index,
                    getattr(label, f"outcome_{protocol}"),
                    confidence_for_view(
                        SavedConfidenceReadout(audit, audit.confidence_scored),
                        confidence_view,
                    ),
                )
                for audit, label in view.labeled(deduplicated=deduplicated)
            ]

        return self.bootstrap.compare(
            convert(before_comparison),
            convert(after_comparison),
            config,
            confidence_view,
        )


class HistoricalAggregateReader:
    """Read aggregate rows solely to classify their evidential limits."""

    def read(self, path: str | Path) -> tuple[Mapping[str, Any], ...]:
        rows = []
        with Path(path).open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(f"{path}:{line_number}: {error}") from error
                if not isinstance(row, dict):
                    raise TypeError(f"{path}:{line_number}: expected JSON object")
                rows.append(row)
        return tuple(rows)


class HealthEvidenceReportService:
    """Public library boundary for complete or aggregate-only reports."""

    def __init__(
        self,
        composer: HealthEvidenceComposer | None = None,
        history: HistoricalAggregateReader | None = None,
        provenance: InputProvenance | None = None,
    ) -> None:
        self.composer = composer or HealthEvidenceComposer()
        self.history = history or HistoricalAggregateReader()
        self.provenance = provenance or InputProvenance()

    def build(
        self,
        *,
        before_audit: str | Path | None = None,
        after_audit: str | Path | None = None,
        before_step: int = 0,
        after_step: int = 10,
        train_questions: Iterable[str] = (),
        train_questions_path: str | Path | None = None,
        history_aggregate: str | Path | None = None,
        before_attempt_id: str | None = None,
        after_attempt_id: str | None = None,
        config: BootstrapConfig | None = None,
    ) -> HealthEvidenceReport:
        config = config or BootstrapConfig()
        provenance = self.provenance.describe(
            before_audit, after_audit, history_aggregate, train_questions_path
        )
        if before_audit is None and after_audit is None:
            aggregate = (
                self.history.read(history_aggregate)
                if history_aggregate is not None
                else ()
            )
            return HealthEvidenceReport(
                schema_version=1,
                status="insufficient_evidence",
                analysis="aggregate_only_no_per_sample_analysis",
                before=None,
                after=None,
                paired_outcomes=None,
                views=None,
                bootstrap=None,
                configuration={
                    "aggregate_row_count": len(aggregate),
                    "bootstrap": asdict(config),
                    "interval_fallback": "not_permitted",
                },
                provenance=provenance,
                historical_auroc_criterion=HistoricalAurocCriterion(),
                unavailable_analyses=(
                    "per_sample",
                    "confidence_distributions",
                    "ties",
                    "paired",
                    "question_cluster_bootstrap",
                    "length_format_parse_finish_buckets",
                ),
            )
        if before_audit is None or after_audit is None:
            raise ValueError("both before and after saved audit paths are required")
        before_reader = HealthAuditReader(before_audit)
        after_reader = HealthAuditReader(after_audit)
        before_audits = before_reader.select_attempt(
            before_step, before_attempt_id
        )
        after_audits = after_reader.select_attempt(
            after_step, after_attempt_id
        )
        if not before_audits or not after_audits:
            raise ValueError("insufficient per-sample evidence at both checkpoints")
        selection = {}
        if before_attempt_id is not None:
            selection["before"] = before_reader.attempt_selection_status(
                before_step, before_attempt_id, len(before_audits)
            )
        if after_attempt_id is not None:
            selection["after"] = after_reader.attempt_selection_status(
                after_step, after_attempt_id, len(after_audits)
            )
        return self.composer.compose(
            before_audits,
            after_audits,
            tuple(train_questions),
            before_audit,
            after_audit,
            before_step,
            after_step,
            config,
            provenance,
            before_attempt_id,
            after_attempt_id,
            selection,
        )


class HealthEvidenceTextRenderer:
    """Readable local report over the same JSON-compatible evidence row."""

    def render(self, report: HealthEvidenceReport) -> str:
        row = report.as_row()
        lines = [
            "Health evidence report",
            f"status: {row['status']}",
            f"analysis: {row['analysis']}",
            "Historical AUROC criterion (historical facts, not recomputed):",
        ]
        lines.extend(
            f"  step {fact['step']} AUROC={fact['auroc']:.7f}; "
            f"meets {row['historical_auroc_criterion']['criterion']}: "
            f"{fact['meets_criterion']}"
            for fact in row["historical_auroc_criterion"]["facts"]
        )
        if report.status == "insufficient_evidence":
            lines.append(
                "insufficient_evidence: aggregate-only data cannot produce "
                "per-sample, ties, paired, distribution, or cluster intervals."
            )
            lines.append("No independent-rollout interval fallback was used.")
            return "\n".join(lines) + "\n"
        if report.status != "complete":
            lines.append(
                "warning: an explicitly selected attempt has no complete "
                "aggregate; results cover saved rows only."
            )
        lines.extend(
            [
                f"before: step {row['configuration']['before_step']}",
                f"after: step {row['configuration']['after_step']}",
                "Question-cluster paired bootstrap",
                "  cluster: question_hash; pair: (question_hash, rollout_index)",
                "  difference: after - before",
            ]
        )
        for view in ("full", "deduplicated"):
            for protocol in ("train", "upstream"):
                for confidence_view in ("group_imputed", "parse_failure_zero"):
                    result = row["bootstrap"][view][protocol][confidence_view]
                    if result["status"] == "insufficient_paired_evidence":
                        lines.append(
                            f"{view} / {protocol} / {confidence_view}: "
                            "insufficient paired evidence"
                        )
                        continue
                    lines.extend(
                        [
                            f"{view} / {protocol} / {confidence_view}",
                            f"  effective clusters: {result['effective_cluster_count']}",
                            f"  effective paired rollouts: {result['effective_rollout_count']}",
                            f"  missing before: {result['missing_before_count']}",
                            f"  missing after: {result['missing_after_count']}",
                        ]
                    )
                    for metric, values in result["metrics"].items():
                        lines.append(
                            f"  {metric}: observed={self._number(values['observed'])} "
                            f"interval=[{self._number(values['lower'])}, "
                            f"{self._number(values['upper'])}] "
                            f"defined={values['defined_count']} "
                            f"undefined={values['undefined_count']}"
                        )
        counts = row["paired_outcomes"]["counts"]
        lines.append(
            "Full train-label paired outcomes: "
            f"gained={counts['gained']}, lost={counts['lost']}, "
            f"unchanged={counts['unchanged']}, missing={counts['missing']}"
        )
        for side in ("before", "after"):
            checkpoint = row[side]
            ranking = checkpoint["confidence"]["response_level"]
            reask = checkpoint["confidence"]["reask_comparison"]
            flips = checkpoint["comparison"]["full"]["label_flips"]
            lines.extend(
                [
                    (
                        f"{side} confidence distributions: "
                        f"correct={checkpoint['confidence']['distributions']['correct']['rollout_count']}, "
                        f"incorrect={checkpoint['confidence']['distributions']['incorrect']['rollout_count']}"
                    ),
                    (
                        f"{side} cross-outcome tied pairs: "
                        f"{ranking['cross_outcome_tied_pair_count']} / "
                        f"{ranking['cross_outcome_pair_count']}"
                    ),
                    (
                        f"{side} reask: count={reask['reasked_count']}, "
                        f"confidence changed={reask['confidence_changed_count']}"
                    ),
                    (
                        f"{side} train/upstream label flips: total={flips['total']}, "
                        f"train-to-upstream={flips['train_to_upstream']}, "
                        f"upstream-to-train={flips['upstream_to_train']}"
                    ),
                ]
            )
        for kind in ("gained", "lost"):
            for side in ("before", "after"):
                buckets = row["paired_outcomes"]["decompositions"][kind][side]
                lines.append(
                    f"{kind} / {side} format={buckets['format']}; "
                    f"parse={buckets['parse']}; solve_length_bucket="
                    f"{buckets['solve_length_bucket']}; "
                    f"solve_finish_reason={buckets['solve_finish_reason']}; "
                    f"scoring_finish_reason={buckets['scoring_finish_reason']}"
                )
        return "\n".join(lines) + "\n"

    def _number(self, value: float | None) -> str:
        return "undefined" if value is None else f"{value:.7f}"
