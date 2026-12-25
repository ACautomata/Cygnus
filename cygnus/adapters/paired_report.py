"""Loads and renders paired dual-path confidence evaluation reports."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping, Sequence

from cygnus.evaluation.formatting import metric_format


class PairedSummaryReport:
    """Loads a paired-confidence ``summary.json`` and renders Markdown."""

    REQUIRED_METADATA = ("models", "datasets", "request_paths", "generation")
    REQUIRED_REPORT = (
        "path_rows",
        "partition_averages",
        "paired_examples",
        "pairing",
        "bootstraps",
    )

    def __init__(self, payload: Mapping[str, object]) -> None:
        self.payload = payload

    @classmethod
    def load(cls, path: str | Path) -> "PairedSummaryReport":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        cls.validate(payload)
        return cls(payload)

    @staticmethod
    def validate(payload: object) -> None:
        if not isinstance(payload, Mapping):
            raise ValueError("paired summary must be a JSON object")
        metadata = payload.get("metadata")
        report = payload.get("report")
        if not isinstance(metadata, Mapping):
            raise ValueError("paired summary is missing a metadata object")
        if not isinstance(report, Mapping):
            raise ValueError("paired summary is missing a report object")
        for key in PairedSummaryReport.REQUIRED_METADATA:
            if key not in metadata:
                raise ValueError(
                    f"paired summary metadata is missing {key!r}"
                )
        for key in PairedSummaryReport.REQUIRED_REPORT:
            if key not in report:
                raise ValueError(f"paired summary report is missing {key!r}")

    def as_dict(self) -> dict[str, object]:
        return dict(self.payload)

    def render(self) -> str:
        lines = ["# Paired confidence evaluation report", ""]
        lines.extend(self._provenance_lines())
        lines.extend(self._path_rows_table())
        lines.extend(self._partition_table())
        lines.extend(self._pairing_lines())
        lines.extend(self._bootstrap_lines())
        lines.extend(self._paired_examples_table())
        return "\n".join(lines)

    def _provenance_lines(self) -> list[str]:
        metadata = self._metadata()
        lines = ["## Run provenance", ""]
        for model in self._sequence(metadata.get("models")):
            lines.append(
                f"- **{model.get('name')}**: checkpoint "
                f"`{model.get('model_id')}`, prompt "
                f"`{model.get('prompt_name')}`, confidence source "
                f"`{model.get('confidence_source')}`"
            )
        dataset_text = ", ".join(
            f"{dataset.get('name')} ({dataset.get('domain')})"
            for dataset in self._sequence(metadata.get("datasets"))
        )
        lines.append(f"- datasets: {dataset_text}")
        lines.append(
            "- request paths: "
            + ", ".join(
                str(path) for path in self._sequence(metadata.get("request_paths"))
            )
        )
        for entry in self._sequence(metadata.get("request_path_provenance")):
            version = entry.get("rubric_version")
            version_text = "n/a" if version is None else f"`{version}`"
            lines.append(
                f"  - `{entry.get('request_path')}`: rubric version "
                f"{version_text}, {entry.get('prompt_hash_count')} unique "
                "prompt hashes (full hashes in summary.json)"
            )
        generation = metadata.get("generation") or {}
        lines.append(
            f"- decoding: temperature={generation.get('temperature')}, "
            f"max_tokens={generation.get('max_tokens')}, "
            f"rubric_max_tokens={generation.get('rubric_max_tokens')}, "
            f"seed={generation.get('seed')}"
        )
        lines.append("")
        return lines

    def _path_rows_table(self) -> list[str]:
        lines = [
            "## Per-path calibration",
            "",
            "| Model | Request path | Dataset | Domain | n | "
            "Valid calibration n | Accuracy (%) | AUROC | Brier | ECE | "
            "Mean confidence | Parse failures | Truncated |",
            "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for row in self._sequence(self._report().get("path_rows")):
            lines.append(
                f"| {row.get('model')} | {row.get('request_path')} | "
                f"{row.get('dataset')} | {row.get('domain')} | "
                f"{row.get('n')} | {row.get('valid_calibration_n')} | "
                f"{metric_format.percent(row.get('accuracy'))} | "
                f"{metric_format.precise_metric(row.get('auroc'))} | "
                f"{metric_format.precise_metric(row.get('brier_score'))} | "
                f"{metric_format.precise_metric(row.get('ece'))} | "
                f"{metric_format.precise_metric(row.get('mean_confidence'))} | "
                f"{row.get('parse_failures')} | {row.get('truncated_count')} |"
            )
        lines.append("")
        return lines

    def _partition_table(self) -> list[str]:
        lines = [
            "## ID/OOD partition averages",
            "",
            "| Model | Request path | Partition | Datasets | Accuracy (%) | "
            "AUROC | Brier | ECE | Mean confidence |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|",
        ]
        for average in self._sequence(
            self._report().get("partition_averages")
        ):
            lines.append(
                f"| {average.get('model')} | {average.get('request_path')} | "
                f"{average.get('domain')} | {average.get('datasets')} | "
                f"{metric_format.percent(average.get('accuracy'))} | "
                f"{metric_format.precise_metric(average.get('auroc'))} | "
                f"{metric_format.precise_metric(average.get('brier_score'))} | "
                f"{metric_format.precise_metric(average.get('ece'))} | "
                f"{metric_format.precise_metric(average.get('mean_confidence'))} |"
            )
        lines.append("")
        return lines

    def _pairing_lines(self) -> list[str]:
        pairing = self._report().get("pairing") or {}
        return [
            "## Pairing",
            "",
            f"- total solves: {pairing.get('total_solves')}",
            f"- complete pairs: {pairing.get('complete_pairs')}",
            f"- missing training_prompt: {pairing.get('missing_training_prompt')}",
            f"- missing user_followup: {pairing.get('missing_user_followup')}",
            f"- missing both: {pairing.get('missing_both')}",
            "",
        ]

    def _bootstrap_lines(self) -> list[str]:
        lines = ["## Question-cluster paired bootstrap", ""]
        for bootstrap in self._sequence(self._report().get("bootstraps")):
            status = bootstrap.get("status")
            reason = bootstrap.get("reason")
            status_text = (
                f"{status} ({reason})" if reason is not None else str(status)
            )
            counts = bootstrap.get("effective_calibration_rollout_counts") or {}
            lines.extend(
                [
                    f"### {bootstrap.get('model')}",
                    "",
                    f"- status: {status_text}",
                    f"- seed: {bootstrap.get('seed')}, resample_count: "
                    f"{bootstrap.get('resample_count')}, confidence_level: "
                    f"{bootstrap.get('confidence_level')}",
                    f"- clusters: {bootstrap.get('effective_cluster_count')}, "
                    f"paired rollouts: {bootstrap.get('effective_rollout_count')}",
                    f"- missing training_prompt: "
                    f"{bootstrap.get('missing_training_prompt_count')}, "
                    f"missing user_followup: "
                    f"{bootstrap.get('missing_user_followup_count')}",
                    f"- effective calibration rollouts: training_prompt="
                    f"{counts.get('training_prompt')}, user_followup="
                    f"{counts.get('user_followup')}",
                    "",
                    "| Metric | Observed (user_followup - training_prompt) | "
                    "Lower | Upper | Defined | Undefined |",
                    "|---|---:|---:|---:|---:|---:|",
                ]
            )
            metrics = bootstrap.get("metrics") or {}
            for name in ("accuracy", "auroc", "brier", "ece"):
                metric = metrics.get(name) or {}
                lines.append(
                    f"| {name} | "
                    f"{metric_format.precise_metric(metric.get('observed'))} | "
                    f"{metric_format.precise_metric(metric.get('lower'))} | "
                    f"{metric_format.precise_metric(metric.get('upper'))} | "
                    f"{metric.get('defined_count')} | "
                    f"{metric.get('undefined_count')} |"
                )
            lines.append("")
        return lines

    def _paired_examples_table(self) -> list[str]:
        lines = [
            "## Per-example paired differences",
            "",
            "| Model | Dataset | Example | Outcome | Training confidence | "
            "Follow-up confidence | Delta confidence | Delta Brier | "
            "Missing paths |",
            "|---|---|---|---:|---:|---:|---:|---:|---|",
        ]
        for example in self._sequence(
            self._report().get("paired_examples")
        ):
            training = example.get("training_prompt") or {}
            followup = example.get("user_followup") or {}
            missing = ", ".join(
                str(path) for path in example.get("missing_paths") or []
            )
            lines.append(
                f"| {example.get('model')} | {example.get('dataset')} | "
                f"{example.get('example_id')} | {example.get('outcome')} | "
                f"{metric_format.precise_metric(training.get('confidence'))} | "
                f"{metric_format.precise_metric(followup.get('confidence'))} | "
                f"{metric_format.precise_metric(example.get('delta_confidence'))} | "
                f"{metric_format.precise_metric(example.get('delta_brier'))} | "
                f"{missing} |"
            )
        lines.append("")
        return lines

    def _metadata(self) -> Mapping[str, object]:
        return self.payload["metadata"]

    def _report(self) -> Mapping[str, object]:
        return self.payload["report"]

    @staticmethod
    def _sequence(value: object) -> Sequence[Mapping[str, object]]:
        if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
            return ()
        return [item for item in value if isinstance(item, Mapping)]
