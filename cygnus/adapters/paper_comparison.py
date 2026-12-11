"""Paper-reference loading and side-by-side evaluation report generation."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping


@dataclass(frozen=True)
class ComparisonMetrics:
    """The four metrics shared by paper and Cygnus result tables."""

    accuracy: float | None
    auroc: float | None
    brier_score: float | None
    ece: float | None

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> ComparisonMetrics:
        return cls(
            accuracy=cls.number(payload.get("accuracy")),
            auroc=cls.number(payload.get("auroc")),
            brier_score=cls.number(payload.get("brier_score")),
            ece=cls.number(payload.get("ece")),
        )

    @staticmethod
    def number(value: object) -> float | None:
        return None if value is None else float(value)


@dataclass(frozen=True)
class EvaluationSummaryRow:
    """One measured dataset row and its completed example count."""

    n: int
    metrics: ComparisonMetrics


@dataclass(frozen=True)
class EvaluationSummary:
    """A summary.json artifact viewed through the comparison seam."""

    rows: Mapping[str, EvaluationSummaryRow]
    averages: Mapping[str, ComparisonMetrics]

    @classmethod
    def load(cls, path: Path) -> EvaluationSummary:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        rows = {
            str(row["dataset"]): EvaluationSummaryRow(
                n=int(row["n"]),
                metrics=ComparisonMetrics.from_dict(row),
            )
            for row in payload["results"]
        }
        model_summaries = payload["summary"]["models"]
        if len(model_summaries) != 1:
            raise ValueError(
                f"{path}: comparison input must contain exactly one model"
            )
        summary = model_summaries[0]
        averages = {
            partition: ComparisonMetrics.from_dict(summary[key])
            for partition, key in (
                ("id", "id_average"),
                ("ood", "ood_average"),
            )
        }
        return cls(rows=rows, averages=averages)


@dataclass(frozen=True)
class ReferenceDataset:
    """The expected name, partition, and full size of one paper benchmark."""

    name: str
    domain: str
    n: int


@dataclass(frozen=True)
class ReferenceModel:
    """Published per-dataset and aggregate metrics for one checkpoint."""

    datasets: Mapping[str, ComparisonMetrics]
    averages: Mapping[str, ComparisonMetrics]


@dataclass(frozen=True)
class PaperReference:
    """Published numbers and expected dataset sizes for the comparison."""

    source: str
    datasets: tuple[ReferenceDataset, ...]
    models: Mapping[str, ReferenceModel]

    @classmethod
    def load(cls, path: Path) -> PaperReference:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        datasets = tuple(
            ReferenceDataset(
                name=str(dataset["name"]),
                domain=str(dataset["domain"]),
                n=int(dataset["n"]),
            )
            for dataset in payload["datasets"]
        )
        models = {
            str(model_name): ReferenceModel(
                datasets={
                    str(name): ComparisonMetrics.from_dict(metrics)
                    for name, metrics in model["datasets"].items()
                },
                averages={
                    "id": ComparisonMetrics.from_dict(model["id_average"]),
                    "ood": ComparisonMetrics.from_dict(model["ood_average"]),
                },
            )
            for model_name, model in payload["models"].items()
        }
        return cls(source=str(payload["source"]), datasets=datasets, models=models)


class PaperComparison:
    """Renders paper and Cygnus metrics in one deterministic Markdown table."""

    def __init__(self, reference: PaperReference) -> None:
        self.reference = reference

    def render(self, results: Mapping[str, EvaluationSummary]) -> str:
        self.validate_counts(results)
        lines = [
            "# Paper checkpoint evaluation comparison",
            "",
            f"Paper source: {self.reference.source}",
            "",
            (
                "| Model | Dataset | n | Paper Acc (%) | Cygnus Acc (%) | "
                "Paper AUROC | Cygnus AUROC | Paper Brier | Cygnus Brier | "
                "Paper ECE | Cygnus ECE |"
            ),
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for model_name, reference_model in self.reference.models.items():
            result = results[model_name]
            for dataset in self.reference.datasets:
                measured = result.rows[dataset.name]
                lines.append(
                    self.row(
                        model_name,
                        dataset.name,
                        str(measured.n),
                        reference_model.datasets[dataset.name],
                        measured.metrics,
                    )
                )
            for domain in ("id", "ood"):
                count = sum(
                    dataset.domain == domain
                    for dataset in self.reference.datasets
                )
                lines.append(
                    self.row(
                        model_name,
                        f"{domain.upper()} average ({count} datasets)",
                        "—",
                        reference_model.averages[domain],
                        result.averages[domain],
                    )
                )
        lines.append("")
        return "\n".join(lines)

    def validate_counts(self, results: Mapping[str, EvaluationSummary]) -> None:
        """Refuse to label smoke or partial artifacts as full paper results."""
        missing_models = sorted(set(self.reference.models) - set(results))
        if missing_models:
            raise ValueError(
                "comparison is missing model results: "
                + ", ".join(missing_models)
            )
        expected_datasets = {dataset.name for dataset in self.reference.datasets}
        for model_name in self.reference.models:
            result = results[model_name]
            missing = sorted(expected_datasets - set(result.rows))
            unexpected = sorted(set(result.rows) - expected_datasets)
            if missing or unexpected:
                details = []
                if missing:
                    details.append("missing datasets: " + ", ".join(missing))
                if unexpected:
                    details.append(
                        "unexpected datasets: " + ", ".join(unexpected)
                    )
                raise ValueError(f"{model_name}: " + "; ".join(details))
            for dataset in self.reference.datasets:
                measured = result.rows[dataset.name]
                if measured.n != dataset.n:
                    raise ValueError(
                        f"{model_name}: {dataset.name} full evaluation "
                        f"requires n={dataset.n}, found n={measured.n}; "
                        "refusing a smoke or partial result"
                    )

    def row(
        self,
        model: str,
        dataset: str,
        n: str,
        paper: ComparisonMetrics,
        measured: ComparisonMetrics,
    ) -> str:
        return (
            f"| {model} | {dataset} | {n} | "
            f"{self.paper_accuracy(paper.accuracy)} | "
            f"{self.measured_accuracy(measured.accuracy)} | "
            f"{self.paper_metric(paper.auroc)} | "
            f"{self.measured_metric(measured.auroc)} | "
            f"{self.paper_metric(paper.brier_score)} | "
            f"{self.measured_metric(measured.brier_score)} | "
            f"{self.paper_metric(paper.ece)} | "
            f"{self.measured_metric(measured.ece)} |"
        )

    def paper_accuracy(self, value: float | None) -> str:
        return "n/a" if value is None else f"{100 * value:.2f}"

    def measured_accuracy(self, value: float | None) -> str:
        return "n/a" if value is None else f"{100 * value:.2f}"

    def paper_metric(self, value: float | None) -> str:
        return "n/a" if value is None else f"{value:.2f}"

    def measured_metric(self, value: float | None) -> str:
        return "n/a" if value is None else f"{value:.4f}"
