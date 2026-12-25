"""Paper-reference loading and side-by-side evaluation report generation."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

from cygnus.evaluation.formatting import metric_format

RUBRIC_RLCR_MODEL = "rubric-rlcr"
METRIC_NAMES = ("accuracy", "auroc", "brier_score", "ece")
FAILURE_COUNT_NAMES = (
    "parse_failures",
    "reask_count",
    "judge_parse_failures",
)


@dataclass(frozen=True)
class ComparisonMetrics:
    """The four metrics shared by paper and Cygnus result tables."""

    accuracy: float | None
    auroc: float | None
    brier_score: float | None
    ece: float | None

    def value(self, metric: str) -> float | None:
        return getattr(self, metric)

    @classmethod
    def from_dict(
        cls, payload: Mapping[str, object], context: str = ""
    ) -> ComparisonMetrics:
        return cls(
            accuracy=cls.number(payload.get("accuracy"), context, "accuracy"),
            auroc=cls.number(payload.get("auroc"), context, "auroc"),
            brier_score=cls.number(
                payload.get("brier_score"), context, "brier_score"
            ),
            ece=cls.number(payload.get("ece"), context, "ece"),
        )

    @staticmethod
    def number(
        value: object, context: str = "", field: str = "metric"
    ) -> float | None:
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{context}: {field} must be a number or null")
        number = float(value)
        if not math.isfinite(number) or not 0.0 <= number <= 1.0:
            raise ValueError(
                f"{context}: {field} must be finite and within [0, 1]"
            )
        return number


@dataclass(frozen=True)
class EvaluationSummaryRow:
    """One measured dataset row and its audit counts."""

    model: str
    n: int
    metrics: ComparisonMetrics
    parse_failures: int
    reask_count: int
    judge_parse_failures: int

    def validate_size(self, dataset: ReferenceDataset, model_name: str) -> None:
        if self.n != dataset.n:
            raise ValueError(
                f"{model_name}: {dataset.name} full evaluation "
                f"requires n={dataset.n}, found n={self.n}; "
                "refusing a smoke or partial result"
            )

    @classmethod
    def from_dict(
        cls, payload: Mapping[str, object], context: str
    ) -> EvaluationSummaryRow:
        if not isinstance(payload, Mapping):
            raise ValueError(f"{context}: result row must be an object")
        n = cls.count(payload.get("n"), context, "n", minimum=1)
        counts = {
            name: cls.count(payload.get(name), context, name, minimum=0)
            for name in FAILURE_COUNT_NAMES
        }
        for name, count in counts.items():
            if count > n:
                raise ValueError(
                    f"{context}: {name}={count} exceeds n={n}"
                )
        return cls(
            model=cls.model_name(payload.get("model"), context),
            n=n,
            metrics=ComparisonMetrics.from_dict(payload, context),
            parse_failures=counts["parse_failures"],
            reask_count=counts["reask_count"],
            judge_parse_failures=counts["judge_parse_failures"],
        )

    @staticmethod
    def count(
        value: object, context: str, field: str, minimum: int
    ) -> int:
        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or value < minimum
        ):
            raise ValueError(
                f"{context}: {field} must be an integer >= {minimum}"
            )
        return value

    @staticmethod
    def model_name(value: object, context: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{context}: model must be a non-empty string")
        return value


@dataclass(frozen=True)
class EvaluationAverage:
    """Measured partition metrics and the number of datasets averaged."""

    datasets: int
    metrics: ComparisonMetrics

    def validate_rows(
        self, rows: list[EvaluationSummaryRow], expected_model: str, partition: str
    ) -> None:
        if self.datasets != len(rows) or not rows:
            raise ValueError(
                f"{expected_model}: {partition}_average expected "
                f"{len(rows)} datasets, found {self.datasets}"
            )
        for metric in METRIC_NAMES:
            present = [
                row.metrics.value(metric)
                for row in rows
                if row.metrics.value(metric) is not None
            ]
            expected = (
                sum(present) / len(present) if present else None
            )
            actual = self.metrics.value(metric)
            if expected is None or actual is None:
                if expected is not actual:
                    raise ValueError(
                        f"{expected_model}: {partition}_average "
                        f"{metric} does not match its dataset rows"
                    )
            elif abs(actual - expected) > 1e-6:
                raise ValueError(
                    f"{expected_model}: {partition}_average {metric} "
                    f"is {actual}, but dataset rows average to {expected}"
                )

    @classmethod
    def from_dict(
        cls, payload: object, context: str
    ) -> EvaluationAverage:
        if not isinstance(payload, Mapping):
            raise ValueError(f"{context}: partition average must be an object")
        datasets = EvaluationSummaryRow.count(
            payload.get("datasets"), context, "datasets", minimum=1
        )
        return cls(
            datasets=datasets,
            metrics=ComparisonMetrics.from_dict(payload, context),
        )


@dataclass(frozen=True)
class EvaluationSummary:
    """A summary.json artifact viewed through the comparison seam."""

    model: str
    rows: Mapping[str, EvaluationSummaryRow]
    averages: Mapping[str, EvaluationAverage]
    metadata: Mapping[str, object]
    source_path: Path | None = None
    source_sha256: str | None = None

    @classmethod
    def load(
        cls, path: Path, expected_model: str | None = None
    ) -> EvaluationSummary:
        source = Path(path)
        try:
            raw = source.read_bytes()
            payload = json.loads(raw.decode("utf-8"))
        except OSError as error:
            raise ValueError(
                f"{source}: cannot read summary: {error.strerror or error}"
            ) from error
        except json.JSONDecodeError as error:
            raise ValueError(
                f"{source}: invalid JSON at line {error.lineno} "
                f"column {error.colno}"
            ) from error
        context = f"{source}"
        if not isinstance(payload, Mapping):
            raise ValueError(f"{context}: summary must be a JSON object")

        metadata = payload.get("metadata")
        if not isinstance(metadata, Mapping):
            raise ValueError(f"{context}: missing metadata section")
        cls.validate_metadata(metadata, context, expected_model)

        raw_rows = payload.get("results")
        if not isinstance(raw_rows, list) or not raw_rows:
            raise ValueError(f"{context}: results must be a non-empty list")
        rows: dict[str, EvaluationSummaryRow] = {}
        for raw_row in raw_rows:
            row_context = (
                f"{context} ({raw_row.get('dataset')})"
                if isinstance(raw_row, Mapping) and raw_row.get("dataset")
                else context
            )
            row = EvaluationSummaryRow.from_dict(raw_row, row_context)
            if expected_model is not None and row.model != expected_model:
                raise ValueError(
                    f"{context}: row model {row.model!r} does not match "
                    f"--result label {expected_model!r}"
                )
            dataset_name = cls.dataset_name(raw_row, context)
            if dataset_name in rows:
                raise ValueError(
                    f"{context}: duplicate dataset row {dataset_name}"
                )
            rows[dataset_name] = row

        summary = payload.get("summary")
        if not isinstance(summary, Mapping):
            raise ValueError(f"{context}: missing summary section")
        model_summaries = summary.get("models")
        if (
            not isinstance(model_summaries, list)
            or len(model_summaries) != 1
            or not isinstance(model_summaries[0], Mapping)
        ):
            raise ValueError(
                f"{context}: comparison input must contain exactly one model"
            )
        entry = model_summaries[0]
        model = EvaluationSummaryRow.model_name(
            entry.get("model"), context
        )
        if expected_model is not None and model != expected_model:
            raise ValueError(
                f"{context}: summary model {model!r} does not match "
                f"--result label {expected_model!r}"
            )
        for row in rows.values():
            if row.model != model:
                raise ValueError(
                    f"{context}: row model {row.model!r} does not match "
                    f"summary model {model!r}"
                )
        averages = {
            partition: EvaluationAverage.from_dict(
                entry.get(key), f"{context}: {model} {key}"
            )
            for partition, key in (
                ("id", "id_average"),
                ("ood", "ood_average"),
            )
        }
        return cls(
            model=model,
            rows=rows,
            averages=averages,
            metadata=metadata,
            source_path=source,
            source_sha256=hashlib.sha256(raw).hexdigest(),
        )

    @classmethod
    def validate_metadata(
        cls,
        metadata: Mapping[str, object],
        context: str,
        expected_model: str | None,
    ) -> None:
        models = metadata.get("models")
        if (
            not isinstance(models, list)
            or len(models) != 1
            or not isinstance(models[0], Mapping)
        ):
            raise ValueError(
                f"{context}: metadata must describe exactly one model"
            )
        metadata_model = models[0].get("name")
        if not isinstance(metadata_model, str) or not metadata_model:
            raise ValueError(f"{context}: metadata model name is missing")
        if expected_model is not None and metadata_model != expected_model:
            raise ValueError(
                f"{context}: metadata model {metadata_model!r} does not "
                f"match --result label {expected_model!r}"
            )
        datasets = metadata.get("datasets")
        if not isinstance(datasets, list) or not datasets:
            raise ValueError(f"{context}: metadata datasets are missing")
        for dataset in datasets:
            if not isinstance(dataset, Mapping):
                raise ValueError(f"{context}: metadata dataset is invalid")
            if dataset.get("limit") is not None:
                raise ValueError(
                    f"{context}: dataset {dataset.get('name')!r} has "
                    f"limit={dataset.get('limit')!r}; refusing a limited run"
                )

    @staticmethod
    def dataset_name(row: object, context: str) -> str:
        name = row.get("dataset") if isinstance(row, Mapping) else None
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"{context}: dataset must be a non-empty string")
        return name

    def validate_integrity(self, expected_model: str) -> None:
        """Cross-check stored averages against the measured dataset rows."""
        metadata_datasets = {
            str(entry["name"])
            for entry in self.metadata["datasets"]
        }
        if metadata_datasets != set(self.rows):
            raise ValueError(
                f"{expected_model}: metadata datasets do not match "
                "result rows"
            )
        for partition in ("id", "ood"):
            average = self.averages[partition]
            if average is None:
                raise ValueError(
                    f"{expected_model}: {partition}_average is null"
                )
            rows = [
                row for name, row in self.rows.items()
                if self.metadata_domain(name) == partition
            ]
            average.validate_rows(rows, expected_model, partition)

    def metadata_domain(self, dataset_name: str) -> str | None:
        for entry in self.metadata["datasets"]:
            if str(entry["name"]) == dataset_name:
                domain = entry.get("domain")
                return str(domain) if domain is not None else None
        return None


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

    def validate_models(self, results: Mapping[str, EvaluationSummary]) -> None:
        required_models = set(self.models) - {RUBRIC_RLCR_MODEL}
        allowed_models = set(self.models) | {RUBRIC_RLCR_MODEL}
        unknown = sorted(set(results) - allowed_models)
        if unknown:
            raise ValueError(
                "unknown model results (expected "
                f"{', '.join(sorted(allowed_models))}): "
                + ", ".join(unknown)
            )
        missing_models = sorted(required_models - set(results))
        if missing_models:
            raise ValueError(
                "comparison is missing model results: "
                + ", ".join(missing_models)
            )

    @classmethod
    def load(cls, path: Path) -> PaperReference:
        source = Path(path)
        try:
            raw = source.read_bytes()
            payload = json.loads(raw.decode("utf-8"))
        except OSError as error:
            raise ValueError(
                f"{source}: cannot read reference: {error.strerror or error}"
            ) from error
        except json.JSONDecodeError as error:
            raise ValueError(
                f"{source}: invalid JSON at line {error.lineno} "
                f"column {error.colno}"
            ) from error
        if not isinstance(payload, Mapping):
            raise ValueError(f"{source}: reference must be a JSON object")
        raw_datasets = payload.get("datasets")
        if not isinstance(raw_datasets, list) or not raw_datasets:
            raise ValueError(f"{source}: reference datasets are missing")
        datasets = tuple(
            ReferenceDataset(
                name=str(dataset["name"]),
                domain=str(dataset["domain"]),
                n=EvaluationSummaryRow.count(
                    dataset.get("n"), f"{source}", "n", minimum=1
                ),
            )
            for dataset in raw_datasets
        )
        names = [dataset.name for dataset in datasets]
        if len(set(names)) != len(names):
            raise ValueError(f"{source}: duplicate reference dataset")
        for dataset in datasets:
            if dataset.domain not in {"id", "ood"}:
                raise ValueError(
                    f"{source}: unknown domain {dataset.domain!r}"
                )
        raw_models = payload.get("models")
        if not isinstance(raw_models, Mapping) or not raw_models:
            raise ValueError(f"{source}: reference models are missing")
        models = {}
        for model_name, model in raw_models.items():
            context = f"{source}: {model_name}"
            model_datasets = {
                str(name): ComparisonMetrics.from_dict(metrics, context)
                for name, metrics in model["datasets"].items()
            }
            if set(model_datasets) != set(names):
                raise ValueError(
                    f"{context}: reference datasets do not match protocol"
                )
            averages = {
                "id": ComparisonMetrics.from_dict(
                    model["id_average"], f"{context} id_average"
                ),
                "ood": ComparisonMetrics.from_dict(
                    model["ood_average"], f"{context} ood_average"
                ),
            }
            for partition in ("id", "ood"):
                partition_datasets = [
                    dataset for dataset in datasets
                    if dataset.domain == partition
                ]
                for metric in METRIC_NAMES:
                    present = [
                        getattr(model_datasets[dataset.name], metric)
                        for dataset in partition_datasets
                        if getattr(model_datasets[dataset.name], metric)
                        is not None
                    ]
                    expected = (
                        sum(present) / len(present) if present else None
                    )
                    actual = getattr(averages[partition], metric)
                    if expected is not None and (
                        actual is None
                        or not (expected - 0.01 <= actual <= expected + 0.01)
                    ):
                        raise ValueError(
                            f"{context}: {partition}_average {metric} "
                            "does not match the reference dataset rows"
                        )
            models[str(model_name)] = ReferenceModel(
                datasets=model_datasets,
                averages=averages,
            )
        return cls(
            source=str(payload["source"]),
            datasets=datasets,
            models=models,
        )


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
            self.provenance(results),
            self.metrics_table(results),
            "",
            "## Per-dataset failure counts",
            "",
            "| Model | Dataset | n | Parse failures | Reasks | Judge parse failures |",
            "|---|---|---:|---:|---:|---:|",
        ]
        for model_name, result in results.items():
            for dataset in self.reference.datasets:
                measured = result.rows[dataset.name]
                lines.append(
                    f"| {model_name} | {dataset.name} | {measured.n} | "
                    f"{measured.parse_failures} | {measured.reask_count} | "
                    f"{measured.judge_parse_failures} |"
                )
        lines.append("")
        return "\n".join(lines)

    def provenance(
        self, results: Mapping[str, EvaluationSummary]
    ) -> str:
        """Render run provenance carried by each summary's metadata."""
        lines = ["## Run provenance", ""]
        for model_name, result in results.items():
            metadata = result.metadata
            models = metadata["models"]
            model_entry = models[0]
            model_id = model_entry.get("model_id", "n/a")
            confidence_source = model_entry.get("confidence_source", "n/a")
            lines.append(
                f"- **{model_name}**: checkpoint `{model_id}`, "
                f"confidence source `{confidence_source}`"
            )
            if "training_run_name" in metadata:
                lines.append(
                    f"  - training run `{metadata['training_run_name']}`, "
                    f"checkpoint step {metadata.get('checkpoint_step', 'n/a')}"
                )
            generation = metadata.get("generation") or {}
            judge = metadata.get("judge") or {}
            if generation or judge:
                lines.append(
                    f"  - generation: temperature={generation.get('temperature')}, "
                    f"max_tokens={generation.get('max_tokens')}, "
                    f"seed={generation.get('seed')}"
                )
                if judge:
                    lines.append(
                        f"  - judge: `{judge.get('model_id')}`, "
                        f"temperature={judge.get('temperature')}, "
                        f"max_tokens={judge.get('max_tokens')}"
                    )
            if "base_urls" in metadata or "base_url" in metadata:
                urls = metadata.get("base_urls") or metadata.get("base_url")
                rendered_urls = (
                    ", ".join(str(url) for url in urls)
                    if isinstance(urls, list)
                    else str(urls)
                )
                lines.append(f"  - policy endpoints: `{rendered_urls}`")
            if metadata.get("judge_base_url"):
                lines.append(
                    f"  - judge endpoint: `{metadata['judge_base_url']}` "
                    f"(served as `{metadata.get('judge_served_model')}`)"
                )
        lines.append("")
        return "\n".join(lines)

    def metrics_table(
        self, results: Mapping[str, EvaluationSummary]
    ) -> str:
        lines = [
            "| Model | Dataset | n | Paper Acc (%) | Cygnus Acc (%) | "
            "Paper AUROC | Cygnus AUROC | Paper Brier | Cygnus Brier | "
            "Paper ECE | Cygnus ECE |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for model_name, result in results.items():
            reference_model = self.reference.models.get(model_name)
            for dataset in self.reference.datasets:
                measured = result.rows[dataset.name]
                paper = (
                    reference_model.datasets[dataset.name]
                    if reference_model is not None
                    else None
                )
                lines.append(
                    self.row(
                        model_name,
                        dataset.name,
                        str(measured.n),
                        paper,
                        measured.metrics,
                    )
                )
            for domain in ("id", "ood"):
                count = sum(
                    dataset.domain == domain
                    for dataset in self.reference.datasets
                )
                paper_average = (
                    reference_model.averages[domain]
                    if reference_model is not None
                    else None
                )
                lines.append(
                    self.row(
                        model_name,
                        f"{domain.upper()} average ({count} datasets)",
                        "—",
                        paper_average,
                        result.averages[domain].metrics,
                    )
                )
        return "\n".join(lines)

    def validate_counts(self, results: Mapping[str, EvaluationSummary]) -> None:
        """Refuse partial, mislabeled, or unknown artifacts."""
        self.reference.validate_models(results)
        expected_datasets = {dataset.name for dataset in self.reference.datasets}
        for model_name, result in results.items():
            if result.model != model_name:
                raise ValueError(
                    f"{model_name}: summary model {result.model!r} "
                    "does not match the --result label"
                )
            result.validate_integrity(model_name)
            for entry in result.metadata["datasets"]:
                expected_dataset = next(
                    (
                        dataset for dataset in self.reference.datasets
                        if dataset.name == str(entry["name"])
                    ),
                    None,
                )
                if expected_dataset is not None and entry.get("domain") != expected_dataset.domain:
                    raise ValueError(
                        f"{model_name}: dataset {expected_dataset.name} has "
                        f"domain {entry.get('domain')!r}, expected "
                        f"{expected_dataset.domain!r}"
                    )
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
                measured.validate_size(dataset, model_name)
            for domain in ("id", "ood"):
                count = sum(
                    dataset.domain == domain
                    for dataset in self.reference.datasets
                )
                found = result.averages[domain].datasets
                if found != count:
                    raise ValueError(
                        f"{model_name}: {domain}_average expected {count} "
                        f"datasets, found {found}"
                    )

    def row(
        self,
        model: str,
        dataset: str,
        n: str,
        paper: ComparisonMetrics | None,
        measured: ComparisonMetrics,
    ) -> str:
        return (
            f"| {model} | {dataset} | {n} | "
            f"{metric_format.percent(paper.accuracy if paper else None)} | "
            f"{metric_format.percent(measured.accuracy)} | "
            f"{metric_format.metric(paper.auroc if paper else None)} | "
            f"{metric_format.precise_metric(measured.auroc)} | "
            f"{metric_format.metric(paper.brier_score if paper else None)} | "
            f"{metric_format.precise_metric(measured.brier_score)} | "
            f"{metric_format.metric(paper.ece if paper else None)} | "
            f"{metric_format.precise_metric(measured.ece)} |"
        )
