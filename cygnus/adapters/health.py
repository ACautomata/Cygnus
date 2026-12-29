"""Scorer health records on a fixed holdout slice during rubric-rlcr training.

The module has three parts:

- A fixed slice loaded from JSONL. The slice content and order come from a
  committed build script; the data file lives on the server persistent disk.
- A pure report builder that turns reward diagnostics into the health metrics.
  This is seam A and runs without verl, vLLM, or a GPU.
- A training hook: a proxy around verl's ``AgentLoopManagerTQ`` that runs the
  health check at step 0 and every ``interval`` steps. The proxy only reads
  the step metadata and never changes the training batch.

The health check reuses the T5 scoring flow: the same rubric, the same
``ScoringSegmentRunner``, and the same kernel ``RewardEntry`` imputation.
"""

from __future__ import annotations

import asyncio
import hashlib
import importlib
import inspect
import json
import logging
import os
import time
import uuid
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from microscopium import Condition, Lean, Relation, check

from cygnus.adapters.health_audit import (
    HealthAuditFactory,
    HealthAuditRecorder,
    HealthAuditSink,
    HealthAuditWriter,
    HealthRolloutAudit,
)
from cygnus.adapters.reward_entry import (
    RecordedReplayPolicy,
    RewardEntryFactory,
)
from cygnus.adapters.rubric_agent_loop import (
    RolloutServerGenerator,
    TokenizerChatTemplate,
)
from cygnus.adapters.scoring_segment import (
    ChatTokenizer,
    ScoringSegmentConfig,
    ScoringSegmentRunner,
    TextGenerator,
)
from cygnus.reward.calibration import CalibrationReport, Calibrator
from cygnus.reward.model import (
    ConfidenceSource,
    ParseStatus,
    RolloutRecord,
)
from cygnus.reward.parse import ConfidenceParser
from cygnus.reward.recorded import RecordedBatchScoring, RolloutScoreRecording

LOGGER = logging.getLogger("cygnus.health")


@dataclass(frozen=True)
class HealthConfig:
    """The switch and parameters of the scorer health record."""

    enabled: bool
    slice_path: str
    output_dir: str
    interval: int = 10
    slice_size: int = 500
    rollouts_per_question: int = 4
    concurrency: int = 64
    solve_max_tokens: int = 1024
    scoring_max_tokens: int = 2048
    reask_max_tokens: int = 20
    temperature: float = 0.7
    seed: int = 43
    run_name: str = "unknown"
    source_revision: str = "unknown"
    attempt_id: str = "legacy-unidentified"


class HealthConfigReader:
    """Reads the health switch and parameters from environment variables."""

    def read(self, environ: Mapping[str, str]) -> HealthConfig:
        """Build a config; the check is enabled unless explicitly disabled."""
        return HealthConfig(
            enabled=self._enabled(environ.get("CYGNUS_HEALTH_ENABLED", "1")),
            slice_path=str(environ.get("CYGNUS_HEALTH_SLICE_PATH", "")),
            output_dir=str(environ.get("CYGNUS_HEALTH_OUTPUT_DIR", "")),
            interval=self._positive(environ, "CYGNUS_HEALTH_INTERVAL", 10),
            slice_size=self._positive(environ, "CYGNUS_HEALTH_SLICE_SIZE", 500),
            rollouts_per_question=self._positive(
                environ, "CYGNUS_HEALTH_ROLLOUTS_PER_QUESTION", 4
            ),
            concurrency=self._positive(environ, "CYGNUS_HEALTH_CONCURRENCY", 64),
            solve_max_tokens=self._positive(
                environ, "CYGNUS_HEALTH_SOLVE_MAX_TOKENS", 1024
            ),
            scoring_max_tokens=self._positive(
                environ, "CYGNUS_HEALTH_SCORING_MAX_TOKENS", 2048
            ),
            reask_max_tokens=self._positive(
                environ, "CYGNUS_HEALTH_REASK_MAX_TOKENS", 20
            ),
            temperature=self._temperature(environ),
            seed=int(environ.get("CYGNUS_HEALTH_SEED", "43")),
            run_name=str(
                environ.get("CYGNUS_RUN_NAME")
                or environ.get("RUN_NAME")
                or Path(str(environ.get("CYGNUS_HEALTH_OUTPUT_DIR", ""))).name
                or "unknown"
            ),
            source_revision=str(
                environ.get("CYGNUS_SOURCE_REVISION")
                or environ.get("SOURCE_REVISION")
                or environ.get("GIT_COMMIT")
                or "unknown"
            ),
            attempt_id=str(
                environ.get("CYGNUS_HEALTH_ATTEMPT_ID")
                or environ.get("CYGNUS_ATTEMPT_ID")
                or uuid.uuid4().hex
            ),
        )

    def _enabled(self, raw: str) -> bool:
        return str(raw).strip().lower() not in {
            "0",
            "false",
            "no",
            "off",
        }

    def _positive(self, environ: Mapping[str, str], name: str, default: int) -> int:
        value = int(environ.get(name, str(default)))
        if value <= 0:
            raise ValueError(f"{name} must be positive, got {value}")
        return value

    def _temperature(self, environ: Mapping[str, str]) -> float:
        value = float(environ.get("CYGNUS_HEALTH_TEMPERATURE", "0.7"))
        if value < 0.0:
            raise ValueError("CYGNUS_HEALTH_TEMPERATURE must be non-negative")
        return value


@dataclass(frozen=True)
class HealthSliceEntry:
    """One fixed question of the health slice, in source order."""

    slice_index: int
    source_index: int
    question: str
    gold_answer: str
    prompt: tuple[dict[str, str], ...]
    prompt_name: str = "gen"

    def messages(self) -> list[dict[str, str]]:
        """Return a mutable copy of the solve conversation."""
        return [dict(message) for message in self.prompt]

    def as_row(self) -> dict[str, object]:
        """Return the JSONL representation."""
        return {
            "slice_index": self.slice_index,
            "source_index": self.source_index,
            "question": self.question,
            "gold_answer": self.gold_answer,
            "prompt_name": self.prompt_name,
            "prompt": [dict(message) for message in self.prompt],
        }


class HealthSliceBuilder:
    """Selects the fixed first-N rows of a parquet-shaped source."""

    def build(
        self, rows: Sequence[Mapping[str, Any]], size: int
    ) -> list[HealthSliceEntry]:
        """Keep source order; the same source always gives the same slice."""
        if size <= 0:
            raise ValueError("slice size must be positive")
        selected = list(rows)[:size]
        if len(selected) < size:
            raise ValueError(f"source has {len(selected)} rows, slice needs {size}")
        return [self._entry(index, row) for index, row in enumerate(selected)]

    def _entry(self, slice_index: int, row: Mapping[str, Any]) -> HealthSliceEntry:
        extra_info = row.get("extra_info") or {}
        reward_model = row.get("reward_model") or {}
        if not isinstance(extra_info, Mapping):
            raise ValueError("extra_info must be a mapping")
        if not isinstance(reward_model, Mapping):
            raise ValueError("reward_model must be a mapping")
        question = str(extra_info.get("question") or "").strip()
        gold_answer = str(reward_model.get("ground_truth") or "").strip()
        if not question or not gold_answer:
            raise ValueError(f"row {slice_index} is missing question or ground truth")
        prompt = tuple(
            {
                "role": str(message.get("role", "")),
                "content": str(message.get("content", "")),
            }
            for message in row.get("prompt") or ()
        )
        if not prompt:
            raise ValueError(f"row {slice_index} has an empty prompt")
        return HealthSliceEntry(
            slice_index=slice_index,
            source_index=int(extra_info.get("index", slice_index)),
            question=question,
            gold_answer=gold_answer,
            prompt=prompt,
        )


class HealthSliceWriter:
    """Writes a slice as JSONL and optional build metadata as JSON."""

    def write(self, entries: Sequence[HealthSliceEntry], path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as handle:
            for entry in entries:
                handle.write(json.dumps(entry.as_row(), ensure_ascii=False) + "\n")

    def write_metadata(self, path: Path, metadata: Mapping[str, object]) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as handle:
            json.dump(dict(metadata), handle, ensure_ascii=False, indent=2)
            handle.write("\n")


class HealthSliceLoader:
    """Loads the fixed slice from JSONL and rejects a short slice."""

    def load(self, path: Path, size: int) -> list[HealthSliceEntry]:
        """Read the first ``size`` entries in file order."""
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"health slice not found: {path}")
        rows = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if len(rows) < size:
            raise ValueError(f"health slice {path} has {len(rows)} rows, needs {size}")
        return [self._entry(row) for row in rows[:size]]

    def signature(self, entries: Sequence[HealthSliceEntry]) -> str:
        """Hash the selected content so runs can prove they used one slice."""
        payload = json.dumps(
            [entry.as_row() for entry in entries],
            ensure_ascii=False,
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _entry(self, row: Mapping[str, Any]) -> HealthSliceEntry:
        prompt = tuple(
            {
                "role": str(message.get("role", "")),
                "content": str(message.get("content", "")),
            }
            for message in row.get("prompt") or ()
        )
        if not prompt:
            raise ValueError("health slice row has an empty prompt")
        return HealthSliceEntry(
            slice_index=int(row["slice_index"]),
            source_index=int(row["source_index"]),
            question=str(row["question"]),
            gold_answer=str(row["gold_answer"]),
            prompt=prompt,
            prompt_name=str(row.get("prompt_name", "gen")),
        )


@dataclass(frozen=True)
class HealthObservation:
    """One rollout's diagnostic fields plus its solve length."""

    group_id: str
    rollout_id: str
    format: int
    outcome: int
    confidence: float | None
    parse_status: ParseStatus
    brier_term: float
    reward: float
    answer_length_tokens: int


@dataclass(frozen=True)
class HealthReport:
    """The scorer health metrics of one check."""

    n: int
    groups: int
    auroc: float | None
    brier_score: float | None
    ece: float | None
    accuracy: float | None
    correct_count: int
    incorrect_count: int
    correct_confidence_mean: float | None
    incorrect_confidence_mean: float | None
    correct_minus_incorrect_reward_gap_mean: float | None
    mixed_group_count: int
    zero_reward_variance_group_count: int
    zero_reward_variance_group_fraction: float | None
    empty_group_count: int
    answer_length_tokens_mean: float | None
    format_mean: float | None
    outcome_mean: float | None
    brier_term_mean: float | None
    reward_mean: float | None
    parse_failure_rate_before: float | None
    parse_failure_rate_after: float | None

    def as_metrics(self) -> dict[str, object]:
        """Return flat ``health/``-prefixed metrics for the metrics JSONL."""
        return {
            "health/n": self.n,
            "health/groups": self.groups,
            "health/auroc": self.auroc,
            "health/brier_score": self.brier_score,
            "health/ece": self.ece,
            "health/accuracy": self.accuracy,
            "health/correct_count": self.correct_count,
            "health/incorrect_count": self.incorrect_count,
            "health/correct_confidence_mean": self.correct_confidence_mean,
            "health/incorrect_confidence_mean": self.incorrect_confidence_mean,
            "health/correct_minus_incorrect_reward_gap_mean": (
                self.correct_minus_incorrect_reward_gap_mean
            ),
            "health/mixed_group_count": self.mixed_group_count,
            "health/zero_reward_variance_group_count": (
                self.zero_reward_variance_group_count
            ),
            "health/zero_reward_variance_group_fraction": (
                self.zero_reward_variance_group_fraction
            ),
            "health/empty_group_count": self.empty_group_count,
            "health/answer_length_tokens_mean": self.answer_length_tokens_mean,
            "health/format_mean": self.format_mean,
            "health/outcome_mean": self.outcome_mean,
            "health/brier_term_mean": self.brier_term_mean,
            "health/reward_mean": self.reward_mean,
            "health/parse_failure_rate_before": self.parse_failure_rate_before,
            "health/parse_failure_rate_after": self.parse_failure_rate_after,
        }


class HealthReportBuilder:
    """Aggregates health observations into the seam A report."""

    def __init__(self) -> None:
        self.calibrator = Calibrator()

    def build(
        self,
        observations: Sequence[HealthObservation],
        group_count: int,
    ) -> HealthReport:
        """Compute every health metric, including empty and one-sided groups."""
        rows = list(observations)
        groups = self._groups(rows)
        calibration = self._calibration(rows)
        correct = [row for row in rows if row.outcome == 1]
        incorrect = [row for row in rows if row.outcome == 0]
        gaps = [
            gap
            for gap in (self._gap(group) for group in groups.values())
            if gap is not None
        ]
        zero_variance = sum(self._zero_variance(group) for group in groups.values())
        before, after = self._parse_failure_rates(rows)
        return HealthReport(
            n=len(rows),
            groups=len(groups),
            auroc=calibration.auroc,
            brier_score=calibration.brier_score,
            ece=calibration.ece,
            accuracy=self._mean([float(row.outcome) for row in rows]),
            correct_count=len(correct),
            incorrect_count=len(incorrect),
            correct_confidence_mean=self._confidence_mean(correct),
            incorrect_confidence_mean=self._confidence_mean(incorrect),
            correct_minus_incorrect_reward_gap_mean=self._mean(gaps),
            mixed_group_count=len(gaps),
            zero_reward_variance_group_count=zero_variance,
            zero_reward_variance_group_fraction=(
                zero_variance / len(groups) if groups else None
            ),
            empty_group_count=max(0, int(group_count) - len(groups)),
            answer_length_tokens_mean=self._mean(
                [float(row.answer_length_tokens) for row in rows]
            ),
            format_mean=self._mean([float(row.format) for row in rows]),
            outcome_mean=self._mean([float(row.outcome) for row in rows]),
            brier_term_mean=self._mean([float(row.brier_term) for row in rows]),
            reward_mean=self._mean([float(row.reward) for row in rows]),
            parse_failure_rate_before=before,
            parse_failure_rate_after=after,
        )

    def _groups(
        self, rows: Sequence[HealthObservation]
    ) -> dict[str, list[HealthObservation]]:
        groups: dict[str, list[HealthObservation]] = {}
        for row in rows:
            groups.setdefault(row.group_id, []).append(row)
        return groups

    def _calibration(self, rows: Sequence[HealthObservation]) -> CalibrationReport:
        return self.calibrator.report(
            [row.confidence for row in rows],
            [row.outcome for row in rows],
        )

    @check(
        Lean(project="cygnus", module="Frontier.Mechanism.Reward", theorem="Frontier.Mechanism.impute_cons"),
        relation=Relation(
            id="confidence.health_mean",
            property="Arithmetic mean of present confidences per outcome.",
            conditions=(Condition("domain", "Nonempty finite subset only, no empty-list imputation"),),
            mapping={"x :: xs": "present confidences per outcome"},
            tests=(
                "tests/adapters/test_health.py::TestHealth::test_report_matches_worked_example_with_auroc_ties_and_ece_bins",
            ),
        ),
    )
    def _confidence_mean(self, rows: Sequence[HealthObservation]) -> float | None:
        return self._mean(
            [float(row.confidence) for row in rows if row.confidence is not None]
        )

    def _gap(self, group: Sequence[HealthObservation]) -> float | None:
        correct = [row.reward for row in group if row.outcome == 1]
        incorrect = [row.reward for row in group if row.outcome == 0]
        if not correct or not incorrect:
            return None
        return self._mean(correct) - self._mean(incorrect)

    def _zero_variance(self, group: Sequence[HealthObservation]) -> int:
        rewards = [row.reward for row in group]
        return int(bool(rewards) and max(rewards) == min(rewards))

    def _parse_failure_rates(
        self, rows: Sequence[HealthObservation]
    ) -> tuple[float | None, float | None]:
        scoring = [
            row for row in rows if row.parse_status is not ParseStatus.NOT_APPLICABLE
        ]
        if not scoring:
            return None, None
        before = sum(
            row.parse_status in {ParseStatus.REASKED_SUCCESS, ParseStatus.IMPUTED}
            for row in scoring
        )
        after = sum(
            row.parse_status in {ParseStatus.IMPUTED, ParseStatus.FAILED}
            for row in scoring
        )
        return before / len(scoring), after / len(scoring)

    def _mean(self, values: Sequence[float]) -> float | None:
        return sum(values) / len(values) if values else None


class HealthSchedule:
    """Maps the trainer's 1-based step to the health check step."""

    def __init__(self, interval: int) -> None:
        self.interval = max(1, int(interval))
        self.completed: set[int] = set()

    def health_step(self, training_step: int) -> int | None:
        """Return the health step to run once, or None."""
        if training_step < 1:
            return None
        if (training_step - 1) % self.interval != 0:
            return None
        step = training_step - 1
        if step in self.completed:
            return None
        self.completed.add(step)
        return step


class HealthMetricsWriter:
    """Appends health metrics next to the training metrics and keeps a JSON summary."""

    METRICS_FILE = "health_metrics.jsonl"
    SUMMARY_FILE = "health_summary.json"
    TRAINING_METRICS_FILE = "metrics.jsonl"

    def __init__(
        self,
        output_dir: Path,
        config: HealthConfig,
        slice_signature: str,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.config = config
        self.slice_signature = str(slice_signature)
        self.records: list[dict[str, object]] = []

    def write(
        self,
        step: int,
        report: HealthReport,
        timing: Mapping[str, float],
        audit_errors: Sequence[Mapping[str, str]] = (),
    ) -> None:
        """Write one step-keyed metrics line and refresh the JSON summary."""
        data = report.as_metrics()
        if audit_errors:
            data["health/audit_error"] = json.dumps(
                list(audit_errors), ensure_ascii=False, sort_keys=True
            )
            data["health/audit_error_count"] = len(audit_errors)
        for key, value in timing.items():
            data[key if key.startswith("health/") else f"health/{key}"] = float(value)
        record = {"step": int(step), "attempt_id": self.config.attempt_id, "data": data}
        self.output_dir.mkdir(parents=True, exist_ok=True)
        with (self.output_dir / self.METRICS_FILE).open(
            "a", encoding="utf-8"
        ) as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        self.records.append(record)
        with (self.output_dir / self.SUMMARY_FILE).open(
            "w", encoding="utf-8"
        ) as handle:
            json.dump(self._summary(), handle, ensure_ascii=False, indent=2)
            handle.write("\n")

    def write_error(self, step: int, error: BaseException) -> None:
        """Record a failed check so the run still has a step-keyed audit row."""
        data = {
            "health/error": f"{type(error).__name__}: {error}",
            "health/n": 0,
        }
        record = {"step": int(step), "attempt_id": self.config.attempt_id, "data": data}
        self.output_dir.mkdir(parents=True, exist_ok=True)
        with (self.output_dir / self.METRICS_FILE).open(
            "a", encoding="utf-8"
        ) as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        self.records.append(record)
        with (self.output_dir / self.SUMMARY_FILE).open(
            "w", encoding="utf-8"
        ) as handle:
            json.dump(self._summary(), handle, ensure_ascii=False, indent=2)
            handle.write("\n")

    def _summary(self) -> dict[str, object]:
        return {
            "slice": {
                "path": self.config.slice_path,
                "signature": self.slice_signature,
                "size": self.config.slice_size,
                "rollouts_per_question": self.config.rollouts_per_question,
                "prompt_name": "gen",
            },
            "schedule": {
                "interval": self.config.interval,
                "steps": [int(item["step"]) for item in self.records],
            },
            "decoding": {
                "temperature": self.config.temperature,
                "solve_max_tokens": self.config.solve_max_tokens,
                "scoring_max_tokens": self.config.scoring_max_tokens,
                "reask_max_tokens": self.config.reask_max_tokens,
                "seed": self.config.seed,
            },
            "metrics_file": self.METRICS_FILE,
            "training_metrics_file": self.TRAINING_METRICS_FILE,
            "checks": list(self.records),
        }


class HealthAwaitableRunner:
    """Resolve an awaitable from sync code, including a running-loop caller."""

    def resolve(self, value: Any) -> Any:
        """Return a plain result for a value that may be awaitable."""
        if not inspect.isawaitable(value):
            return value
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(value)
        with ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(asyncio.run, value).result()


@dataclass(frozen=True)
class HealthRolloutResult:
    """One generated and scored health rollout."""

    record: RolloutRecord
    recording: RolloutScoreRecording
    answer_length_tokens: int
    solve_generate_s: float
    scoring_generate_s: float
    error: str | None
    solve_finish_reason: str | None = None
    solve_weight_step: int | None = None
    scoring: Any = None
    error_type: str | None = None
    error_stage: str | None = None


@dataclass(frozen=True)
class HealthCheckRecord:
    """The report, timing, and per-rollout evidence of one health check."""

    step: int
    report: HealthReport
    timing: dict[str, float]
    rollouts: tuple[HealthRolloutAudit, ...] = ()
    audit_errors: tuple[dict[str, str], ...] = ()


@dataclass(frozen=True)
class HealthAuditOutput:
    factory: HealthAuditFactory
    writer: HealthAuditSink | None


class HealthCheckRunner:
    """Generate solve segments and score them with the T5 scoring flow."""

    def __init__(
        self,
        config: HealthConfig,
        entries: Sequence[HealthSliceEntry],
        template: ChatTokenizer,
        generator: TextGenerator,
        scoring_runner: ScoringSegmentRunner,
        report_builder: HealthReportBuilder | None = None,
        audit_factory: HealthAuditFactory | None = None,
        audit_writer: HealthAuditSink | None = None,
        clock: Any = time.perf_counter,
    ) -> None:
        self.config = config
        self.entries = list(entries)
        self.template = template
        self.generator = generator
        self.scoring_runner = scoring_runner
        self.report_builder = report_builder or HealthReportBuilder()
        self.audit_output = HealthAuditOutput(
            audit_factory or HealthAuditFactory(), audit_writer
        )
        self.clock = clock
        self.audit_errors: list[dict[str, str]] = []
        self.audit_context: ContextVar[HealthAuditRecorder | None] = ContextVar(
            f"health_audit_{id(self)}", default=None
        )

    async def run(self, step: int) -> HealthCheckRecord:
        """Run every rollout of the slice, one check per group of rollouts."""
        self.audit_errors = []
        self.audit_context.set(
            HealthAuditRecorder(
                step=step,
                entries=self.entries,
                rollouts_per_question=self.config.rollouts_per_question,
                run_name=self.config.run_name,
                source_revision=self.config.source_revision,
                attempt_id=self.config.attempt_id,
                sink=self.audit_output.writer,
                factory=self.audit_output.factory,
            )
            if self.audit_output.writer is not None
            else None
        )
        start = self.clock()
        semaphore = asyncio.Semaphore(self.config.concurrency)
        jobs = [
            self._rollout(entry, rollout_index, semaphore)
            for entry in self.entries
            for rollout_index in range(self.config.rollouts_per_question)
        ]
        results = await asyncio.gather(*jobs)
        offset = 0
        indexed_results = []
        for entry in self.entries:
            for rollout_index in range(self.config.rollouts_per_question):
                indexed_results.append((entry, rollout_index, results[offset]))
                offset += 1
        return self._record(step, indexed_results, start)

    async def _rollout(
        self,
        entry: HealthSliceEntry,
        rollout_index: int,
        semaphore: asyncio.Semaphore,
    ) -> HealthRolloutResult:
        async with semaphore:
            prompt_ids = self.template.tokenize(entry.messages())
            generation_start = self.clock()
            try:
                generation = await self.generator.generate(
                    prompt_ids, self._sampling_params(entry, rollout_index)
                )
            except Exception as error:
                failed = self._failed(
                    entry,
                    rollout_index,
                    generation_start,
                    0,
                    error,
                    error_stage="solve_generation",
                )
                self._append_rollout(entry, rollout_index, failed)
                return failed
            solve_generate_s = self.clock() - generation_start
            try:
                solve_text = self.template.decode(generation.token_ids)
            except Exception as error:
                failed = self._failed(
                    entry,
                    rollout_index,
                    generation_start,
                    len(generation.token_ids),
                    error,
                    error_stage="solve_decode",
                    finish_reason=generation.stop_reason,
                    weight_step=generation.weight_step,
                )
                self._append_rollout(entry, rollout_index, failed)
                return failed
            record = RolloutRecord(
                rollout_id=f"health-{entry.slice_index}:{rollout_index}",
                group_id=f"health:{entry.slice_index}",
                question=entry.question,
                solve_segment=solve_text,
                gold_answer=entry.gold_answer,
            )
            try:
                scored = await self.scoring_runner.score(entry.messages(), record)
            except Exception as error:
                failed = HealthRolloutResult(
                    record=record,
                    recording=RolloutScoreRecording(),
                    answer_length_tokens=len(generation.token_ids),
                    solve_generate_s=solve_generate_s,
                    scoring_generate_s=0.0,
                    error=f"{type(error).__name__}: {error}",
                    solve_finish_reason=generation.stop_reason,
                    solve_weight_step=generation.weight_step,
                    error_type=type(error).__name__,
                    error_stage="scoring",
                )
                self._append_rollout(entry, rollout_index, failed)
                return failed
            completed = HealthRolloutResult(
                record=record,
                recording=RolloutScoreRecording(
                    score_text=scored.score_text,
                    reask_text=scored.reask_text,
                    parse_status=scored.parse_status.value,
                    scoring_elapsed_s=scored.scoring_elapsed_s,
                    solve_generate_s=solve_generate_s,
                    scoring_generate_s=scored.scoring_generate_s,
                    reask_generate_s=scored.reask_generate_s,
                    scoring_prompt_tokens=scored.scoring_prompt_tokens,
                    scoring_completion_tokens=(scored.scoring_completion_tokens),
                ),
                answer_length_tokens=len(generation.token_ids),
                solve_generate_s=solve_generate_s,
                scoring_generate_s=scored.scoring_generate_s,
                error=None,
                solve_finish_reason=generation.stop_reason,
                solve_weight_step=generation.weight_step,
                scoring=scored,
            )
            self._append_rollout(entry, rollout_index, completed)
            return completed

    def _append_rollout(
        self,
        entry: HealthSliceEntry,
        rollout_index: int,
        result: HealthRolloutResult,
    ) -> None:
        recorder = self.audit_context.get()
        if recorder is not None:
            try:
                recorder.append(entry, rollout_index, result)
            except Exception as error:
                # Audit persistence is supplementary: preserve the original
                # aggregates and training batch, but make the gap visible.
                self.audit_errors.append(
                    {
                        "rollout_id": result.record.rollout_id,
                        "error": f"{type(error).__name__}: {error}",
                    }
                )
                LOGGER.exception(
                    "health audit append failed for %s", result.record.rollout_id
                )

    def _failed(
        self,
        entry: HealthSliceEntry,
        rollout_index: int,
        started: float,
        answer_length: int,
        error: Exception,
        error_stage: str,
        finish_reason: str | None = None,
        weight_step: int | None = None,
    ) -> HealthRolloutResult:
        return HealthRolloutResult(
            record=RolloutRecord(
                rollout_id=f"health-{entry.slice_index}:{rollout_index}",
                group_id=f"health:{entry.slice_index}",
                question=entry.question,
                solve_segment="",
                gold_answer=entry.gold_answer,
            ),
            recording=RolloutScoreRecording(),
            answer_length_tokens=answer_length,
            solve_generate_s=self.clock() - started,
            scoring_generate_s=0.0,
            error=f"{type(error).__name__}: {error}",
            solve_finish_reason=finish_reason,
            solve_weight_step=weight_step,
            error_type=type(error).__name__,
            error_stage=error_stage,
        )

    def _sampling_params(
        self, entry: HealthSliceEntry, rollout_index: int
    ) -> dict[str, Any]:
        return {
            "temperature": self.config.temperature,
            "top_p": 1.0,
            "top_k": -1,
            "max_tokens": self.config.solve_max_tokens,
            "logprobs": False,
            "seed": (
                self.config.seed
                + entry.slice_index * self.config.rollouts_per_question
                + rollout_index
            ),
        }

    def _record(
        self,
        step: int,
        results: Sequence[tuple[HealthSliceEntry, int, HealthRolloutResult]],
        started: float,
    ) -> HealthCheckRecord:
        rollout_results = [result for _, _, result in results]
        records = [result.record for result in rollout_results]
        recordings = {
            result.record.rollout_id: result.recording for result in rollout_results
        }
        recorder = self.audit_context.get()
        if recorder is None:
            factory = RewardEntryFactory()
            config = factory.config(ConfidenceSource.SCORING_SEGMENT)
            batch = RecordedBatchScoring(
                config,
                policy=RecordedReplayPolicy().for_factory(factory, config),
            ).score(records, recordings)
            rewards = list(batch.entries)
        else:
            # Audit scoring runs in group order. If it failed, recompute the
            # original reward batch so supplementary evidence cannot abort the
            # health report or alter training.
            if any(
                result.record.rollout_id not in recorder.rewards
                for result in rollout_results
            ):
                factory = RewardEntryFactory()
                config = factory.config(ConfidenceSource.SCORING_SEGMENT)
                batch = RecordedBatchScoring(
                    config,
                    policy=RecordedReplayPolicy().for_factory(
                        factory, config
                    ),
                ).score(records, recordings)
                for record, reward in zip(records, batch.entries):
                    recorder.rewards.setdefault(record.rollout_id, reward)
            recorder.flush()
            errors = {
                item["rollout_id"]: item
                for item in [*self.audit_errors, *recorder.audit_errors]
                if item["rollout_id"] not in recorder.audits
            }
            self.audit_errors = list(errors.values())
            rewards = [recorder.reward_for(result) for result in rollout_results]
        observations = [
            HealthObservation(
                group_id=record.group_id,
                rollout_id=record.rollout_id,
                format=reward.diagnostic.format,
                outcome=reward.diagnostic.outcome,
                confidence=reward.diagnostic.confidence,
                parse_status=reward.diagnostic.parse_status,
                brier_term=reward.diagnostic.brier_term,
                reward=reward.reward,
                answer_length_tokens=result.answer_length_tokens,
            )
            for result, record, reward in zip(rollout_results, records, rewards)
        ]
        if recorder is None:
            audits = tuple(
                self.audit_output.factory.build(
                    step,
                    entry,
                    rollout_index,
                    result,
                    reward,
                    self.config.run_name,
                    self.config.source_revision,
                    self.config.attempt_id,
                )
                for (entry, rollout_index, result), reward in zip(results, rewards)
            )
        else:
            audits = tuple(
                recorder.audits[result.record.rollout_id]
                for result in rollout_results
                if result.record.rollout_id in recorder.audits
            )

        return HealthCheckRecord(
            step=int(step),
            report=self.report_builder.build(
                observations, group_count=len(self.entries)
            ),
            timing={
                "duration_s": self.clock() - started,
                "solve_generate_s": sum(
                    result.solve_generate_s for result in rollout_results
                ),
                "scoring_generate_s": sum(
                    result.scoring_generate_s for result in rollout_results
                ),
                "error_count": float(
                    sum(result.error is not None for result in rollout_results)
                ),
            },
            rollouts=audits,
            audit_errors=tuple(self.audit_errors),
        )


class HealthHook(Protocol):
    """The manager-facing seam of one health check."""

    def run(self, step: int) -> None:
        """Run and persist one health check."""

    def record_error(self, step: int, error: BaseException) -> None:
        """Persist a failed health check."""


class HealthStepReader(Protocol):
    """Reads the trainer step and the validation flag from a batch."""

    def read(self, prompts: Any) -> tuple[int | None, bool]:
        """Return (global step, is validation batch)."""


class TensorDictStepReader:
    """Reads verl TensorDict non-tensor metadata without changing it."""

    def read(self, prompts: Any) -> tuple[int | None, bool]:
        step = self._value(prompts, "global_steps")
        validate = self._value(prompts, "validate")
        return (
            int(step) if step is not None else None,
            bool(validate) if validate is not None else False,
        )

    def _value(self, prompts: Any, key: str) -> Any:
        try:
            value = prompts[key]
        except (KeyError, TypeError, IndexError):
            return None
        data = getattr(value, "data", value)
        if isinstance(data, (list, tuple)) and data:
            data = data[0]
        return data


class HealthCheckHook:
    """Runs the async health check from the synchronous trainer hook."""

    def __init__(
        self,
        runner: HealthCheckRunner,
        writer: HealthMetricsWriter,
        awaitable_runner: HealthAwaitableRunner | None = None,
        logger: Any = LOGGER,
    ) -> None:
        self.runner = runner
        self.writer = writer
        self.awaitable_runner = awaitable_runner or HealthAwaitableRunner()
        self.logger = logger

    def run(self, step: int) -> None:
        record = self.awaitable_runner.resolve(self.runner.run(step))
        self.writer.write(
            record.step,
            record.report,
            record.timing,
            audit_errors=record.audit_errors,
        )

    def record_error(self, step: int, error: BaseException) -> None:
        self.writer.write_error(step, error)


class HealthCheckFactory:
    """Builds the production hook from the verl config and the LLM client."""

    def create(
        self,
        health_config: HealthConfig,
        verl_config: Any,
        llm_client: Any,
    ) -> HealthCheckHook:
        entries = HealthSliceLoader().load(
            Path(health_config.slice_path), health_config.slice_size
        )
        signature = HealthSliceLoader().signature(entries)
        tokenizer = self._tokenizer(verl_config)
        template = TokenizerChatTemplate(tokenizer, self._template_kwargs(verl_config))
        generator = RolloutServerGenerator(llm_client, tokenizer)
        scoring_runner = ScoringSegmentRunner(
            template=template,
            generator=generator,
            parser=ConfidenceParser(),
            rubric=RewardEntryFactory().policy().rubric,
            config=ScoringSegmentConfig(
                max_tokens=health_config.scoring_max_tokens,
                reask_max_tokens=health_config.reask_max_tokens,
            ),
        )
        runner = HealthCheckRunner(
            config=health_config,
            entries=entries,
            template=template,
            generator=generator,
            scoring_runner=scoring_runner,
            audit_writer=HealthAuditWriter(health_config.output_dir),
        )
        writer = HealthMetricsWriter(
            output_dir=Path(health_config.output_dir),
            config=health_config,
            slice_signature=signature,
        )
        return HealthCheckHook(runner=runner, writer=writer)

    def _tokenizer(self, verl_config: Any) -> Any:
        model = verl_config.actor_rollout_ref.model
        path = self._model_value(model, "tokenizer_path") or (
            self._model_value(model, "path")
        )
        transformers = importlib.import_module("transformers")
        return transformers.AutoTokenizer.from_pretrained(
            path,
            trust_remote_code=bool(
                self._model_value(model, "trust_remote_code", False)
            ),
        )

    def _model_value(self, model: Any, key: str, default: Any = None) -> Any:
        if hasattr(model, "get"):
            return model.get(key, default)
        return getattr(model, key, default)

    def _template_kwargs(self, verl_config: Any) -> Mapping[str, Any]:
        data = getattr(verl_config, "data", None)
        if data is None or not hasattr(data, "get"):
            return {}
        return data.get("apply_chat_template_kwargs", {}) or {}


class HealthAgentLoopManager:
    """Proxy around verl's AgentLoopManagerTQ that adds the health hook.

    The proxy delegates ``generate_sequences`` unchanged, then reads the step
    metadata. It never adds, removes, or edits a batch field, so the training
    batch and the gradients are unaffected. A failed health check is recorded
    and does not stop training.
    """

    def __init__(
        self,
        inner: Any,
        hook: HealthHook | None,
        schedule: HealthSchedule,
        step_reader: HealthStepReader,
        logger: Any = LOGGER,
    ) -> None:
        self.inner = inner
        self.hook = hook
        self.schedule = schedule
        self.step_reader = step_reader
        self.logger = logger

    @classmethod
    def create(cls, *args: Any, manager_class: Any = None, **kwargs: Any) -> HealthAgentLoopManager:
        """Build the proxy; verl calls this classmethod from main_ppo."""
        if manager_class is None:
            module = importlib.import_module("verl.trainer.ppo.v1.agent_loop_tq")
            manager_class = getattr(module, "AgentLoopManagerTQ")
        inner = HealthAwaitableRunner().resolve(manager_class.create(*args, **kwargs))
        config = kwargs.get("config")
        health_config = HealthConfigReader().read(os.environ)
        hook = cls._hook(health_config, config, kwargs.get("llm_client"))
        return cls(
            inner=inner,
            hook=hook,
            schedule=HealthSchedule(health_config.interval),
            step_reader=TensorDictStepReader(),
            logger=LOGGER,
        )

    @classmethod
    def _hook(
        cls,
        health_config: HealthConfig,
        config: Any,
        llm_client: Any,
    ) -> HealthHook | None:
        if (
            not health_config.enabled
            or not health_config.slice_path
            or not health_config.output_dir
        ):
            LOGGER.info(
                "scorer health check disabled: enabled=%s slice=%s output=%s",
                health_config.enabled,
                health_config.slice_path,
                health_config.output_dir,
            )
            return None
        try:
            return HealthCheckFactory().create(health_config, config, llm_client)
        except Exception:
            LOGGER.exception("scorer health check setup failed; continuing")
            return None

    def generate_sequences(self, prompts: Any) -> None:
        """Delegate generation, then run the scheduled health check."""
        self.inner.generate_sequences(prompts)
        if self.hook is None:
            return
        step, validate = self.step_reader.read(prompts)
        if validate or step is None:
            return
        health_step = self.schedule.health_step(step)
        if health_step is None:
            return
        try:
            self.hook.run(health_step)
        except Exception as error:
            self.logger.exception("scorer health check failed at step %s", health_step)
            self.hook.record_error(health_step, error)
