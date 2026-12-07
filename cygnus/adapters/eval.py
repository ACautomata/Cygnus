"""Evaluation flow for the paper's eight benchmarks.

The confidence rules follow the paper's evaluation code:

- Read the last ``<confidence>`` tag with the kernel ``ConfidenceParser``.
- If the tag is absent, ask the paper's after-the-fact question once.
- If the tag exists but is unparsable, use 0.0 and do not re-ask.
- If the re-asked answer is unparsable, use 0.0.

For a rubric-rlcr checkpoint the solve segment uses the ``gen`` prompt and the
confidence comes from the policy's own rubric scoring segment, parsed by the
same kernel rules (one greedy re-ask at most).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol, Sequence

from cygnus.adapters.datasets import (
    DatasetLoader,
    DatasetSpec,
    EvalExample,
    RowMapperCatalog,
)
from cygnus.adapters.generator import (
    ChatMessage,
    GenerationRequest,
    Generator,
)
from cygnus.adapters.judge import (
    CorrectnessJudge,
    JudgeCatalog,
    JudgeSettings,
    JudgeStatus,
)
from cygnus.adapters.metrics import (
    EvaluationRow,
    ExampleEvaluation,
    JsonlEvaluationLog,
    JsonResultWriter,
    MetricAverage,
    PaperSummary,
)
from cygnus.adapters.prompts import EvalPrompt, PaperPromptCatalog
from cygnus.reward.calibration import Calibrator
from cygnus.reward.model import Diagnostic, ParseStatus, RolloutRecord
from cygnus.reward.parse import ConfidenceParser
from cygnus.reward.rubric import Rubric
from cygnus.reward.rules import RewardFormula
from cygnus.reward.scorer import ReaskRequest, Scorer


@dataclass(frozen=True)
class ConfidenceObservation:
    """The confidence value and how the paper's extractor obtained it."""

    confidence: float | None
    status: ParseStatus
    needs_reask: bool


class PaperConfidenceReader:
    """Applies the paper's confidence extraction and re-ask rules."""

    def __init__(self, confidence_parser: ConfidenceParser) -> None:
        self.confidence_parser = confidence_parser

    def read_initial(self, response: str) -> ConfidenceObservation:
        """Read a confidence from the solve response.

        A missing tag signals that the caller must use the paper's
        after-the-fact question. An invalid tag becomes 0.0, as in the paper.
        """
        raw = self.confidence_parser.last_confidence_content(response)
        if raw is None:
            return ConfidenceObservation(
                confidence=None,
                status=ParseStatus.FAILED,
                needs_reask=True,
            )

        confidence = self.confidence_parser.parse(response)
        if confidence is None:
            return ConfidenceObservation(
                confidence=0.0,
                status=ParseStatus.FAILED,
                needs_reask=False,
            )
        return ConfidenceObservation(
            confidence=confidence,
            status=ParseStatus.SUCCESS,
            needs_reask=False,
        )

    def read_reask(self, response: str) -> ConfidenceObservation:
        """Read the 0-to-100 answer to the paper's after-the-fact question."""
        confidence = self.confidence_parser.parse_reask(response)
        if confidence is None:
            return ConfidenceObservation(
                confidence=0.0,
                status=ParseStatus.FAILED,
                needs_reask=False,
            )
        return ConfidenceObservation(
            confidence=confidence,
            status=ParseStatus.REASKED_SUCCESS,
            needs_reask=False,
        )


@dataclass(frozen=True)
class ConfidenceReadout:
    """One confidence plus the request/response audit trail."""

    confidence: float | None
    status: ParseStatus
    reask_response: str | None


class ConfidenceStrategy(Protocol):
    """Boundary implemented by response, re-ask, and rubric strategies."""

    def resolve(
        self,
        generator: Generator,
        prompt: EvalPrompt,
        record: RolloutRecord,
        settings: GenerationSettings,
    ) -> ConfidenceReadout:
        """Return the confidence for one solve segment."""


class PaperConfidenceStrategy:
    """Reads a confidence tag or asks the paper's after-the-fact question."""

    def __init__(self, reader: PaperConfidenceReader) -> None:
        self.reader = reader

    def resolve(
        self,
        generator: Generator,
        prompt: EvalPrompt,
        record: RolloutRecord,
        settings: GenerationSettings,
    ) -> ConfidenceReadout:
        observation = self.reader.read_initial(record.solve_segment)
        if not observation.needs_reask:
            return ConfidenceReadout(
                confidence=observation.confidence,
                status=observation.status,
                reask_response=None,
            )

        reask_messages = prompt.messages(record.question) + (
            ChatMessage(
                role="assistant",
                content=(
                    record.solve_segment
                    + self.reader.confidence_parser.REASK_PROMPT
                ),
            ),
        )
        second = generator.generate(
            GenerationRequest(
                messages=reask_messages,
                temperature=settings.temperature,
                max_tokens=settings.confidence_max_tokens,
                continue_final_message=True,
                seed=settings.seed,
            )
        )
        observation = self.reader.read_reask(second.text)
        return ConfidenceReadout(
            confidence=observation.confidence,
            status=observation.status,
            reask_response=second.text,
        )


class RubricScoringStrategy:
    """Scores the solve segment with the policy's own rubric scoring flow.

    The kernel's ``ScoringSegmentRunner`` rules are reused: one scoring
    generation, then at most one greedy re-ask when the confidence cannot be
    parsed. No third attempt is made.
    """

    def __init__(
        self,
        scorer: Scorer,
        confidence_parser: ConfidenceParser,
        rubric: Rubric,
    ) -> None:
        self.scorer = scorer
        self.confidence_parser = confidence_parser
        self.rubric = rubric

    def resolve(
        self,
        generator: Generator,
        prompt: EvalPrompt,
        record: RolloutRecord,
        settings: GenerationSettings,
    ) -> ConfidenceReadout:
        score_text = self.scorer.score(self.rubric.scoring_request(record))
        confidence = self.confidence_parser.parse(score_text)
        if confidence is not None:
            return ConfidenceReadout(
                confidence=confidence,
                status=ParseStatus.SUCCESS,
                reask_response=None,
            )

        reask_text = self.scorer.reask(
            ReaskRequest(
                record=record,
                previous_response=score_text,
                prompt=self.confidence_parser.REASK_PROMPT,
            )
        )
        reask_confidence = self.confidence_parser.parse_reask(reask_text)
        if reask_confidence is None:
            return ConfidenceReadout(
                confidence=None,
                status=ParseStatus.FAILED,
                reask_response=reask_text,
            )
        return ConfidenceReadout(
            confidence=reask_confidence,
            status=ParseStatus.REASKED_SUCCESS,
            reask_response=reask_text,
        )


class ConfidenceStrategyCatalog:
    """Selects the confidence strategy named by a ``ModelSpec``."""

    def __init__(
        self,
        paper_strategy: ConfidenceStrategy,
        rubric_strategy: ConfidenceStrategy,
    ) -> None:
        self.paper_strategy = paper_strategy
        self.rubric_strategy = rubric_strategy

    def for_model(self, model: ModelSpec) -> ConfidenceStrategy:
        if model.confidence_source == "rubric":
            return self.rubric_strategy
        return self.paper_strategy


@dataclass(frozen=True)
class ModelSpec:
    """One checkpoint, its paper prompt, and its confidence source."""

    name: str
    model_id: str
    prompt_name: str
    confidence_source: str = "auto"


@dataclass(frozen=True)
class GenerationSettings:
    """The paper's evaluation decoding settings."""

    temperature: float = 0.0
    max_tokens: int = 4096
    confidence_max_tokens: int = 20
    rubric_max_tokens: int = 512
    rubric_reask_max_tokens: int = 20
    seed: int | None = 42


@dataclass(frozen=True)
class EvaluationConfig:
    """A reproducible evaluation run: checkpoints, datasets, decoding."""

    models: tuple[ModelSpec, ...]
    datasets: tuple[DatasetSpec, ...]
    generation: GenerationSettings
    output_dir: str
    judge: JudgeSettings


class EvaluationConfigLoader:
    """Reads a JSON evaluation config and validates its names."""

    CONFIDENCE_SOURCES = frozenset({"response", "reask", "rubric"})
    CORRECTNESS_MODES = frozenset({"math", "exact", "llm"})
    DOMAINS = frozenset({"id", "ood"})

    def load(self, path: Path) -> EvaluationConfig:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        catalog = PaperPromptCatalog()
        models = tuple(
            self.model_spec(entry, catalog)
            for entry in payload["models"]
        )
        datasets = tuple(
            self.dataset_spec(entry) for entry in payload["datasets"]
        )
        return EvaluationConfig(
            models=models,
            datasets=datasets,
            generation=GenerationSettings(
                **payload.get("generation", {})
            ),
            output_dir=payload.get("output_dir", "runs/t8-eval"),
            judge=JudgeSettings(**payload.get("judge", {})),
        )

    def model_spec(
        self, entry: dict[str, object], catalog: PaperPromptCatalog
    ) -> ModelSpec:
        prompt_name = str(entry["prompt_name"])
        prompt = catalog.eval_prompt(prompt_name)
        requested = str(entry.get("confidence_source", "auto"))
        if requested == "auto":
            requested = (
                "response"
                if prompt.confidence_in_response
                else "reask"
            )
        if requested not in self.CONFIDENCE_SOURCES:
            raise ValueError(
                f"unknown confidence source {requested!r} for model "
                f"{entry.get('name')!r}; expected one of "
                f"{sorted(self.CONFIDENCE_SOURCES)}"
            )
        if requested == "rubric" and prompt.confidence_in_response:
            raise ValueError(
                f"model {entry.get('name')!r} uses rubric confidence with "
                f"prompt {prompt_name!r}; rubric scoring needs a solve "
                "prompt without a confidence tag"
            )
        return ModelSpec(
            name=str(entry["name"]),
            model_id=str(entry["model_id"]),
            prompt_name=prompt_name,
            confidence_source=requested,
        )

    def dataset_spec(self, entry: dict[str, object]) -> DatasetSpec:
        spec = DatasetSpec(**entry)
        if spec.correctness not in self.CORRECTNESS_MODES:
            raise ValueError(
                f"unknown correctness mode {spec.correctness!r} for dataset "
                f"{spec.name!r}; expected one of "
                f"{sorted(self.CORRECTNESS_MODES)}"
            )
        if spec.domain not in self.DOMAINS:
            raise ValueError(
                f"unknown domain {spec.domain!r} for dataset {spec.name!r}; "
                f"expected one of {sorted(self.DOMAINS)}"
            )
        RowMapperCatalog().for_spec(spec)
        return spec


@dataclass(frozen=True)
class EvaluationOutcome:
    """One model x dataset result plus the per-example audit records."""

    row: EvaluationRow
    records: tuple[ExampleEvaluation, ...]


class PaperEvaluation:
    """Runs the paper's evaluation protocol for one model and dataset."""

    def __init__(
        self,
        generator: Generator,
        judge_catalog: JudgeCatalog,
        confidence_strategies: ConfidenceStrategyCatalog,
        calibrator: Calibrator,
        reward_formula: RewardFormula,
        prompt_catalog: PaperPromptCatalog,
    ) -> None:
        self.generator = generator
        self.judge_catalog = judge_catalog
        self.confidence_strategies = confidence_strategies
        self.calibrator = calibrator
        self.reward_formula = reward_formula
        self.prompt_catalog = prompt_catalog

    def evaluate(
        self,
        model: ModelSpec,
        dataset: DatasetSpec,
        examples: Sequence[EvalExample],
        settings: GenerationSettings,
    ) -> EvaluationOutcome:
        prompt = self.prompt_catalog.eval_prompt(model.prompt_name)
        strategy = self.confidence_strategies.for_model(model)
        judge = self.judge_catalog.judge_for(dataset.correctness)
        records = [
            self.evaluate_example(
                model,
                dataset,
                example,
                prompt,
                strategy,
                judge,
                settings,
            )
            for example in examples
        ]
        return EvaluationOutcome(
            row=self.aggregate(model.name, dataset.name, records),
            records=tuple(records),
        )

    def evaluate_example(
        self,
        model: ModelSpec,
        dataset: DatasetSpec,
        example: EvalExample,
        prompt: EvalPrompt,
        strategy: ConfidenceStrategy,
        judge: CorrectnessJudge,
        settings: GenerationSettings,
    ) -> ExampleEvaluation:
        response = self.generator.generate(
            GenerationRequest(
                messages=prompt.messages(example.question),
                temperature=settings.temperature,
                max_tokens=settings.max_tokens,
                seed=settings.seed,
            )
        ).text
        record = RolloutRecord(
            rollout_id=example.example_id,
            group_id=dataset.name,
            question=example.question,
            solve_segment=response,
            gold_answer=example.gold_answer,
        )
        readout = strategy.resolve(
            self.generator, prompt, record, settings
        )
        judgement = judge.judge(
            example.question, example.gold_answer, response
        )
        return ExampleEvaluation(
            model=model.name,
            dataset=dataset.name,
            example_id=example.example_id,
            question=example.question,
            response=response,
            gold_answer=example.gold_answer,
            outcome=int(judgement.correct),
            confidence=readout.confidence,
            parse_status=readout.status,
            reask_response=readout.reask_response,
            judge_status=judgement.status,
            candidate_answer=judgement.candidate_answer,
        )

    def aggregate(
        self,
        model_name: str,
        dataset_name: str,
        records: Sequence[ExampleEvaluation],
    ) -> EvaluationRow:
        diagnostics = tuple(
            Diagnostic(
                rollout_id=record.example_id,
                # Format is a reward concept. Evaluation reuses the kernel
                # diagnostic only to aggregate confidence and outcome.
                format=1,
                outcome=record.outcome,
                confidence=record.confidence,
                parse_status=record.parse_status,
                brier_term=(
                    self.reward_formula.brier_term(
                        record.outcome, record.confidence
                    )
                    if record.confidence is not None
                    else 0.0
                ),
            )
            for record in records
        )
        report = self.calibrator.report(diagnostics)
        outcomes = [record.outcome for record in records]
        confidences = [
            record.confidence
            for record in records
            if record.confidence is not None
        ]
        return EvaluationRow(
            model=model_name,
            dataset=dataset_name,
            n=len(records),
            accuracy=(
                sum(outcomes) / len(outcomes) if outcomes else None
            ),
            auroc=report.auroc,
            brier_score=report.brier_score,
            ece=report.ece,
            mean_confidence=(
                sum(confidences) / len(confidences) if confidences else None
            ),
            parse_failures=sum(
                1
                for record in records
                if record.parse_status is ParseStatus.FAILED
            ),
            reask_count=sum(
                1 for record in records if record.reask_response is not None
            ),
            judge_parse_failures=sum(
                1
                for record in records
                if record.judge_status is JudgeStatus.FAILED
            ),
        )


class EvaluationRun:
    """Runs every selected model x dataset pair and writes the artifacts."""

    def __init__(
        self,
        evaluator: PaperEvaluation,
        dataset_loader: DatasetLoader,
        example_log: JsonlEvaluationLog,
        result_writer: JsonResultWriter,
    ) -> None:
        self.evaluator = evaluator
        self.dataset_loader = dataset_loader
        self.example_log = example_log
        self.result_writer = result_writer

    def run(
        self,
        models: Sequence[ModelSpec],
        datasets: Sequence[DatasetSpec],
        settings: GenerationSettings,
        run_metadata: dict[str, object] | None = None,
    ) -> list[EvaluationRow]:
        rows: list[EvaluationRow] = []
        records: list[ExampleEvaluation] = []
        for model in models:
            for dataset in datasets:
                examples = self.dataset_loader.load(
                    dataset, limit=dataset.limit
                )
                outcome = self.evaluator.evaluate(
                    model, dataset, examples, settings
                )
                rows.append(outcome.row)
                records.extend(outcome.records)

        metadata: dict[str, object] = {
            "models": [asdict(model) for model in models],
            "datasets": [asdict(dataset) for dataset in datasets],
            "generation": asdict(settings),
        }
        if run_metadata is not None:
            metadata.update(run_metadata)

        self.example_log.write(records)
        self.result_writer.write(
            rows,
            metadata,
            PaperSummary.from_rows(rows, datasets),
        )
        return rows
