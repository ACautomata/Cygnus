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
import os
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from string import Template
from typing import Iterator, Mapping, Protocol, Sequence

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
from cygnus.reward.rules import AnswerExtractor, RewardFormula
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


class PaperAnswerFallback:
    """The paper's second attempt when a response has no usable answer tag."""

    PROMPT = "Thinking time ended \n\n. My final answer is "

    def __init__(self, answer_extractor: AnswerExtractor) -> None:
        self.answer_extractor = answer_extractor

    def needs_fallback(self, response: str) -> bool:
        answer = self.answer_extractor.last_answer(response)
        return answer is None or answer.strip() == ""

    def augment(self, response: str, fallback_text: str) -> str:
        return f"{response}<answer> {fallback_text} </answer>"


@dataclass(frozen=True)
class GeneratedSolution:
    """One solve turn after the paper's answer and confidence handling."""

    response: str
    confidence: ConfidenceReadout
    answer_fallback: str | None


@dataclass(frozen=True)
class PendingEvaluation:
    """A generated example waiting for judgement in the consuming thread."""

    model: ModelSpec
    dataset: DatasetSpec
    example: EvalExample
    solution: GeneratedSolution
    judge: CorrectnessJudge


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
    answer_max_tokens: int = 50
    seed: int | None = 42
    max_model_len: int = 12288

    def __post_init__(self) -> None:
        if (
            isinstance(self.max_model_len, bool)
            or not isinstance(self.max_model_len, int)
            or self.max_model_len < 12288
        ):
            raise ValueError(
                "generation.max_model_len must be an integer of at least 12288"
            )


@dataclass(frozen=True)
class EvaluationConfig:
    """A reproducible evaluation run: checkpoints, datasets, decoding."""

    models: tuple[ModelSpec, ...]
    datasets: tuple[DatasetSpec, ...]
    generation: GenerationSettings
    output_dir: str
    judge: JudgeSettings
    concurrency: int = 1


class EvaluationConfigLoader:
    """Reads a JSON evaluation config and validates its names.

    Model IDs, local dataset paths, the judge model ID, and the output directory
    may contain required ``${ENVIRONMENT_VARIABLE}`` references. This lets a
    server preset name external volume paths without changing local defaults.
    """

    CONFIDENCE_SOURCES = frozenset({"response", "reask", "rubric"})
    CORRECTNESS_MODES = frozenset({"math", "exact", "llm"})
    DOMAINS = frozenset({"id", "ood"})

    def __init__(self, environment: Mapping[str, str] | None = None) -> None:
        self.environment = os.environ if environment is None else environment

    def load(self, path: Path) -> EvaluationConfig:
        payload = self.resolve_external_paths(
            json.loads(Path(path).read_text(encoding="utf-8"))
        )
        catalog = PaperPromptCatalog()
        concurrency = int(payload.get("concurrency", 1))
        if concurrency < 1:
            raise ValueError("concurrency must be at least 1")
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
            concurrency=concurrency,
        )

    def resolve_external_paths(
        self, payload: dict[str, object]
    ) -> dict[str, object]:
        """Resolve only fields that can point at an external artifact."""
        resolved = dict(payload)
        if "output_dir" in resolved:
            resolved["output_dir"] = self.expand_path(
                str(resolved["output_dir"])
            )
        resolved["models"] = [
            self.expand_entry_path(entry, "model_id")
            for entry in payload["models"]
        ]
        resolved["datasets"] = [
            self.expand_entry_path(entry, "local_path")
            for entry in payload["datasets"]
        ]
        if "judge" in payload:
            resolved["judge"] = self.expand_entry_path(
                payload["judge"], "model_id"
            )
        return resolved

    def expand_entry_path(
        self, entry: dict[str, object], field: str
    ) -> dict[str, object]:
        resolved = dict(entry)
        if field in resolved and resolved[field] is not None:
            resolved[field] = self.expand_path(str(resolved[field]))
        return resolved

    def expand_path(self, value: str) -> str:
        try:
            resolved = Template(value).substitute(self.environment)
        except KeyError as error:
            variable = error.args[0]
            raise ValueError(
                f"evaluation config requires environment variable {variable!r}"
            ) from error
        for match in Template.pattern.finditer(value):
            variable = match.group("named") or match.group("braced")
            if (
                variable is not None
                and not self.environment.get(variable, "").strip()
            ):
                raise ValueError(
                    f"evaluation config requires environment variable "
                    f"{variable!r} to be non-empty"
                )
        return resolved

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
        answer_fallback: PaperAnswerFallback | None = None,
    ) -> None:
        self.generator = generator
        self.judge_catalog = judge_catalog
        self.confidence_strategies = confidence_strategies
        self.calibrator = calibrator
        self.reward_formula = reward_formula
        self.prompt_catalog = prompt_catalog
        self.answer_fallback = answer_fallback or PaperAnswerFallback(
            AnswerExtractor()
        )

    def evaluate(
        self,
        model: ModelSpec,
        dataset: DatasetSpec,
        examples: Sequence[EvalExample],
        settings: GenerationSettings,
        concurrency: int = 1,
    ) -> EvaluationOutcome:
        records = tuple(
            self.evaluate_stream(
                model,
                dataset,
                examples,
                settings,
                concurrency=concurrency,
            )
        )
        return EvaluationOutcome(
            row=self.aggregate(model.name, dataset.name, records),
            records=records,
        )

    def evaluate_stream(
        self,
        model: ModelSpec,
        dataset: DatasetSpec,
        examples: Sequence[EvalExample],
        settings: GenerationSettings,
        concurrency: int = 1,
    ) -> Iterator[ExampleEvaluation]:
        """Yield one audit record per example, in dataset order.

        Generation runs in a thread pool; judgement runs in the consuming
        thread because math-verify's timeout uses ``signal.alarm``, which
        only works in the main thread.
        """
        if concurrency < 1:
            raise ValueError("concurrency must be at least 1")
        prompt = self.prompt_catalog.eval_prompt(model.prompt_name)
        strategy = self.confidence_strategies.for_model(model)
        judge = self.judge_catalog.judge_for(dataset.correctness)
        if concurrency == 1:
            for example in examples:
                yield self._judge_example(
                    self._generate_example(
                        model,
                        dataset,
                        example,
                        prompt,
                        strategy,
                        judge,
                        settings,
                    )
                )
            return

        with ThreadPoolExecutor(max_workers=concurrency) as executor:
            futures = [
                executor.submit(
                    self._generate_example,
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
            completed = 0
            try:
                for future in futures:
                    yield self._judge_example(future.result())
                    completed += 1
            finally:
                self._cancel_pending(futures[completed:])

    def _cancel_pending(
        self, futures: Sequence[Future[PendingEvaluation]]
    ) -> None:
        for future in futures:
            future.cancel()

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
        return self._judge_example(
            self._generate_example(
                model,
                dataset,
                example,
                prompt,
                strategy,
                judge,
                settings,
            )
        )

    def _generate_example(
        self,
        model: ModelSpec,
        dataset: DatasetSpec,
        example: EvalExample,
        prompt: EvalPrompt,
        strategy: ConfidenceStrategy,
        judge: CorrectnessJudge,
        settings: GenerationSettings,
    ) -> PendingEvaluation:
        response = self.generator.generate(
            GenerationRequest(
                messages=prompt.messages(example.question),
                temperature=settings.temperature,
                max_tokens=settings.max_tokens,
                seed=settings.seed,
            )
        ).text
        answer_fallback = self._generate_answer_fallback(
            prompt, example.question, response, settings
        )
        if answer_fallback is not None:
            response = self.answer_fallback.augment(
                response, answer_fallback
            )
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
        return PendingEvaluation(
            model=model,
            dataset=dataset,
            example=example,
            solution=GeneratedSolution(
                response=response,
                confidence=readout,
                answer_fallback=answer_fallback,
            ),
            judge=judge,
        )

    def _judge_example(
        self, pending: PendingEvaluation
    ) -> ExampleEvaluation:
        example = pending.example
        solution = pending.solution
        judgement = pending.judge.judge(
            example.question,
            example.gold_answer,
            solution.response,
        )
        return ExampleEvaluation(
            model=pending.model.name,
            dataset=pending.dataset.name,
            example_id=example.example_id,
            question=example.question,
            response=solution.response,
            gold_answer=example.gold_answer,
            outcome=int(judgement.correct),
            confidence=solution.confidence.confidence,
            parse_status=solution.confidence.status,
            reask_response=solution.confidence.reask_response,
            judge_status=judgement.status,
            candidate_answer=judgement.candidate_answer,
            answer_fallback=solution.answer_fallback,
        )

    def _generate_answer_fallback(
        self,
        prompt: EvalPrompt,
        question: str,
        response: str,
        settings: GenerationSettings,
    ) -> str | None:
        if not self.answer_fallback.needs_fallback(response):
            return None
        fallback = self.generator.generate(
            GenerationRequest(
                messages=prompt.messages(question)
                + (
                    ChatMessage(
                        role="assistant",
                        content=response + self.answer_fallback.PROMPT,
                    ),
                ),
                temperature=settings.temperature,
                max_tokens=settings.answer_max_tokens,
                continue_final_message=True,
                seed=settings.seed,
            )
        )
        return fallback.text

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
        concurrency: int = 1,
        run_metadata: dict[str, object] | None = None,
        resume: bool = True,
    ) -> list[EvaluationRow]:
        """Run every model x dataset pair and write the artifacts.

        The example journal is appended per example, and ``summary.json`` is
        rewritten after every completed pair, so a crash late in the run
        leaves the journal and the summary covering everything finished so
        far; a resumed run only regenerates the missing examples.
        """
        if concurrency < 1:
            raise ValueError("concurrency must be at least 1")
        if resume:
            stored = self.example_log.load()
        else:
            self.example_log.reset()
            stored = []

        metadata: dict[str, object] = {
            "models": [asdict(model) for model in models],
            "datasets": [asdict(dataset) for dataset in datasets],
            "generation": asdict(settings),
            "concurrency": concurrency,
            "resume": resume,
        }
        if run_metadata is not None:
            metadata.update(run_metadata)

        rows: list[EvaluationRow] = []
        for model in models:
            for dataset in datasets:
                examples = self.dataset_loader.load(
                    dataset, limit=dataset.limit
                )
                records = self._records_for(stored, model, dataset)
                completed = {record.example_id for record in records}
                pending = [
                    example
                    for example in examples
                    if example.example_id not in completed
                ]
                for record in self.evaluator.evaluate_stream(
                    model,
                    dataset,
                    pending,
                    settings,
                    concurrency=concurrency,
                ):
                    self.example_log.append(record)
                    records.append(record)
                rows.append(
                    self.evaluator.aggregate(
                        model.name,
                        dataset.name,
                        self._ordered(records, examples),
                    )
                )
                self.result_writer.write(
                    rows,
                    metadata,
                    PaperSummary.from_rows(rows, datasets),
                )
        return rows

    def _records_for(
        self,
        stored: Sequence[ExampleEvaluation],
        model: ModelSpec,
        dataset: DatasetSpec,
    ) -> list[ExampleEvaluation]:
        return [
            record
            for record in stored
            if record.model == model.name and record.dataset == dataset.name
        ]

    def _ordered(
        self,
        records: Sequence[ExampleEvaluation],
        examples: Sequence[EvalExample],
    ) -> list[ExampleEvaluation]:
        by_id = {record.example_id: record for record in records}
        return [
            by_id[example.example_id]
            for example in examples
            if example.example_id in by_id
        ]
