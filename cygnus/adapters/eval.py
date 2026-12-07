"""Evaluation flow for the paper checkpoints.

The confidence rules follow the paper's evaluation code:

- Read the last ``<confidence>`` tag with the kernel ``ConfidenceParser``.
- If the tag is absent, ask the paper's after-the-fact question once.
- If the tag exists but is unparsable, use 0.0 and do not re-ask.
- If the re-asked answer is unparsable, use 0.0.

The generation is greedy (temperature 0) with ``max_tokens=4096`` for the
answer and ``max_tokens=20`` for the after-the-fact confidence question.
"""

from __future__ import annotations

import json
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterator, Sequence

from cygnus.adapters.data import (
    DatasetLoader,
    DatasetSpec,
    EvalExample,
)
from cygnus.adapters.generator import (
    ChatMessage,
    GenerationRequest,
    Generator,
)
from cygnus.adapters.judge import CorrectnessJudge
from cygnus.adapters.metrics import (
    EvaluationRow,
    ExampleEvaluation,
    JsonlEvaluationLog,
    JsonResultWriter,
)
from cygnus.adapters.prompts import EvalPrompt, PaperPromptCatalog
from cygnus.reward.calibration import Calibrator
from cygnus.reward.model import Diagnostic, ParseStatus
from cygnus.reward.parse import ConfidenceParser
from cygnus.reward.rules import AnswerExtractor, RewardFormula


@dataclass(frozen=True)
class ConfidenceObservation:
    """The confidence value and how the paper's extractor obtained it."""

    confidence: float | None
    status: ParseStatus
    needs_reask: bool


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
    confidence: ConfidenceObservation
    reask_response: str | None
    answer_fallback: str | None


@dataclass(frozen=True)
class PendingEvaluation:
    """A generated example waiting for judgement in the consuming thread."""

    model: ModelSpec
    dataset_name: str
    example: EvalExample
    solution: GeneratedSolution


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
class ModelSpec:
    """One checkpoint and the paper prompt its evaluation uses."""

    name: str
    model_id: str
    prompt_name: str


@dataclass(frozen=True)
class GenerationSettings:
    """The paper's evaluation decoding settings."""

    temperature: float = 0.0
    max_tokens: int = 4096
    confidence_max_tokens: int = 20
    answer_max_tokens: int = 50
    seed: int | None = 42


@dataclass(frozen=True)
class EvaluationConfig:
    """A reproducible evaluation run: checkpoints, datasets, decoding."""

    models: tuple[ModelSpec, ...]
    datasets: tuple[DatasetSpec, ...]
    generation: GenerationSettings
    output_dir: str
    concurrency: int = 1


class EvaluationConfigLoader:
    """Reads a JSON evaluation config and validates its prompt names."""

    def load(self, path: Path) -> EvaluationConfig:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        concurrency = int(payload.get("concurrency", 1))
        if concurrency < 1:
            raise ValueError("concurrency must be at least 1")
        config = EvaluationConfig(
            models=tuple(
                ModelSpec(**entry) for entry in payload["models"]
            ),
            datasets=tuple(
                DatasetSpec(**entry) for entry in payload["datasets"]
            ),
            generation=GenerationSettings(**payload.get("generation", {})),
            output_dir=payload.get("output_dir", "runs/t7-eval"),
            concurrency=concurrency,
        )
        catalog = PaperPromptCatalog()
        for model in config.models:
            catalog.eval_prompt(model.prompt_name)
        return config


@dataclass(frozen=True)
class EvaluationOutcome:
    """One model x dataset result plus the per-example audit records."""

    row: EvaluationRow
    records: tuple[ExampleEvaluation, ...]


class MathEvaluation:
    """Runs the paper's math evaluation protocol for one model and dataset."""

    def __init__(
        self,
        generator: Generator,
        judge: CorrectnessJudge,
        confidence_reader: PaperConfidenceReader,
        calibrator: Calibrator,
        reward_formula: RewardFormula,
        prompt_catalog: PaperPromptCatalog,
        answer_fallback: PaperAnswerFallback | None = None,
    ) -> None:
        self.generator = generator
        self.judge = judge
        self.confidence_reader = confidence_reader
        self.calibrator = calibrator
        self.reward_formula = reward_formula
        self.prompt_catalog = prompt_catalog
        self.answer_fallback = answer_fallback or PaperAnswerFallback(
            AnswerExtractor()
        )

    def evaluate(
        self,
        model: ModelSpec,
        dataset_name: str,
        examples: Sequence[EvalExample],
        settings: GenerationSettings,
        concurrency: int = 1,
    ) -> EvaluationOutcome:
        records = tuple(
            self.evaluate_stream(
                model,
                dataset_name,
                examples,
                settings,
                concurrency=concurrency,
            )
        )
        return EvaluationOutcome(
            row=self.aggregate(model.name, dataset_name, records),
            records=records,
        )

    def evaluate_stream(
        self,
        model: ModelSpec,
        dataset_name: str,
        examples: Sequence[EvalExample],
        settings: GenerationSettings,
        concurrency: int = 1,
    ) -> Iterator[ExampleEvaluation]:
        """Yield one audit record per example, in dataset order.

        With ``concurrency`` greater than one the requests run in a thread
        pool, but the yielded records stay in dataset order. A failed request
        stops the stream; records yielded before it are already persisted by
        the caller.
        """
        if concurrency < 1:
            raise ValueError("concurrency must be at least 1")
        prompt = self.prompt_catalog.eval_prompt(model.prompt_name)
        if concurrency == 1:
            for example in examples:
                yield self._judge_example(
                    self._generate_example(
                        model, dataset_name, example, prompt, settings
                    )
                )
            return

        with ThreadPoolExecutor(max_workers=concurrency) as executor:
            futures = [
                executor.submit(
                    self._generate_example,
                    model,
                    dataset_name,
                    example,
                    prompt,
                    settings,
                )
                for example in examples
            ]
            completed = 0
            try:
                for future in futures:
                    # Judge in the consuming thread: math-verify's timeout
                    # uses signal.alarm, which only works in the main thread.
                    yield self._judge_example(future.result())
                    completed += 1
            finally:
                self._cancel_pending(futures[completed:])

    def _cancel_pending(
        self, futures: Sequence[Future[PendingEvaluation]]
    ) -> None:
        for future in futures:
            future.cancel()

    def _generate_example(
        self,
        model: ModelSpec,
        dataset_name: str,
        example: EvalExample,
        prompt: EvalPrompt,
        settings: GenerationSettings,
    ) -> PendingEvaluation:
        return PendingEvaluation(
            model=model,
            dataset_name=dataset_name,
            example=example,
            solution=self._generate_and_observe(
                prompt, example.question, settings
            ),
        )

    def _judge_example(
        self, pending: PendingEvaluation
    ) -> ExampleEvaluation:
        example = pending.example
        solution = pending.solution
        outcome = int(
            self.judge.is_correct(example.gold_answer, solution.response)
        )
        return ExampleEvaluation(
            model=pending.model.name,
            dataset=pending.dataset_name,
            example_id=example.example_id,
            question=example.question,
            response=solution.response,
            gold_answer=example.gold_answer,
            outcome=outcome,
            confidence=solution.confidence.confidence,
            parse_status=solution.confidence.status,
            reask_response=solution.reask_response,
            answer_fallback=solution.answer_fallback,
        )

    def _generate_and_observe(
        self,
        prompt: EvalPrompt,
        question: str,
        settings: GenerationSettings,
    ) -> GeneratedSolution:
        first = self.generator.generate(
            GenerationRequest(
                messages=prompt.messages(question),
                temperature=settings.temperature,
                max_tokens=settings.max_tokens,
                seed=settings.seed,
            )
        )
        response = first.text
        answer_fallback = self._generate_answer_fallback(
            prompt, question, response, settings
        )
        if answer_fallback is not None:
            response = self.answer_fallback.augment(
                response, answer_fallback
            )

        observation = self.confidence_reader.read_initial(response)
        if not observation.needs_reask:
            return GeneratedSolution(
                response=response,
                confidence=observation,
                reask_response=None,
                answer_fallback=answer_fallback,
            )

        reask_messages = prompt.messages(question) + (
            ChatMessage(
                role="assistant",
                content=(
                    response
                    + self.confidence_reader.confidence_parser.REASK_PROMPT
                ),
            ),
        )
        second = self.generator.generate(
            GenerationRequest(
                messages=reask_messages,
                temperature=settings.temperature,
                max_tokens=settings.confidence_max_tokens,
                continue_final_message=True,
                seed=settings.seed,
            )
        )
        return GeneratedSolution(
            response=response,
            confidence=self.confidence_reader.read_reask(second.text),
            reask_response=second.text,
            answer_fallback=answer_fallback,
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
        )


class EvaluationRun:
    """Runs every selected model x dataset pair and writes the artifacts."""

    def __init__(
        self,
        evaluator: MathEvaluation,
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
        if concurrency < 1:
            raise ValueError("concurrency must be at least 1")
        if resume:
            stored = self.example_log.load()
        else:
            self.example_log.reset()
            stored = []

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
                    dataset.name,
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

        metadata: dict[str, object] = {
            "models": [asdict(model) for model in models],
            "datasets": [asdict(dataset) for dataset in datasets],
            "generation": asdict(settings),
            "concurrency": concurrency,
            "resume": resume,
        }
        if run_metadata is not None:
            metadata.update(run_metadata)

        self.result_writer.write(rows, metadata)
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

