"""Paired dual-path confidence evaluation over one saved solve segment.

For each ``(model, dataset, example_id)`` the runner generates and saves the
solve segment and its correctness outcome exactly once. Two confidence request
paths then reuse that saved solve segment and outcome:

- ``training_prompt``: the training-time scoring request, verbatim.
- ``user_followup``: a natural-language follow-up in a genuine multi-turn
  conversation.

Both paths use greedy decoding with a fixed seed, issue exactly one generation
per example at ``settings.rubric_max_tokens``, and never re-ask, impute, or
re-judge. Since there is no re-ask turn, ``ConfidenceParser.parse_reask`` is
not invoked here: tightened re-ask parsing (#252) governs re-asking scoring
flows (``ScoringSegmentRunner``, ``RubricScoringStrategy``). Both paired paths
already record analysis restarts or partial tags as ``ParseStatus.FAILED``
with ``confidence=None`` (never ``0.01``) and keep evaluating the batch.
The journals are
append-only with per-record flush, so an interrupted run resumes without
regenerating completed solves or path records. Existing journal provenance is
validated before reuse; a mismatch is refused instead of silently mixing runs.
"""

from __future__ import annotations

import json
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterator, Mapping, Sequence

from cygnus.adapters.datasets import (
    DatasetLoader,
    DatasetSpec,
    EvalExample,
)
from cygnus.adapters.eval import GenerationSettings, ModelSpec
from cygnus.adapters.generator import (
    ChatMessage,
    GenerationRequest,
    GenerationResponse,
    Generator,
)
from cygnus.adapters.judge import (
    CorrectnessJudge,
    JudgeCatalog,
    Judgement,
)
from cygnus.adapters.paired_records import (
    ConfidencePairing,
    ConfidenceRecord,
    JsonlRecordLog,
    PairedExample,
    QuestionIdentity,
    SolveSegmentRecord,
)
from cygnus.adapters.prompts import EvalPrompt, PaperPromptCatalog
from cygnus.evaluation.paired_confidence import (
    PairedConfidenceReporter,
    PathObservation,
    SolveIdentity,
)
from cygnus.health.bootstrap import BootstrapConfig
from cygnus.reward.confidence_paths import (
    ConfidenceRequest,
    ConfidenceRequestPath,
    ReflectiveTrainingPromptBuilder,
    StrictConfidenceParser,
    TrainingPromptRequestBuilder,
    UserFollowupRequestBuilder,
)
from cygnus.reward.model import ParseStatus, RolloutRecord
from cygnus.reward.reflective import ScoringTrainingGate

TRUNCATED_FAILURE = "truncated"
LENGTH_FINISH_REASON = "length"
REQUEST_PATH_ORDER = (
    ConfidenceRequestPath.TRAINING_PROMPT,
    ConfidenceRequestPath.USER_FOLLOWUP,
)


@dataclass(frozen=True)
class ConfidenceInterpretation:
    """One raw confidence response read under its request path's protocol."""

    confidence: float | None
    parse_status: ParseStatus
    parse_failure: str | None
    truncated: bool


class ConfidenceResponseInterpreter:
    """Reads a confidence response under the protocol of its request path.

    The training-prompt path reproduces the training-time scoring request, so
    it is judged by the same ``ScoringTrainingGate`` protocol the training arm
    uses: an ``<analysis>`` block with four numbered checks, one terminal
    confidence tag, and no truncation. The user-followup path carries no
    four-check rubric, so it uses the strict confidence parser only. Both
    paths never re-ask and never impute, so ``ConfidenceParser.parse_reask``
    does not apply to this interpreter; failed parses always yield
    ``confidence=None`` (never a number mined from prose or a partial tag).
    """

    def __init__(
        self,
        strict_parser: StrictConfidenceParser | None = None,
        training_gate: ScoringTrainingGate | None = None,
    ) -> None:
        self.strict_parser = strict_parser or StrictConfidenceParser()
        self.training_gate = training_gate or ScoringTrainingGate()

    def interpret(
        self,
        path: ConfidenceRequestPath,
        response: GenerationResponse,
    ) -> ConfidenceInterpretation:
        truncated = response.finish_reason == LENGTH_FINISH_REASON
        if path is ConfidenceRequestPath.TRAINING_PROMPT:
            return self._interpret_training(response.text, truncated)
        return self._interpret_followup(response.text, truncated)

    def _interpret_training(
        self, text: str, truncated: bool
    ) -> ConfidenceInterpretation:
        judgement = self.training_gate.judge(text, truncated=truncated)
        if judgement.accepted:
            return ConfidenceInterpretation(
                confidence=judgement.confidence,
                parse_status=ParseStatus.SUCCESS,
                parse_failure=None,
                truncated=False,
            )
        failure = judgement.failure_reason
        return ConfidenceInterpretation(
            confidence=None,
            parse_status=ParseStatus.FAILED,
            parse_failure=None if failure is None else failure.value,
            truncated=truncated,
        )

    def _interpret_followup(
        self, text: str, truncated: bool
    ) -> ConfidenceInterpretation:
        if truncated:
            return ConfidenceInterpretation(
                confidence=None,
                parse_status=ParseStatus.FAILED,
                parse_failure=TRUNCATED_FAILURE,
                truncated=True,
            )
        parsed = self.strict_parser.parse(text)
        return ConfidenceInterpretation(
            confidence=parsed.confidence,
            parse_status=(
                ParseStatus.SUCCESS
                if parsed.confidence is not None
                else ParseStatus.FAILED
            ),
            parse_failure=(
                None if parsed.failure is None else parsed.failure.value
            ),
            truncated=False,
        )


@dataclass(frozen=True)
class PendingSolve:
    """One raw solve generation, produced off the main thread."""

    model: ModelSpec
    dataset: DatasetSpec
    example: EvalExample
    response: GenerationResponse


@dataclass(frozen=True)
class PendingConfidence:
    """One confidence request and its raw generation, awaiting journalling."""

    model: ModelSpec
    dataset: DatasetSpec
    example: EvalExample
    solve: SolveSegmentRecord
    path: ConfidenceRequestPath
    request: ConfidenceRequest
    response: GenerationResponse


class PairedSummaryAssembler:
    """Builds the paired-confidence summary payload from saved records.

    The payload keeps the compact ``pairs`` view for compatibility and adds a
    ``report`` section produced by the inner paired-confidence reporter, plus
    per-path prompt provenance in ``metadata``.
    """

    def __init__(
        self, bootstrap_config: BootstrapConfig | None = None
    ) -> None:
        self.reporter = PairedConfidenceReporter()
        self.bootstrap_config = bootstrap_config or BootstrapConfig()

    def build(
        self,
        pairs: Sequence[PairedExample],
        models: Sequence[ModelSpec],
        datasets: Sequence[DatasetSpec],
        settings: GenerationSettings,
        resume: bool,
        run_metadata: Mapping[str, object] | None = None,
    ) -> dict[str, object]:
        solves, observations = self._inner_inputs(pairs, datasets)
        report = self.reporter.report(
            solves, observations, self.bootstrap_config
        )
        metadata: dict[str, object] = {
            "models": [asdict(model) for model in models],
            "datasets": [asdict(dataset) for dataset in datasets],
            "generation": asdict(settings),
            "request_paths": [path.value for path in REQUEST_PATH_ORDER],
            "resume": resume,
            "request_path_provenance": self._request_path_provenance(pairs),
        }
        if run_metadata is not None:
            metadata.update(run_metadata)
        return {
            "metadata": metadata,
            "pairing": {
                "total_pairs": len(pairs),
                "complete_pairs": sum(1 for pair in pairs if pair.complete),
                "missing_training_prompt": sum(
                    1 for pair in pairs if pair.training_prompt is None
                ),
                "missing_user_followup": sum(
                    1 for pair in pairs if pair.user_followup is None
                ),
            },
            "pairs": [pair.summary_dict() for pair in pairs],
            "report": report.as_dict(),
        }

    def _inner_inputs(
        self,
        pairs: Sequence[PairedExample],
        datasets: Sequence[DatasetSpec],
    ) -> tuple[list[SolveIdentity], list[PathObservation]]:
        domains = {dataset.name: dataset.domain for dataset in datasets}
        solves: list[SolveIdentity] = []
        observations: list[PathObservation] = []
        for pair in pairs:
            identity = SolveIdentity(
                model=pair.model,
                dataset=pair.dataset,
                domain=domains.get(pair.dataset, "unknown"),
                example_id=pair.example_id,
                question_hash=pair.question_hash,
                outcome=pair.outcome,
            )
            solves.append(identity)
            for record in (pair.training_prompt, pair.user_followup):
                if record is None:
                    continue
                observations.append(
                    PathObservation(
                        identity=identity,
                        path=record.request_path,
                        confidence=record.confidence,
                        parse_failed=record.parse_status is ParseStatus.FAILED,
                        truncated=record.truncated,
                    )
                )
        return solves, observations

    def _request_path_provenance(
        self, pairs: Sequence[PairedExample]
    ) -> list[dict[str, object]]:
        provenance: list[dict[str, object]] = []
        for path in REQUEST_PATH_ORDER:
            records = [
                record
                for record in (pair.record(path) for pair in pairs)
                if record is not None
            ]
            versions = sorted(
                {record.rubric_version for record in records},
                key=lambda version: "" if version is None else version,
            )
            if not records:
                rubric_version: object = None
            elif len(versions) == 1:
                rubric_version = versions[0]
            else:
                rubric_version = versions
            prompt_hashes = sorted({record.prompt_hash for record in records})
            provenance.append(
                {
                    "request_path": path.value,
                    "rubric_version": rubric_version,
                    "prompt_hashes": prompt_hashes,
                    "prompt_hash_count": len(prompt_hashes),
                    "confidence_targets": sorted(
                        {record.confidence_target for record in records}
                    ),
                }
            )
        return provenance


class PairedEvaluationRun:
    """Generates saved solves once, then runs both confidence paths."""

    def __init__(
        self,
        generator: Generator,
        judge_catalog: JudgeCatalog,
        prompt_catalog: PaperPromptCatalog,
        output_dir: str | Path,
        training_prompt_builder: TrainingPromptRequestBuilder | None = None,
        confidence_parser: StrictConfidenceParser | None = None,
        bootstrap_config: BootstrapConfig | None = None,
        saved_training_solve: bool = False,
    ) -> None:
        self.generator = generator
        self.judge_catalog = judge_catalog
        self.prompt_catalog = prompt_catalog
        self.training_prompt_builder = (
            training_prompt_builder or ReflectiveTrainingPromptBuilder()
        )
        output_dir = Path(output_dir)
        self.confidence_interpreter = ConfidenceResponseInterpreter(
            strict_parser=confidence_parser
        )
        self.solve_log = JsonlRecordLog(
            output_dir / "solve_segments.jsonl"
        )
        self.confidence_log = JsonlRecordLog(
            output_dir / "confidence_records.jsonl"
        )
        self.request_audit_log = JsonlRecordLog(
            output_dir / "request_audit.jsonl"
        )
        self.bootstrap_config = bootstrap_config or BootstrapConfig()
        self.saved_training_solve = bool(saved_training_solve)

    @property
    def output_dir(self) -> Path:
        return self.solve_log.path.parent

    @property
    def summary_path(self) -> Path:
        return self.output_dir / "summary.json"

    def run(
        self,
        models: Sequence[ModelSpec],
        datasets: Sequence[DatasetSpec],
        dataset_loader: DatasetLoader,
        settings: GenerationSettings,
        resume: bool = True,
        run_metadata: Mapping[str, object] | None = None,
        concurrency: int = 1,
    ) -> list[PairedExample]:
        self._validate_settings(settings)
        if concurrency < 1:
            raise ValueError("concurrency must be at least 1")
        examples_by_dataset = {
            dataset.name: dataset_loader.load(
                dataset, limit=dataset.limit
            )
            for dataset in datasets
        }
        if not resume:
            self.request_audit_log.reset()
        if resume:
            stored_solves = [
                SolveSegmentRecord.from_dict(payload)
                for payload in self.solve_log.load()
            ]
            stored_confidences = [
                ConfidenceRecord.from_dict(payload)
                for payload in self.confidence_log.load()
            ]
        else:
            self.solve_log.reset()
            self.confidence_log.reset()
            stored_solves = []
            stored_confidences = []

        self._validate_provenance(
            stored_solves,
            stored_confidences,
            models,
            datasets,
            examples_by_dataset,
            settings,
        )
        solves = {
            (record.model, record.dataset, record.example_id): record
            for record in stored_solves
        }
        confidences = {
            (
                record.model,
                record.dataset,
                record.example_id,
                record.request_path,
            ): record
            for record in stored_confidences
        }

        pairs: list[PairedExample] = []
        for model in models:
            prompt = self.prompt_catalog.eval_prompt(model.prompt_name)
            for dataset in datasets:
                judge = self.judge_catalog.judge_for(dataset.correctness)
                examples = examples_by_dataset[dataset.name]
                if concurrency == 1:
                    for example in examples:
                        key = (model.name, dataset.name, example.example_id)
                        if key not in solves:
                            self._record_solve(
                                self._generate_solve_pending(
                                    model,
                                    dataset,
                                    example,
                                    prompt,
                                    settings,
                                ),
                                judge,
                                settings,
                                solves,
                            )
                        for path in REQUEST_PATH_ORDER:
                            if (*key, path) in confidences:
                                continue
                            self._record_confidence(
                                self._generate_confidence_pending(
                                    model,
                                    dataset,
                                    example,
                                    solves[key],
                                    path,
                                    prompt,
                                    settings,
                                ),
                                settings,
                                confidences,
                            )
                else:
                    for pending in self._pending_solves(
                        model,
                        dataset,
                        examples,
                        prompt,
                        solves,
                        settings,
                        concurrency,
                    ):
                        self._record_solve(
                            pending, judge, settings, solves
                        )
                    for pending in self._pending_confidences(
                        model,
                        dataset,
                        examples,
                        prompt,
                        solves,
                        confidences,
                        settings,
                        concurrency,
                    ):
                        self._record_confidence(
                            pending, settings, confidences
                        )
                pairs = ConfidencePairing().pair(
                    list(solves.values()), list(confidences.values())
                )
                self._write_summary(
                    pairs,
                    models,
                    datasets,
                    settings,
                    resume,
                    run_metadata,
                )
        return pairs

    def _record_solve(
        self,
        pending: PendingSolve,
        judge: CorrectnessJudge,
        settings: GenerationSettings,
        solves: dict[tuple[str, str, str], SolveSegmentRecord],
    ) -> None:
        judgement = judge.judge(
            pending.example.question,
            pending.example.gold_answer,
            pending.response.text,
        )
        solve = self._solve_record(
            pending.model,
            pending.dataset,
            pending.example,
            pending.response,
            judgement,
            settings,
        )
        self.solve_log.append(solve.as_dict())
        solves[(solve.model, solve.dataset, solve.example_id)] = solve

    def _record_confidence(
        self,
        pending: PendingConfidence,
        settings: GenerationSettings,
        confidences: dict[
            tuple[str, str, str, ConfidenceRequestPath], ConfidenceRecord
        ],
    ) -> None:
        record = self._confidence_record(pending, settings)
        self.confidence_log.append(record.as_dict())
        self.request_audit_log.append(self._request_audit(pending, record))
        confidences[
            (
                record.model,
                record.dataset,
                record.example_id,
                record.request_path,
            )
        ] = record

    def _pending_solves(
        self,
        model: ModelSpec,
        dataset: DatasetSpec,
        examples: Sequence[EvalExample],
        prompt: EvalPrompt,
        solves: Mapping[tuple[str, str, str], SolveSegmentRecord],
        settings: GenerationSettings,
        concurrency: int,
    ) -> Iterator[PendingSolve]:
        """Yield raw solve generations for one dataset in dataset order.

        Generation runs in a thread pool; judgement and journalling stay on
        the calling thread because math-verify's timeout uses
        ``signal.alarm``, which only works in the main thread. Each solve is
        yielded as soon as it is ready so an interrupted run keeps the solves
        it already journalled.
        """
        missing = [
            example
            for example in examples
            if (model.name, dataset.name, example.example_id) not in solves
        ]
        with ThreadPoolExecutor(max_workers=concurrency) as executor:
            futures: list[Future[PendingSolve]] = [
                executor.submit(
                    self._generate_solve_pending,
                    model,
                    dataset,
                    example,
                    prompt,
                    settings,
                )
                for example in missing
            ]
            completed = 0
            try:
                for future in futures:
                    yield future.result()
                    completed += 1
            finally:
                self._cancel_pending(futures[completed:])

    def _pending_confidences(
        self,
        model: ModelSpec,
        dataset: DatasetSpec,
        examples: Sequence[EvalExample],
        prompt: EvalPrompt,
        solves: Mapping[tuple[str, str, str], SolveSegmentRecord],
        confidences: Mapping[
            tuple[str, str, str, ConfidenceRequestPath], ConfidenceRecord
        ],
        settings: GenerationSettings,
        concurrency: int,
    ) -> Iterator[PendingConfidence]:
        """Yield raw confidence generations for one dataset in dataset order.

        Each ``(example, request path)`` pair is one unit of work, so results
        are journalled in dataset order even when generations finish out of
        order in the thread pool.
        """
        work: list[
            tuple[EvalExample, SolveSegmentRecord, ConfidenceRequestPath]
        ] = []
        for example in examples:
            key = (model.name, dataset.name, example.example_id)
            solve = solves[key]
            for path in REQUEST_PATH_ORDER:
                if (*key, path) in confidences:
                    continue
                work.append((example, solve, path))
        with ThreadPoolExecutor(max_workers=concurrency) as executor:
            futures: list[Future[PendingConfidence]] = [
                executor.submit(
                    self._generate_confidence_pending,
                    model,
                    dataset,
                    example,
                    solve,
                    path,
                    prompt,
                    settings,
                )
                for example, solve, path in work
            ]
            completed = 0
            try:
                for future in futures:
                    yield future.result()
                    completed += 1
            finally:
                self._cancel_pending(futures[completed:])

    @staticmethod
    def _cancel_pending(
        futures: Sequence[Future[object]],
    ) -> None:
        for future in futures:
            future.cancel()

    def _generate_solve_pending(
        self,
        model: ModelSpec,
        dataset: DatasetSpec,
        example: EvalExample,
        prompt: EvalPrompt,
        settings: GenerationSettings,
    ) -> PendingSolve:
        response = self.generator.generate(
            GenerationRequest(
                messages=prompt.messages(example.question),
                temperature=settings.temperature,
                max_tokens=settings.max_tokens,
                seed=settings.seed,
            )
        )
        return PendingSolve(
            model=model,
            dataset=dataset,
            example=example,
            response=response,
        )

    def _generate_confidence_pending(
        self,
        model: ModelSpec,
        dataset: DatasetSpec,
        example: EvalExample,
        solve: SolveSegmentRecord,
        path: ConfidenceRequestPath,
        prompt: EvalPrompt,
        settings: GenerationSettings,
    ) -> PendingConfidence:
        rollout = RolloutRecord(
            rollout_id=example.example_id,
            group_id=dataset.name,
            question=solve.question,
            solve_segment=solve.solve_segment,
            gold_answer=solve.gold_answer,
        )
        request = self._request_for_path(
            path, rollout, prompt.system_prompt
        )
        response = self.generator.generate(
            GenerationRequest(
                messages=tuple(
                    ChatMessage(role=turn.role, content=turn.content)
                    for turn in request.messages
                ),
                temperature=settings.temperature,
                max_tokens=settings.rubric_max_tokens,
                seed=settings.seed,
            )
        )
        return PendingConfidence(
            model=model,
            dataset=dataset,
            example=example,
            solve=solve,
            path=path,
            request=request,
            response=response,
        )

    @staticmethod
    def _request_audit(
        pending: PendingConfidence, record: ConfidenceRecord
    ) -> dict[str, object]:
        settings = {
            "temperature": record.temperature,
            "top_p": 1.0,
            "max_tokens": record.max_tokens,
            "seed": record.seed,
        }
        return {
            "model": pending.model.name,
            "model_id": pending.model.model_id,
            "dataset": pending.dataset.name,
            "example_id": pending.example.example_id,
            "question_hash": pending.solve.question_hash,
            "request_path": pending.path.value,
            "messages": [
                {"role": turn.role, "content": turn.content}
                for turn in pending.request.messages
            ],
            **settings,
            "finish_reason": record.finish_reason,
            "response": record.response,
            "parse_status": record.parse_status.value,
            "parse_failure": record.parse_failure,
            "confidence": record.confidence,
            "truncated": record.truncated,
            "saved_solve_rollout_key": (
                pending.solve.saved_training_provenance or {}
            ).get("rollout_key"),
        }

    @staticmethod
    def _validate_settings(settings: GenerationSettings) -> None:
        if settings.temperature != 0.0:
            raise ValueError(
                "paired confidence evaluation requires greedy decoding "
                f"(temperature=0), got {settings.temperature!r}"
            )
        if settings.seed is None:
            raise ValueError(
                "paired confidence evaluation requires a fixed seed"
            )

    def _validate_provenance(
        self,
        stored_solves: Sequence[SolveSegmentRecord],
        stored_confidences: Sequence[ConfidenceRecord],
        models: Sequence[ModelSpec],
        datasets: Sequence[DatasetSpec],
        examples_by_dataset: Mapping[str, Sequence[EvalExample]],
        settings: GenerationSettings,
    ) -> None:
        models_by_name = {model.name: model for model in models}
        dataset_names = {dataset.name for dataset in datasets}
        examples_by_key = {
            (dataset_name, example.example_id): example
            for dataset_name, examples in examples_by_dataset.items()
            for example in examples
        }
        solves_by_key: dict[tuple[str, str, str], SolveSegmentRecord] = {}
        for solve in stored_solves:
            key = (solve.model, solve.dataset, solve.example_id)
            if key in solves_by_key:
                raise ValueError(
                    f"duplicate solve segment record for {key!r}"
                )
            model = models_by_name.get(solve.model)
            if model is None:
                raise ValueError(
                    f"stored solve segment references unknown model "
                    f"{solve.model!r}"
                )
            if solve.dataset not in dataset_names:
                raise ValueError(
                    f"stored solve segment references unknown dataset "
                    f"{solve.dataset!r}"
                )
            if solve.model_id != model.model_id:
                raise ValueError(
                    f"stored solve segment model_id {solve.model_id!r} does "
                    f"not match configured model_id {model.model_id!r} for "
                    f"{solve.model!r}"
                )
            imported_training_solve = (
                self.saved_training_solve
                and solve.saved_training_provenance is not None
            )
            if imported_training_solve:
                if not (
                    solve.temperature == 0.7
                    and solve.max_tokens == 4096
                    and solve.seed == 43
                ):
                    raise ValueError(
                        "saved training solve must preserve rollout decoding "
                        "temperature=0.7, max_tokens=4096 and seed=43"
                    )
            elif (
                solve.temperature != settings.temperature
                or solve.max_tokens != settings.max_tokens
                or solve.seed != settings.seed
            ):
                raise ValueError(
                    "stored solve segment decoding does not match the "
                    f"configured decoding for {key!r}: temperature, "
                    "max_tokens, or seed differs"
                )
            example = examples_by_key.get((solve.dataset, solve.example_id))
            if example is None:
                raise ValueError(
                    f"stored solve segment {key!r} does not match any loaded "
                    "example"
                )
            if solve.question != example.question:
                raise ValueError(
                    f"stored solve segment {key!r} question does not match "
                    "the loaded example"
                )
            if solve.question_hash != QuestionIdentity(solve.question).digest:
                raise ValueError(
                    f"stored solve segment {key!r} has an inconsistent "
                    "question_hash"
                )
            solves_by_key[key] = solve

        seen_paths: set[
            tuple[str, str, str, ConfidenceRequestPath]
        ] = set()
        for record in stored_confidences:
            key = (record.model, record.dataset, record.example_id)
            path_key = (*key, record.request_path)
            if path_key in seen_paths:
                raise ValueError(
                    "duplicate confidence record for "
                    f"{key!r} ({record.request_path.value})"
                )
            seen_paths.add(path_key)
            solve = solves_by_key.get(key)
            if solve is None:
                raise ValueError(
                    "stored confidence record has no saved solve segment for "
                    f"{key!r} ({record.request_path.value})"
                )
            if record.question_hash != solve.question_hash:
                raise ValueError(
                    "stored confidence record question_hash does not match "
                    f"the saved solve segment for {key!r} "
                    f"({record.request_path.value})"
                )
            if record.model_id != solve.model_id:
                raise ValueError(
                    "stored confidence record model_id does not match the "
                    f"saved solve segment for {key!r} "
                    f"({record.request_path.value})"
                )
            if (
                record.temperature != settings.temperature
                or record.max_tokens != settings.rubric_max_tokens
                or record.seed != settings.seed
            ):
                raise ValueError(
                    "stored confidence record decoding does not match the "
                    f"configured decoding for {key!r} "
                    f"({record.request_path.value}): temperature, "
                    "max_tokens, or seed differs"
                )
            model = models_by_name[record.model]
            prompt = self.prompt_catalog.eval_prompt(model.prompt_name)
            rollout = RolloutRecord(
                rollout_id=record.example_id,
                group_id=record.dataset,
                question=solve.question,
                solve_segment=solve.solve_segment,
                gold_answer=solve.gold_answer,
            )
            expected = self._request_for_path(
                record.request_path, rollout, prompt.system_prompt
            )
            if (
                expected.rubric_version != record.rubric_version
                or expected.prompt_hash != record.prompt_hash
            ):
                raise ValueError(
                    "stored confidence record prompt provenance does not "
                    f"match the current prompt for {key!r} "
                    f"({record.request_path.value}): rubric_version or "
                    "prompt_hash differs"
                )

    def _request_for_path(
        self,
        path: ConfidenceRequestPath,
        record: RolloutRecord,
        system_prompt: str,
    ) -> ConfidenceRequest:
        if path is ConfidenceRequestPath.TRAINING_PROMPT:
            request = self.training_prompt_builder.build(record)
        else:
            request = UserFollowupRequestBuilder().build(
                record, system_prompt
            )
        if request.path is not path:
            raise ValueError(
                f"request builder returned path {request.path.value!r} for "
                f"requested path {path.value!r}"
            )
        return request

    def _solve_record(
        self,
        model: ModelSpec,
        dataset: DatasetSpec,
        example: EvalExample,
        response: GenerationResponse,
        judgement: Judgement,
        settings: GenerationSettings,
    ) -> SolveSegmentRecord:
        return SolveSegmentRecord(
            model=model.name,
            model_id=model.model_id,
            dataset=dataset.name,
            example_id=example.example_id,
            question=example.question,
            question_hash=QuestionIdentity(example.question).digest,
            gold_answer=example.gold_answer,
            solve_segment=response.text,
            outcome=int(judgement.correct),
            judge_status=judgement.status,
            candidate_answer=judgement.candidate_answer,
            finish_reason=response.finish_reason,
            truncated=response.finish_reason == LENGTH_FINISH_REASON,
            temperature=settings.temperature,
            max_tokens=settings.max_tokens,
            seed=settings.seed,
        )

    def _confidence_record(
        self,
        pending: PendingConfidence,
        settings: GenerationSettings,
    ) -> ConfidenceRecord:
        interpretation = self.confidence_interpreter.interpret(
            pending.path, pending.response
        )
        return ConfidenceRecord(
            model=pending.model.name,
            model_id=pending.model.model_id,
            dataset=pending.dataset.name,
            example_id=pending.example.example_id,
            question_hash=pending.solve.question_hash,
            request_path=pending.request.path,
            rubric_version=pending.request.rubric_version,
            prompt_hash=pending.request.prompt_hash,
            confidence_target=pending.request.confidence_target,
            confidence=interpretation.confidence,
            parse_status=interpretation.parse_status,
            parse_failure=interpretation.parse_failure,
            truncated=interpretation.truncated,
            finish_reason=pending.response.finish_reason,
            response=pending.response.text,
            temperature=settings.temperature,
            max_tokens=settings.rubric_max_tokens,
            seed=settings.seed,
        )

    def _write_summary(
        self,
        pairs: Sequence[PairedExample],
        models: Sequence[ModelSpec],
        datasets: Sequence[DatasetSpec],
        settings: GenerationSettings,
        resume: bool,
        run_metadata: Mapping[str, object] | None,
    ) -> None:
        payload = PairedSummaryAssembler(self.bootstrap_config).build(
            pairs,
            models,
            datasets,
            settings,
            resume,
            run_metadata,
        )
        self.summary_path.parent.mkdir(parents=True, exist_ok=True)
        with self.summary_path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
