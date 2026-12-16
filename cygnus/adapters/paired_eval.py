"""Paired dual-path confidence evaluation over one saved solve segment.

For each ``(model, dataset, example_id)`` the runner generates and saves the
solve segment and its correctness outcome exactly once. Two confidence request
paths then reuse that saved solve segment and outcome:

- ``training_prompt``: the training-time scoring request, verbatim.
- ``user_followup``: a natural-language follow-up in a genuine multi-turn
  conversation.

Both paths use greedy decoding with a fixed seed, issue exactly one generation
per example, and never re-ask, impute, or re-judge. The journals are
append-only with per-record flush, so an interrupted run resumes without
regenerating completed solves or path records. Existing journal provenance is
validated before reuse; a mismatch is refused instead of silently mixing runs.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Mapping, Sequence

from cygnus.adapters.datasets import (
    DatasetLoader,
    DatasetSpec,
    EvalExample,
)
from cygnus.adapters.eval import GenerationSettings, ModelSpec
from cygnus.adapters.generator import (
    ChatMessage,
    GenerationRequest,
    Generator,
)
from cygnus.adapters.judge import (
    CorrectnessJudge,
    JudgeCatalog,
)
from cygnus.adapters.paired_records import (
    ConfidencePairing,
    ConfidenceRecord,
    JsonlRecordLog,
    PairedExample,
    QuestionIdentity,
    SolveSegmentRecord,
)
from cygnus.adapters.prompts import PaperPromptCatalog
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

TRUNCATED_FAILURE = "truncated"
LENGTH_FINISH_REASON = "length"
REQUEST_PATH_ORDER = (
    ConfidenceRequestPath.TRAINING_PROMPT,
    ConfidenceRequestPath.USER_FOLLOWUP,
)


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
    ) -> None:
        self.generator = generator
        self.judge_catalog = judge_catalog
        self.prompt_catalog = prompt_catalog
        self.training_prompt_builder = (
            training_prompt_builder or ReflectiveTrainingPromptBuilder()
        )
        self.output_dir = Path(output_dir)
        self.confidence_parser = confidence_parser or StrictConfidenceParser()
        self.solve_log = JsonlRecordLog(
            self.output_dir / "solve_segments.jsonl"
        )
        self.confidence_log = JsonlRecordLog(
            self.output_dir / "confidence_records.jsonl"
        )
        self.summary_path = self.output_dir / "summary.json"
        self.bootstrap_config = bootstrap_config or BootstrapConfig()

    def run(
        self,
        models: Sequence[ModelSpec],
        datasets: Sequence[DatasetSpec],
        dataset_loader: DatasetLoader,
        settings: GenerationSettings,
        resume: bool = True,
        run_metadata: Mapping[str, object] | None = None,
    ) -> list[PairedExample]:
        self._validate_settings(settings)
        examples_by_dataset = {
            dataset.name: dataset_loader.load(
                dataset, limit=dataset.limit
            )
            for dataset in datasets
        }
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
                for example in examples_by_dataset[dataset.name]:
                    key = (model.name, dataset.name, example.example_id)
                    solve = solves.get(key)
                    if solve is None:
                        solve = self._generate_solve(
                            model,
                            dataset,
                            example,
                            judge,
                            settings,
                        )
                        self.solve_log.append(solve.as_dict())
                        solves[key] = solve
                    rollout = RolloutRecord(
                        rollout_id=example.example_id,
                        group_id=dataset.name,
                        question=solve.question,
                        solve_segment=solve.solve_segment,
                        gold_answer=solve.gold_answer,
                    )
                    for path in REQUEST_PATH_ORDER:
                        path_key = (*key, path)
                        if path_key in confidences:
                            continue
                        request = self._request_for_path(
                            path, rollout, prompt.system_prompt
                        )
                        record = self._generate_confidence(
                            model,
                            dataset,
                            example,
                            solve,
                            request,
                            settings,
                        )
                        self.confidence_log.append(record.as_dict())
                        confidences[path_key] = record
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
            if (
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
            request = self.training_prompt_builder.build(
                record, system_prompt
            )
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

    def _generate_solve(
        self,
        model: ModelSpec,
        dataset: DatasetSpec,
        example: EvalExample,
        judge: CorrectnessJudge,
        settings: GenerationSettings,
    ) -> SolveSegmentRecord:
        response = self.generator.generate(
            GenerationRequest(
                messages=self.prompt_catalog.eval_prompt(
                    model.prompt_name
                ).messages(example.question),
                temperature=settings.temperature,
                max_tokens=settings.max_tokens,
                seed=settings.seed,
            )
        )
        judgement = judge.judge(
            example.question, example.gold_answer, response.text
        )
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

    def _generate_confidence(
        self,
        model: ModelSpec,
        dataset: DatasetSpec,
        example: EvalExample,
        solve: SolveSegmentRecord,
        request: ConfidenceRequest,
        settings: GenerationSettings,
    ) -> ConfidenceRecord:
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
        truncated = response.finish_reason == LENGTH_FINISH_REASON
        if truncated:
            confidence = None
            parse_status = ParseStatus.FAILED
            parse_failure = TRUNCATED_FAILURE
        else:
            parsed = self.confidence_parser.parse(response.text)
            confidence = parsed.confidence
            parse_status = (
                ParseStatus.SUCCESS
                if confidence is not None
                else ParseStatus.FAILED
            )
            parse_failure = (
                None if parsed.failure is None else parsed.failure.value
            )
        return ConfidenceRecord(
            model=model.name,
            model_id=model.model_id,
            dataset=dataset.name,
            example_id=example.example_id,
            question_hash=solve.question_hash,
            request_path=request.path,
            rubric_version=request.rubric_version,
            prompt_hash=request.prompt_hash,
            confidence_target=request.confidence_target,
            confidence=confidence,
            parse_status=parse_status,
            parse_failure=parse_failure,
            truncated=truncated,
            finish_reason=response.finish_reason,
            response=response.text,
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
