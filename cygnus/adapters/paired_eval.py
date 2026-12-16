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

import hashlib
import json
from dataclasses import asdict, dataclass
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
    JudgeStatus,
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
    StrictConfidenceParser,
    TrainingPromptRequestBuilder,
    build_user_followup_request,
)
from cygnus.reward.model import ParseStatus, RolloutRecord

TRUNCATED_FAILURE = "truncated"
LENGTH_FINISH_REASON = "length"
REQUEST_PATH_ORDER = (
    ConfidenceRequestPath.TRAINING_PROMPT,
    ConfidenceRequestPath.USER_FOLLOWUP,
)


def question_hash(question: str) -> str:
    """Stable identity of one question independent of dataset row order."""
    return hashlib.sha256(question.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class SolveSegmentRecord:
    """One saved solve segment and its correctness outcome."""

    model: str
    model_id: str
    dataset: str
    example_id: str
    question: str
    question_hash: str
    gold_answer: str
    solve_segment: str
    outcome: int
    judge_status: JudgeStatus
    candidate_answer: str | None
    finish_reason: str | None
    truncated: bool
    temperature: float
    max_tokens: int
    seed: int | None

    def as_dict(self) -> dict[str, object]:
        return {
            "model": self.model,
            "model_id": self.model_id,
            "dataset": self.dataset,
            "example_id": self.example_id,
            "question": self.question,
            "question_hash": self.question_hash,
            "gold_answer": self.gold_answer,
            "solve_segment": self.solve_segment,
            "outcome": self.outcome,
            "judge_status": self.judge_status.value,
            "candidate_answer": self.candidate_answer,
            "finish_reason": self.finish_reason,
            "truncated": self.truncated,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "seed": self.seed,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> "SolveSegmentRecord":
        return cls(
            model=str(payload["model"]),
            model_id=str(payload["model_id"]),
            dataset=str(payload["dataset"]),
            example_id=str(payload["example_id"]),
            question=str(payload["question"]),
            question_hash=str(payload["question_hash"]),
            gold_answer=str(payload["gold_answer"]),
            solve_segment=str(payload["solve_segment"]),
            outcome=int(payload["outcome"]),
            judge_status=JudgeStatus(str(payload["judge_status"])),
            candidate_answer=_optional_str(payload.get("candidate_answer")),
            finish_reason=_optional_str(payload.get("finish_reason")),
            truncated=bool(payload["truncated"]),
            temperature=float(payload["temperature"]),
            max_tokens=int(payload["max_tokens"]),
            seed=_optional_int(payload.get("seed")),
        )


@dataclass(frozen=True)
class ConfidenceRecord:
    """One confidence generation for one saved solve segment and path."""

    model: str
    model_id: str
    dataset: str
    example_id: str
    question_hash: str
    request_path: ConfidenceRequestPath
    rubric_version: str | None
    prompt_hash: str
    confidence_target: str
    confidence: float | None
    parse_status: ParseStatus
    parse_failure: str | None
    truncated: bool
    finish_reason: str | None
    response: str
    temperature: float
    max_tokens: int
    seed: int | None

    def as_dict(self) -> dict[str, object]:
        return {
            "model": self.model,
            "model_id": self.model_id,
            "dataset": self.dataset,
            "example_id": self.example_id,
            "question_hash": self.question_hash,
            "request_path": self.request_path.value,
            "rubric_version": self.rubric_version,
            "prompt_hash": self.prompt_hash,
            "confidence_target": self.confidence_target,
            "confidence": self.confidence,
            "parse_status": self.parse_status.value,
            "parse_failure": self.parse_failure,
            "truncated": self.truncated,
            "finish_reason": self.finish_reason,
            "response": self.response,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "seed": self.seed,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> "ConfidenceRecord":
        return cls(
            model=str(payload["model"]),
            model_id=str(payload["model_id"]),
            dataset=str(payload["dataset"]),
            example_id=str(payload["example_id"]),
            question_hash=str(payload["question_hash"]),
            request_path=ConfidenceRequestPath(str(payload["request_path"])),
            rubric_version=_optional_str(payload.get("rubric_version")),
            prompt_hash=str(payload["prompt_hash"]),
            confidence_target=str(payload["confidence_target"]),
            confidence=(
                None
                if payload.get("confidence") is None
                else float(payload["confidence"])
            ),
            parse_status=ParseStatus(str(payload["parse_status"])),
            parse_failure=_optional_str(payload.get("parse_failure")),
            truncated=bool(payload["truncated"]),
            finish_reason=_optional_str(payload.get("finish_reason")),
            response=str(payload["response"]),
            temperature=float(payload["temperature"]),
            max_tokens=int(payload["max_tokens"]),
            seed=_optional_int(payload.get("seed")),
        )


@dataclass(frozen=True)
class PairedExample:
    """One saved solve segment with both confidence paths, missing ones kept."""

    model: str
    dataset: str
    example_id: str
    question_hash: str
    outcome: int
    solve_segment: str
    training_prompt: ConfidenceRecord | None
    user_followup: ConfidenceRecord | None

    @property
    def complete(self) -> bool:
        return self.training_prompt is not None and self.user_followup is not None

    @property
    def missing_paths(self) -> tuple[ConfidenceRequestPath, ...]:
        missing = []
        if self.training_prompt is None:
            missing.append(ConfidenceRequestPath.TRAINING_PROMPT)
        if self.user_followup is None:
            missing.append(ConfidenceRequestPath.USER_FOLLOWUP)
        return tuple(missing)

    def record(
        self, path: ConfidenceRequestPath
    ) -> ConfidenceRecord | None:
        if path is ConfidenceRequestPath.TRAINING_PROMPT:
            return self.training_prompt
        return self.user_followup

    def summary_dict(self) -> dict[str, object]:
        """A compact pairing view for ``summary.json`` without response text."""
        return {
            "model": self.model,
            "dataset": self.dataset,
            "example_id": self.example_id,
            "question_hash": self.question_hash,
            "outcome": self.outcome,
            "training_prompt": _confidence_summary(self.training_prompt),
            "user_followup": _confidence_summary(self.user_followup),
        }


def _confidence_summary(
    record: ConfidenceRecord | None,
) -> dict[str, object] | None:
    if record is None:
        return None
    return {
        "present": True,
        "request_path": record.request_path.value,
        "rubric_version": record.rubric_version,
        "prompt_hash": record.prompt_hash,
        "confidence": record.confidence,
        "parse_status": record.parse_status.value,
        "parse_failure": record.parse_failure,
        "truncated": record.truncated,
    }


def _optional_str(value: object) -> str | None:
    return None if value is None else str(value)


def _optional_int(value: object) -> int | None:
    return None if value is None else int(value)


class JsonlRecordLog:
    """Append-only JSONL journal that skips a torn final line on load."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)

    def append(self, payload: Mapping[str, object]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(dict(payload), ensure_ascii=False) + "\n")
            handle.flush()

    def load(self) -> list[dict[str, object]]:
        if not self.path.exists():
            return []
        payloads: list[dict[str, object]] = []
        with self.path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                try:
                    payload = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(payload, dict):
                    payloads.append(payload)
        return payloads

    def reset(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text("", encoding="utf-8")


def pair_confidence_records(
    solve_records: Sequence[SolveSegmentRecord],
    confidence_records: Sequence[ConfidenceRecord],
) -> list[PairedExample]:
    """Pair both confidence paths to their saved solve segment by identity.

    Missing path records stay ``None``; nothing is dropped or fabricated.
    A confidence record that does not match a saved solve segment raises.
    """
    solves: dict[tuple[str, str, str], SolveSegmentRecord] = {}
    for solve in solve_records:
        key = (solve.model, solve.dataset, solve.example_id)
        if key in solves:
            raise ValueError(
                f"duplicate solve segment record for {key!r}"
            )
        solves[key] = solve

    by_path: dict[
        tuple[str, str, str, ConfidenceRequestPath], ConfidenceRecord
    ] = {}
    for record in confidence_records:
        key = (record.model, record.dataset, record.example_id)
        solve = solves.get(key)
        if solve is None:
            raise ValueError(
                "confidence record has no saved solve segment for "
                f"{key!r} ({record.request_path.value})"
            )
        if record.question_hash != solve.question_hash:
            raise ValueError(
                "confidence record question_hash does not match the saved "
                f"solve segment for {key!r} ({record.request_path.value})"
            )
        if record.model_id != solve.model_id:
            raise ValueError(
                "confidence record model_id does not match the saved solve "
                f"segment for {key!r} ({record.request_path.value})"
            )
        path_key = (*key, record.request_path)
        if path_key in by_path:
            raise ValueError(
                "duplicate confidence record for "
                f"{key!r} ({record.request_path.value})"
            )
        by_path[path_key] = record

    pairs: list[PairedExample] = []
    for solve in solve_records:
        key = (solve.model, solve.dataset, solve.example_id)
        pairs.append(
            PairedExample(
                model=solve.model,
                dataset=solve.dataset,
                example_id=solve.example_id,
                question_hash=solve.question_hash,
                outcome=solve.outcome,
                solve_segment=solve.solve_segment,
                training_prompt=by_path.get(
                    (*key, ConfidenceRequestPath.TRAINING_PROMPT)
                ),
                user_followup=by_path.get(
                    (*key, ConfidenceRequestPath.USER_FOLLOWUP)
                ),
            )
        )
    return pairs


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
        training_prompt_builder: TrainingPromptRequestBuilder,
        output_dir: str | Path,
        confidence_parser: StrictConfidenceParser | None = None,
        bootstrap_config: BootstrapConfig | None = None,
    ) -> None:
        self.generator = generator
        self.judge_catalog = judge_catalog
        self.prompt_catalog = prompt_catalog
        self.training_prompt_builder = training_prompt_builder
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
                pairs = pair_confidence_records(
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
            if solve.question_hash != question_hash(solve.question):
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
            request = build_user_followup_request(record, system_prompt)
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
            question_hash=question_hash(example.question),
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
