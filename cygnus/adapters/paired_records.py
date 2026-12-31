"""Saved records, journals, and pairing for paired confidence evaluation.

The paired evaluation writes two append-only JSONL journals: one saved solve
segment per ``(model, dataset, example_id)`` and one confidence record per
``(model, dataset, example_id, request_path)``. This module owns those record
types, their JSONL journal, and the identity pairing that keeps missing paths
as missing instead of dropping or fabricating them.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

from cygnus.adapters.judge import JudgeStatus
from cygnus.reward.confidence_paths import ConfidenceRequestPath
from cygnus.reward.model import ParseStatus


class QuestionIdentity:
    """Stable identity of one question independent of dataset row order."""

    def __init__(self, question: str) -> None:
        self.question = question
        self.digest = hashlib.sha256(question.encode("utf-8")).hexdigest()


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
    saved_training_provenance: Mapping[str, object] | None = None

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
            "saved_training_provenance": (
                None
                if self.saved_training_provenance is None
                else dict(self.saved_training_provenance)
            ),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> "SolveSegmentRecord":
        candidate_answer = payload.get("candidate_answer")
        finish_reason = payload.get("finish_reason")
        seed = payload.get("seed")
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
            candidate_answer=(
                None if candidate_answer is None else str(candidate_answer)
            ),
            finish_reason=(
                None if finish_reason is None else str(finish_reason)
            ),
            truncated=bool(payload["truncated"]),
            temperature=float(payload["temperature"]),
            max_tokens=int(payload["max_tokens"]),
            seed=None if seed is None else int(seed),
            saved_training_provenance=payload.get("saved_training_provenance"),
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
        rubric_version = payload.get("rubric_version")
        parse_failure = payload.get("parse_failure")
        finish_reason = payload.get("finish_reason")
        confidence = payload.get("confidence")
        seed = payload.get("seed")
        return cls(
            model=str(payload["model"]),
            model_id=str(payload["model_id"]),
            dataset=str(payload["dataset"]),
            example_id=str(payload["example_id"]),
            question_hash=str(payload["question_hash"]),
            request_path=ConfidenceRequestPath(str(payload["request_path"])),
            rubric_version=(
                None if rubric_version is None else str(rubric_version)
            ),
            prompt_hash=str(payload["prompt_hash"]),
            confidence_target=str(payload["confidence_target"]),
            confidence=None if confidence is None else float(confidence),
            parse_status=ParseStatus(str(payload["parse_status"])),
            parse_failure=(
                None if parse_failure is None else str(parse_failure)
            ),
            truncated=bool(payload["truncated"]),
            finish_reason=(
                None if finish_reason is None else str(finish_reason)
            ),
            response=str(payload["response"]),
            temperature=float(payload["temperature"]),
            max_tokens=int(payload["max_tokens"]),
            seed=None if seed is None else int(seed),
        )

    def summary_dict(self) -> dict[str, object]:
        """A compact view for ``summary.json`` without response text."""
        return {
            "present": True,
            "request_path": self.request_path.value,
            "rubric_version": self.rubric_version,
            "prompt_hash": self.prompt_hash,
            "confidence": self.confidence,
            "parse_status": self.parse_status.value,
            "parse_failure": self.parse_failure,
            "truncated": self.truncated,
        }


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
            "training_prompt": (
                None
                if self.training_prompt is None
                else self.training_prompt.summary_dict()
            ),
            "user_followup": (
                None
                if self.user_followup is None
                else self.user_followup.summary_dict()
            ),
        }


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


class ConfidencePairing:
    """Pairs both confidence paths to their saved solve segment by identity.

    Missing path records stay ``None``; nothing is dropped or fabricated.
    A confidence record that does not match a saved solve segment raises.
    """

    def pair(
        self,
        solve_records: Sequence[SolveSegmentRecord],
        confidence_records: Sequence[ConfidenceRecord],
    ) -> list[PairedExample]:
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
