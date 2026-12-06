"""verl reward-loop manager backed by the Cygnus reward entry.

This module is loaded by verl through ``reward.reward_manager.source=importlib``.
It maps one DataProto row to a kernel ``RolloutRecord``, calls
``RewardEntry.score_batch`` and returns the scalar reward plus audit fields.

The module must stay importable on a development machine: it does not import
torch or verl. Tensors are handled through their public duck-typed interface,
and the tests use ``FakeTensor`` doubles.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

from cygnus.reward.calibration import Calibrator
from cygnus.reward.entry import RolloutReward, RewardEntry
from cygnus.reward.model import (
    ConfidenceSource,
    RewardConfig,
    RolloutRecord,
)
from cygnus.reward.parse import ConfidenceParser
from cygnus.reward.rubric import Rubric
from cygnus.reward.rules import (
    AnswerExtractor,
    FormatRule,
    OutcomeJudge,
    RewardFormula,
)
from cygnus.reward.scorer import ReaskRequest, Scorer


class AbsentScorer:
    """Null scorer used when the confidence source needs no model call."""

    def score(self, request: Any) -> str:
        raise RuntimeError(
            "the configured confidence source does not use a scoring segment"
        )

    def reask(self, request: ReaskRequest) -> str:
        raise RuntimeError(
            "the configured confidence source does not use a scoring segment"
        )


class RewardEntryFactory:
    """Builds the kernel entry for one confidence source."""

    def create(
        self,
        source: ConfidenceSource,
        scorer: Scorer | None = None,
    ) -> RewardEntry:
        confidence_parser = ConfidenceParser()
        return RewardEntry(
            scorer=scorer or AbsentScorer(),
            config=RewardConfig(source),
            rubric=Rubric(),
            confidence_parser=confidence_parser,
            format_rule=FormatRule(confidence_parser),
            answer_extractor=AnswerExtractor(),
            outcome_judge=OutcomeJudge(),
            reward_formula=RewardFormula(),
            calibrator=Calibrator(),
        )


class VerlRolloutRow:
    """Decoded text and metadata for one verl batch row."""

    def __init__(
        self,
        prompt_text: str,
        solve_segment: str,
        question: str,
        gold_answer: str,
        group_id: str,
        index: int,
    ) -> None:
        self.prompt_text = prompt_text
        self.solve_segment = solve_segment
        self.question = question
        self.gold_answer = gold_answer
        self.group_id = group_id
        self.index = index

    def record(self) -> RolloutRecord:
        return RolloutRecord(
            rollout_id=f"{self.group_id}:{self.index}",
            group_id=self.group_id,
            question=self.question,
            solve_segment=self.solve_segment,
            gold_answer=self.gold_answer,
        )


class VerlRolloutReader:
    """Maps DataProto-shaped rows to kernel ``RolloutRecord`` objects."""

    PROBLEM_MARKER = "PROBLEM:"

    def __init__(self, tokenizer: Any) -> None:
        self.tokenizer = tokenizer

    def records(self, data: Any) -> list[RolloutRecord]:
        return [
            self.row(data[index], index).record()
            for index in range(len(data))
        ]

    def row(self, item: Any, index: int) -> VerlRolloutRow:
        prompt_ids = item.batch["prompts"]
        prompt_length = prompt_ids.shape[-1]
        valid_prompt_length = int(
            item.batch["attention_mask"][:prompt_length].sum()
        )
        valid_prompt_ids = (
            prompt_ids[-valid_prompt_length:]
            if valid_prompt_length > 0
            else prompt_ids[:0]
        )
        response_ids = item.batch["responses"]
        valid_response_length = int(
            item.batch["attention_mask"][prompt_length:].sum()
        )
        valid_response_ids = response_ids[:valid_response_length]

        prompt_text = self._decode(valid_prompt_ids)
        solve_segment = self._decode(valid_response_ids)
        return VerlRolloutRow(
            prompt_text=prompt_text,
            solve_segment=solve_segment,
            question=self._question(item, prompt_text),
            gold_answer=self._gold_answer(item),
            group_id=self._group_id(item, index),
            index=index,
        )

    def _decode(self, token_ids: Any) -> str:
        return self.tokenizer.decode(token_ids, skip_special_tokens=True)

    def _question(self, item: Any, prompt_text: str) -> str:
        raw_prompt = item.non_tensor_batch.get("raw_prompt")
        if raw_prompt is not None:
            for message in raw_prompt:
                if message.get("role") == "user":
                    return self._strip_problem(str(message.get("content", "")))
        extra_info = item.non_tensor_batch.get("extra_info") or {}
        if isinstance(extra_info, Mapping) and extra_info.get("question"):
            return str(extra_info["question"])
        return self._strip_problem(prompt_text)

    def _strip_problem(self, content: str) -> str:
        if self.PROBLEM_MARKER in content:
            content = content.split(self.PROBLEM_MARKER, 1)[1]
        return content.strip()

    def _gold_answer(self, item: Any) -> str:
        reward_model = item.non_tensor_batch.get("reward_model")
        if isinstance(reward_model, Mapping):
            return str(reward_model.get("ground_truth", ""))
        return "" if reward_model is None else str(reward_model)

    def _group_id(self, item: Any, index: int) -> str:
        uid = item.non_tensor_batch.get("uid")
        if uid is not None:
            return str(uid)
        extra_info = item.non_tensor_batch.get("extra_info") or {}
        if isinstance(extra_info, Mapping) and "index" in extra_info:
            return f"index-{extra_info['index']}"
        return f"index-{index}"


class RewardDiagnosticsLog:
    """Append-only per-rollout reward diagnostics with one file per process."""

    def __init__(self, path: Path | None) -> None:
        self.path = Path(path) if path is not None else None

    @classmethod
    def from_directory(cls, directory: str | None) -> RewardDiagnosticsLog:
        if not directory:
            return cls(None)
        return cls(Path(directory) / f"reward-diagnostics-{os.getpid()}.jsonl")

    def append(
        self,
        records: Sequence[RolloutRecord],
        entries: Sequence[RolloutReward],
    ) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            for record, entry in zip(records, entries):
                handle.write(
                    json.dumps(self._payload(record, entry)) + "\n"
                )

    def _payload(
        self, record: RolloutRecord, entry: RolloutReward
    ) -> dict[str, object]:
        diagnostic = entry.diagnostic
        return {
            "rollout_id": diagnostic.rollout_id,
            "group_id": record.group_id,
            "format": diagnostic.format,
            "outcome": diagnostic.outcome,
            "confidence": diagnostic.confidence,
            "parse_status": diagnostic.parse_status.value,
            "brier_term": diagnostic.brier_term,
            "reward": entry.reward,
            "gold_answer": record.gold_answer,
        }


class RewardDiagnosticsSummary:
    """Aggregates the per-rollout diagnostics files of one run."""

    def __init__(self, directory: Path) -> None:
        self.directory = Path(directory)

    def compute(self) -> dict[str, object]:
        rows = self._rows()
        if not rows:
            return {
                "n": 0,
                "groups": 0,
                "format_mean": None,
                "outcome_mean": None,
                "accuracy": None,
                "brier_mean": None,
                "reward_mean": None,
                "parse_status_counts": {},
            }
        status_counts: dict[str, int] = {}
        for row in rows:
            status = str(row["parse_status"])
            status_counts[status] = status_counts.get(status, 0) + 1
        return {
            "n": len(rows),
            "groups": len({row["group_id"] for row in rows}),
            "format_mean": self._mean(rows, "format"),
            "outcome_mean": self._mean(rows, "outcome"),
            "accuracy": self._mean(rows, "outcome"),
            "brier_mean": self._mean(rows, "brier_term"),
            "reward_mean": self._mean(rows, "reward"),
            "parse_status_counts": status_counts,
        }

    def write(self, path: Path) -> dict[str, object]:
        payload = self.compute()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        return payload

    def _rows(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for path in sorted(
            self.directory.glob("reward-diagnostics-*.jsonl")
        ):
            with path.open(encoding="utf-8") as handle:
                for line in handle:
                    if line.strip():
                        rows.append(json.loads(line))
        return rows

    def _mean(
        self, rows: Sequence[Mapping[str, Any]], key: str
    ) -> float | None:
        values = [float(row[key]) for row in rows]
        return sum(values) / len(values) if values else None


class VerlRewardManager:
    """The reward manager verl instantiates through its importlib source."""

    def __init__(
        self,
        config: Any = None,
        tokenizer: Any = None,
        compute_score: Any = None,
        reward_router_address: Any = None,
        reward_model_tokenizer: Any = None,
        reward_entry: RewardEntry | None = None,
        diagnostics: RewardDiagnosticsLog | None = None,
    ) -> None:
        self.config = config
        self.tokenizer = tokenizer
        self.compute_score = compute_score
        self.reward_router_address = reward_router_address
        self.reward_model_tokenizer = reward_model_tokenizer
        self.reader = VerlRolloutReader(tokenizer)
        if reward_entry is not None:
            self.reward_entry = reward_entry
        else:
            source = ConfidenceSource(
                os.environ.get(
                    "CYGNUS_CONFIDENCE_SOURCE", ConfidenceSource.NONE.value
                )
            )
            self.reward_entry = RewardEntryFactory().create(source)
        self.diagnostics = diagnostics or RewardDiagnosticsLog.from_directory(
            os.environ.get("CYGNUS_REWARD_DIAGNOSTICS_DIR")
        )

    async def run_single(self, data: Any) -> dict[str, Any]:
        records = self.reader.records(data)
        if not records:
            return {"reward_score": 0.0, "reward_extra_info": {}}
        result = self.reward_entry.score_batch(records)
        self.diagnostics.append(records, result.entries)
        final = result.entries[-1]
        return {
            "reward_score": float(final.reward),
            "reward_extra_info": self._extra_info(final),
        }

    def _extra_info(self, entry: RolloutReward) -> dict[str, object]:
        diagnostic = entry.diagnostic
        return {
            "reward": float(entry.reward),
            "format": int(diagnostic.format),
            "outcome": int(diagnostic.outcome),
            "acc": int(diagnostic.outcome),
            "brier_term": float(diagnostic.brier_term),
            "confidence": (
                -1.0
                if diagnostic.confidence is None
                else float(diagnostic.confidence)
            ),
            "parse_status": diagnostic.parse_status.value,
        }

    @classmethod
    def assemble_rm_scores(cls, data: Any, scores: Sequence[float]) -> Any:
        """Assemble per-sample rewards into verl's token-level score tensor."""
        responses = data.batch["responses"]
        attention_mask = data.batch["attention_mask"]
        prompt_length = data.batch["prompts"].size(1)
        template = responses.float()
        rm_scores = template.new_zeros(responses.shape)
        for index, score in enumerate(scores):
            valid_response_length = int(
                attention_mask[index, prompt_length:].sum()
            )
            if valid_response_length > 0:
                rm_scores[index, valid_response_length - 1] = float(score)
        return rm_scores
