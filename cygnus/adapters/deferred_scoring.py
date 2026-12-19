"""Delayed rubric scoring for asynchronous rubric-rlcr training.

In ``colocate_async`` the rollout engine generates trajectories while the
trainer updates the policy. A trajectory can therefore come from an older
weight version than the training step that consumes it. The scoring segment
must use the training step's policy weights, so this adapter moves scoring out
of the AgentLoop and into the replay-buffer sample step: verl calls ``sample``
after the previous step's weight sync and before ``on_sample_end`` pauses the
rollout engine.

verl loads the replay-buffer adapter through
``trainer.v1.sampler.custom_sampler.{path,name}``. The adapter composes the
built-in ``ReplayBufferAsync`` (no subclassing), delegates sampling unchanged,
and runs the scoring pass on the sampled trajectories.

The module stays importable without verl, torch, or a GPU. TransferQueue and
the policy client are imported lazily inside the production adapters.
"""

from __future__ import annotations

import asyncio
import importlib
import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from cygnus.adapters.reward_entry import RecordedReplayPolicy, RewardEntryFactory
from cygnus.adapters.rubric_agent_loop import (
    RolloutServerGenerator,
    TokenizerChatTemplate,
)
from cygnus.adapters.scoring_segment import (
    ScoringSegmentConfig,
    ScoringSegmentRunner,
)
from cygnus.adapters.verl_reward import (
    RewardDiagnosticsLog,
    RewardExtraInfo,
    VerlRolloutReader,
    VerlRolloutRow,
)
from cygnus.reward.entry import RolloutReward
from cygnus.reward.model import ConfidenceSource
from cygnus.reward.parse import ConfidenceParser
from cygnus.reward.policy import DomainPolicy
from cygnus.reward.recorded import RecordedBatchScoring, RolloutScoreRecording


@dataclass(frozen=True)
class DeferredScoringConfig:
    """Switches and limits of the deferred scoring pass."""

    enabled: bool
    evidence_dir: str
    diagnostics_dir: str
    max_tokens: int = 512
    reask_max_tokens: int = 20
    concurrency: int = 64


class DeferredScoringConfigReader:
    """Reads the deferred scoring switch from environment variables."""

    def read(self, environ: Mapping[str, str]) -> DeferredScoringConfig:
        """Build the config; disabled unless the launcher opts in."""
        return DeferredScoringConfig(
            enabled=self._enabled(environ.get("CYGNUS_DEFERRED_SCORING", "0")),
            evidence_dir=str(
                environ.get("CYGNUS_DEFERRED_SCORING_DIR", "")
            ),
            diagnostics_dir=str(
                environ.get("CYGNUS_DEFERRED_DIAGNOSTICS_DIR", "")
            ),
            max_tokens=self._positive(
                environ, "CYGNUS_SCORING_MAX_TOKENS", 512
            ),
            reask_max_tokens=self._positive(
                environ, "CYGNUS_SCORING_REASK_MAX_TOKENS", 20
            ),
            concurrency=self._positive(
                environ, "CYGNUS_SCORING_CONCURRENCY", 64
            ),
        )

    def _enabled(self, raw: str) -> bool:
        return str(raw).strip().lower() not in {"0", "false", "no", "off"}

    def _positive(
        self, environ: Mapping[str, str], name: str, default: int
    ) -> int:
        value = int(environ.get(name, str(default)))
        if value <= 0:
            raise ValueError(f"{name} must be positive, got {value}")
        return value


@dataclass(frozen=True)
class DeferredRow:
    """One sampled rollout plus the weight-step facts of the training step."""

    row: VerlRolloutRow
    messages: tuple[dict[str, str], ...]
    trainer_step: int
    dataloader_step: int | None
    solve_weight_step: int | None
    solve_weight_step_max: int | None
    response_length: int


@dataclass(frozen=True)
class ScoredRow:
    """One rollout after the deferred scoring segment ran (or failed)."""

    deferred: DeferredRow
    recording: RolloutScoreRecording
    weight_step: int | None
    reask_weight_step: int | None
    error: str | None = None


class BatchRowSource(Protocol):
    """Reads the sampled trajectories from the training store."""

    def rows(self, batch: Any, trainer_step: int) -> list[DeferredRow]:
        """Decode every sampled trajectory into a deferred row."""


class ScoringRunner(Protocol):
    """Scores deferred rows with the policy weights of the training step."""

    async def score(self, rows: Sequence[DeferredRow]) -> list[ScoredRow]:
        """Return one scored row per input row, in input order."""


class DeferredScoringRunner:
    """Runs the scoring segment for a batch with bounded concurrency.

    A failed generation becomes a failed recording instead of aborting the
    batch: the kernel reward entry then applies its group-imputation rule.
    """

    def __init__(self, scoring: Any, config: DeferredScoringConfig) -> None:
        self.scoring = scoring
        self.config = config

    async def score(self, rows: Sequence[DeferredRow]) -> list[ScoredRow]:
        """Score every row and keep the input order."""
        semaphore = asyncio.Semaphore(self.config.concurrency)
        return list(
            await asyncio.gather(
                *[self._score(row, semaphore) for row in rows]
            )
        )

    async def _score(
        self, row: DeferredRow, semaphore: asyncio.Semaphore
    ) -> ScoredRow:
        async with semaphore:
            try:
                result = await self.scoring.score(
                    row.messages, row.row.record()
                )
            except Exception as error:
                return ScoredRow(
                    deferred=row,
                    recording=RolloutScoreRecording(parse_status="error"),
                    weight_step=None,
                    reask_weight_step=None,
                    error=f"{type(error).__name__}: {error}",
                )
            return ScoredRow(
                deferred=row,
                recording=self._recording(result),
                weight_step=result.weight_step,
                reask_weight_step=result.reask_weight_step,
                error=None,
            )

    def _recording(self, result: Any) -> RolloutScoreRecording:
        return RolloutScoreRecording(
            score_text=result.score_text,
            reask_text=result.reask_text,
            parse_status=result.parse_status.value,
            scoring_elapsed_s=result.scoring_elapsed_s,
            solve_generate_s=0.0,
            scoring_generate_s=result.scoring_generate_s,
            reask_generate_s=result.reask_generate_s,
            scoring_prompt_tokens=result.scoring_prompt_tokens,
            scoring_completion_tokens=result.scoring_completion_tokens,
        )


class RewardSink(Protocol):
    """Writes rewards and audit fields back to the training store."""

    def write(
        self,
        batch: Any,
        scored: Sequence[ScoredRow],
        entries: Sequence[RolloutReward],
    ) -> None:
        """Persist the reward of every sampled trajectory."""


class ScoringEvidence(Protocol):
    """Appends the two weight-step numbers of every scored rollout."""

    def append(
        self,
        scored: Sequence[ScoredRow],
        entries: Sequence[RolloutReward],
    ) -> None:
        """Record the per-rollout scoring evidence."""


class ScoringDiagnostics(Protocol):
    """Appends the kernel reward diagnostics of one scored batch."""

    def append(
        self, rows: Sequence[VerlRolloutRow], entries: Sequence[RolloutReward]
    ) -> None:
        """Record the diagnostics of one group-scored batch."""


class DeferredScoringPass:
    """Scores one sampled batch at the training step's policy weights.

    The pass runs from the replay-buffer adapter's ``sample`` call. At that
    point the previous step's weight sync has finished and the trainer has not
    paused the rollout engine, so every scoring request sees the same policy
    version the trainer is about to use for the actor update (``pi_old``).
    """

    def __init__(
        self,
        config: DeferredScoringConfig,
        runner: ScoringRunner,
        source: BatchRowSource,
        sink: RewardSink,
        evidence: ScoringEvidence,
        diagnostics: ScoringDiagnostics,
        entry_factory: Any,
        scoring_policy: DomainPolicy | None = None,
    ) -> None:
        self.config = config
        self.runner = runner
        self.source = source
        self.sink = sink
        self.evidence = evidence
        self.diagnostics = diagnostics
        self.entry_factory = entry_factory
        self.scoring_policy = scoring_policy

    def run(self, batch: Any, trainer_step: int) -> None:
        """Score the batch, write rewards, and append the audit records."""
        rows = self.source.rows(batch, trainer_step)
        if not rows:
            return
        scored = asyncio.run(self.runner.score(rows))
        records = [item.deferred.row.record() for item in scored]
        recordings = {
            item.deferred.row.rollout_id: item.recording for item in scored
        }
        reward_config = self.entry_factory.config(
            ConfidenceSource.SCORING_SEGMENT
        )
        policy = self.scoring_policy or RecordedReplayPolicy().for_factory(
            self.entry_factory, reward_config
        )
        result = RecordedBatchScoring(
            reward_config, policy=policy
        ).score(records, recordings)
        for item in scored:
            item.deferred.row.recording = item.recording
        self.evidence.append(scored, result.entries)
        self.diagnostics.append(
            [item.deferred.row for item in scored], result.entries
        )
        self.sink.write(batch, scored, result.entries)


class DeferredScoringEvidence:
    """Append-only proof of the generation and scoring policy versions."""

    def __init__(self, path: Path | None) -> None:
        self.path = Path(path) if path is not None else None

    @classmethod
    def from_directory(cls, directory: str | None) -> DeferredScoringEvidence:
        if not directory:
            return cls(None)
        return cls(Path(directory) / f"scoring_weights-{os.getpid()}.jsonl")

    def append(
        self,
        scored: Sequence[ScoredRow],
        entries: Sequence[RolloutReward],
    ) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            for item, entry in zip(scored, entries):
                handle.write(
                    json.dumps(self._payload(item, entry), ensure_ascii=False)
                    + "\n"
                )

    def _payload(
        self, item: ScoredRow, entry: RolloutReward
    ) -> dict[str, object]:
        deferred = item.deferred
        row = deferred.row
        diagnostic = entry.diagnostic
        scoring_step = (
            item.weight_step
            if item.weight_step is not None
            else item.reask_weight_step
        )
        return {
            "rollout_id": diagnostic.rollout_id,
            "group_id": row.group_id,
            "session_id": row.session_id,
            "trainer_step": deferred.trainer_step,
            "dataloader_step": deferred.dataloader_step,
            "solve_weight_step": deferred.solve_weight_step,
            "solve_weight_step_max": deferred.solve_weight_step_max,
            "scoring_weight_step": scoring_step,
            "reask_weight_step": item.reask_weight_step,
            "solve_staleness_versions": self._difference(
                deferred.trainer_step - 1 if deferred.trainer_step else None,
                deferred.solve_weight_step,
            ),
            "solve_staleness_freshest_versions": self._difference(
                deferred.trainer_step - 1 if deferred.trainer_step else None,
                deferred.solve_weight_step_max,
            ),
            "version_gap_generation_to_scoring": self._difference(
                scoring_step, deferred.solve_weight_step_max
            ),
            "kernel_parse_status": diagnostic.parse_status.value,
            "scoring_parse_status": item.recording.parse_status,
            "scoring_error": item.error,
            "format": diagnostic.format,
            "outcome": diagnostic.outcome,
            "confidence": diagnostic.confidence,
            "brier_term": diagnostic.brier_term,
            "reward_shape": diagnostic.reward_shape,
            "gate": diagnostic.gate,
            "shape_term": diagnostic.shape_term,
            "reward_tau": diagnostic.reward_tau,
            "reward": float(entry.reward),
            "scoring_elapsed_s": item.recording.scoring_elapsed_s,
            "scoring_generate_s": item.recording.scoring_generate_s,
            "reask_generate_s": item.recording.reask_generate_s,
            "scoring_completion_tokens": (
                item.recording.scoring_completion_tokens
            ),
        }

    def _difference(
        self, left: int | None, right: int | None
    ) -> int | None:
        if left is None or right is None:
            return None
        return int(left) - int(right)


class DeferredScoringSummary:
    """Aggregates the scoring evidence files of one run."""

    def __init__(self, directory: Path) -> None:
        self.directory = Path(directory)

    def compute(self) -> dict[str, object]:
        rows = self._rows()
        summary: dict[str, object] = {
            "n": len(rows),
            "groups": len({row["group_id"] for row in rows}),
            "trainer_steps": sorted(
                {int(row["trainer_step"]) for row in rows}
            ),
            "solve_weight_steps": self._counts(rows, "solve_weight_step"),
            "scoring_weight_steps": self._counts(
                rows, "scoring_weight_step"
            ),
            "weight_step_pairs": self._pairs(rows),
            "rollouts_scored_after_generation_version": sum(
                self._newer(row) for row in rows
            ),
            "solve_staleness_versions": self._numeric_stats(
                rows, "solve_staleness_versions"
            ),
            "version_gap_generation_to_scoring": self._numeric_stats(
                rows, "version_gap_generation_to_scoring"
            ),
            "kernel_parse_status_counts": self._status_counts(
                rows, "kernel_parse_status"
            ),
            "scoring_parse_status_counts": self._status_counts(
                rows, "scoring_parse_status"
            ),
            "scoring_elapsed_sum_s": sum(
                float(row.get("scoring_elapsed_s") or 0.0) for row in rows
            ),
            "scoring_elapsed_mean_s": self._mean(rows, "scoring_elapsed_s"),
            "by_step": self._by_step(rows),
        }
        return summary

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
        for path in sorted(self.directory.glob("*.jsonl")):
            with path.open(encoding="utf-8") as handle:
                for line in handle:
                    if line.strip():
                        rows.append(json.loads(line))
        return rows

    def _counts(
        self, rows: Sequence[Mapping[str, Any]], key: str
    ) -> dict[str, int]:
        counts: dict[str, int] = {}
        for row in rows:
            value = row.get(key)
            if value is None:
                continue
            label = str(value)
            counts[label] = counts.get(label, 0) + 1
        return counts

    def _pairs(
        self, rows: Sequence[Mapping[str, Any]]
    ) -> dict[str, int]:
        pairs: dict[str, int] = {}
        for row in rows:
            solve = row.get("solve_weight_step_max")
            scoring = row.get("scoring_weight_step")
            if solve is None or scoring is None:
                continue
            label = f"{solve}->{scoring}"
            pairs[label] = pairs.get(label, 0) + 1
        return pairs

    def _newer(self, row: Mapping[str, Any]) -> int:
        gap = row.get("version_gap_generation_to_scoring")
        return int(gap is not None and int(gap) > 0)

    def _numeric_stats(
        self, rows: Sequence[Mapping[str, Any]], key: str
    ) -> dict[str, float] | None:
        values = [
            float(row[key]) for row in rows if row.get(key) is not None
        ]
        if not values:
            return None
        return {
            "mean": sum(values) / len(values),
            "max": max(values),
            "min": min(values),
        }

    def _status_counts(
        self, rows: Sequence[Mapping[str, Any]], key: str
    ) -> dict[str, int]:
        counts: dict[str, int] = {}
        for row in rows:
            value = str(row.get(key))
            counts[value] = counts.get(value, 0) + 1
        return counts

    def _mean(
        self, rows: Sequence[Mapping[str, Any]], key: str
    ) -> float | None:
        values = [
            float(row[key]) for row in rows if row.get(key) is not None
        ]
        return sum(values) / len(values) if values else None

    def _by_step(
        self, rows: Sequence[Mapping[str, Any]]
    ) -> dict[str, dict[str, object]]:
        steps: dict[int, list[Mapping[str, Any]]] = {}
        for row in rows:
            steps.setdefault(int(row["trainer_step"]), []).append(row)
        summaries: dict[str, dict[str, object]] = {}
        for step in sorted(steps):
            step_rows = steps[step]
            summaries[str(step)] = {
                "n": len(step_rows),
                "rollouts_scored_after_generation_version": sum(
                    self._newer(row) for row in step_rows
                ),
                "solve_staleness_versions": self._numeric_stats(
                    step_rows, "solve_staleness_versions"
                ),
                "scoring_weight_steps": self._counts(
                    step_rows, "scoring_weight_step"
                ),
                "reask_weight_steps": self._counts(
                    step_rows, "reask_weight_step"
                ),
                "reask_count": sum(
                    row.get("reask_weight_step") is not None for row in step_rows
                ),
                "kernel_parse_status_counts": self._status_counts(
                    step_rows, "kernel_parse_status"
                ),
            }
        return summaries


class ScoringPassFactory(Protocol):
    """Builds the production scoring pass from the trainer instance."""

    def create(
        self, trainer: Any, config: DeferredScoringConfig
    ) -> DeferredScoringPass:
        """Create the pass that scores one sampled training batch."""


class DeferredRows:
    """Builds deferred rows from decoded trajectories and TransferQueue tags.

    The row's ``global_steps`` is replaced with the scoring (training) step so
    reward diagnostics group by the step that consumed the rollout. The
    dataloader step that submitted the prompt is kept separately, and the
    generation weight versions come from the trajectory's TransferQueue tag.
    """

    def build(
        self,
        trainer_step: int,
        rows: Sequence[VerlRolloutRow],
        messages: Sequence[Sequence[dict[str, str]]],
        response_lengths: Sequence[int],
        tags: Sequence[Mapping[str, Any]],
    ) -> list[DeferredRow]:
        """Zip the decoded rows with their tags and scoring conversation."""
        built: list[DeferredRow] = []
        for row, row_messages, length, tag in zip(
            rows, messages, response_lengths, tags
        ):
            dataloader_step = row.global_steps
            row.global_steps = trainer_step
            built.append(
                DeferredRow(
                    row=row,
                    messages=tuple(
                        dict(message) for message in row_messages
                    ),
                    trainer_step=trainer_step,
                    dataloader_step=dataloader_step,
                    solve_weight_step=self._optional_int(
                        tag.get("min_global_steps")
                    ),
                    solve_weight_step_max=self._optional_int(
                        tag.get("max_global_steps")
                    ),
                    response_length=int(length),
                )
            )
        return built

    def _optional_int(self, value: Any) -> int | None:
        return None if value is None else int(value)


class RowItem:
    """DataProto-shaped view of one TransferQueue row for the reward reader."""

    def __init__(self, batch: Any, non_tensor_batch: Any) -> None:
        self.batch = batch
        self.non_tensor_batch = non_tensor_batch


class TransferQueueAccess:
    """Thin TransferQueue gateway imported lazily at use time."""

    def read(
        self,
        keys: Sequence[str],
        partition_id: str,
        fields: Sequence[str],
    ) -> Any:
        """Read the selected fields of the given trajectory keys."""
        module = importlib.import_module("transfer_queue")
        return module.kv_batch_get(
            keys=list(keys),
            partition_id=partition_id,
            select_fields=list(fields),
        )

    def write(
        self,
        keys: Sequence[str],
        partition_id: str,
        fields: Mapping[str, Any],
    ) -> None:
        """Write fields back to the given trajectory keys."""
        transfer = importlib.import_module("transfer_queue")
        tensordict_utils = importlib.import_module(
            "verl.utils.tensordict_utils"
        )
        transfer.kv_batch_put(
            keys=list(keys),
            partition_id=partition_id,
            fields=tensordict_utils.get_tensordict(dict(fields)),
        )


class TransferQueueRowSource:
    """Decodes the sampled TransferQueue rows into deferred rows."""

    FIELDS = (
        "prompts",
        "responses",
        "raw_prompt",
        "reward_model",
        "uid",
        "session_id",
        "global_steps",
    )

    def __init__(self, tokenizer: Any, queue: TransferQueueAccess) -> None:
        self.tokenizer = tokenizer
        self.queue = queue
        self.reader = VerlRolloutReader(tokenizer)
        self.builder = DeferredRows()

    def rows(self, batch: Any, trainer_step: int) -> list[DeferredRow]:
        """Read and decode every sampled trajectory."""
        torch = importlib.import_module("torch")
        data = self.queue.read(
            batch.keys, batch.partition_id, self.FIELDS
        )
        prompts = data["prompts"]
        responses = data["responses"]
        prompt_lengths = prompts.offsets().diff()
        response_lengths = responses.offsets().diff()
        padding = getattr(self.tokenizer, "pad_token_id", 0) or 0
        padded_prompts = prompts.to_padded_tensor(padding=padding)
        padded_responses = responses.to_padded_tensor(padding=padding)
        attention_mask = torch.cat(
            [
                self._lengths_to_mask(
                    prompt_lengths, padded_prompts.size(1), torch
                ),
                self._lengths_to_mask(
                    response_lengths, padded_responses.size(1), torch
                ),
            ],
            dim=1,
        )
        raw_prompts = list(data["raw_prompt"])
        reward_models = list(data["reward_model"])
        uids = list(data["uid"])
        session_ids = list(data["session_id"])
        dataloader_steps = list(data["global_steps"])
        items = [
            RowItem(
                batch={
                    "prompts": padded_prompts[index],
                    "responses": padded_responses[index],
                    "attention_mask": attention_mask[index],
                },
                non_tensor_batch={
                    "raw_prompt": self._messages(raw_prompts[index]),
                    "reward_model": reward_models[index],
                    "uid": uids[index],
                    "session_id": session_ids[index],
                    "global_steps": dataloader_steps[index],
                },
            )
            for index in range(len(batch.keys))
        ]
        rows = [
            self.reader.row(item, index)
            for index, item in enumerate(items)
        ]
        messages = [
            self._messages(raw) or (
                {"role": "user", "content": rows[index].question},
            )
            for index, raw in enumerate(raw_prompts)
        ]
        return self.builder.build(
            trainer_step,
            rows,
            messages,
            response_lengths.tolist(),
            batch.tags,
        )

    def _lengths_to_mask(
        self, lengths: Any, width: int, torch: Any
    ) -> Any:
        positions = torch.arange(width, device=lengths.device).unsqueeze(0)
        return (positions < lengths.unsqueeze(1)).to(torch.int64)

    def _messages(
        self, raw: Any
    ) -> tuple[dict[str, str], ...]:
        if raw is None:
            return ()
        if hasattr(raw, "tolist"):
            raw = raw.tolist()
        if not raw:
            return ()
        return tuple(
            {
                "role": str(message.get("role", "")),
                "content": str(message.get("content", "")),
            }
            for message in raw
            if isinstance(message, Mapping)
        )


class TransferQueueRewardSink:
    """Writes the deferred rewards and audit fields back to the sampled rows."""

    def __init__(self, queue: TransferQueueAccess) -> None:
        self.queue = queue
        self.extra_info = RewardExtraInfo()

    def write(
        self,
        batch: Any,
        scored: Sequence[ScoredRow],
        entries: Sequence[RolloutReward],
    ) -> None:
        """Assemble per-token rewards and the reward-extra-info fields."""
        torch = importlib.import_module("torch")
        numpy = importlib.import_module("numpy")
        infos = [self.extra_info.fields(entry) for entry in entries]
        rewards = [float(entry.reward) for entry in entries]
        rows = []
        for item, reward in zip(scored, rewards):
            length = max(0, int(item.deferred.response_length))
            row = torch.zeros(length, dtype=torch.float32)
            if length > 0:
                row[length - 1] = reward
            rows.append(row)
        fields: dict[str, Any] = {
            "rm_scores": torch.nested.as_nested_tensor(
                rows, layout=torch.jagged
            )
        }
        for key in infos[0]:
            fields[key] = numpy.array([info[key] for info in infos])
        self.queue.write(batch.keys, batch.partition_id, fields)


class CygnusDeferredScoringReplayBuffer:
    """Compose the built-in async replay buffer with deferred scoring.

    verl instantiates this class through
    ``trainer.v1.sampler.custom_sampler``. It only adds work after the built-in
    sampler returns a training batch: at that moment the previous step's
    weight sync has completed and the trainer has not paused the rollout
    engine yet, so scoring requests use the training step's policy weights.
    """

    def __init__(
        self,
        trainer_mode: str,
        trainer_config: Any,
        max_off_policy_threshold: int,
        max_off_policy_strategy: str,
        sampler_kwargs: Any,
        refill_fn: Any,
        inner: Any = None,
        pass_factory: ScoringPassFactory | None = None,
        config: DeferredScoringConfig | None = None,
    ) -> None:
        self.trainer_mode = trainer_mode
        self.trainer_config = trainer_config
        self.sampler_kwargs = sampler_kwargs
        self.refill_fn = refill_fn
        self.inner = inner or self._build_inner(
            trainer_mode,
            trainer_config,
            max_off_policy_threshold,
            max_off_policy_strategy,
            sampler_kwargs,
            refill_fn,
        )
        self.config = config or DeferredScoringConfigReader().read(os.environ)
        self.pass_factory = pass_factory or DeferredScoringFactory()
        self.scoring_pass: DeferredScoringPass | None = None

    def sample(
        self, global_steps: int, partition_id: str, batch_size: int
    ) -> tuple[Any, dict]:
        """Delegate sampling, then score a training batch at the new weights."""
        batch, metrics = self.inner.sample(
            global_steps=global_steps,
            partition_id=partition_id,
            batch_size=batch_size,
        )
        if self.config.enabled and partition_id == "train":
            self._deferred_pass().run(batch, global_steps)
        return batch, metrics

    def _deferred_pass(self) -> DeferredScoringPass:
        if self.scoring_pass is None:
            trainer = getattr(self.refill_fn, "__self__", None)
            if trainer is None:
                raise RuntimeError(
                    "deferred scoring needs the trainer bound to refill_fn"
                )
            self.scoring_pass = self.pass_factory.create(
                trainer, self.config
            )
        return self.scoring_pass

    def _build_inner(
        self,
        trainer_mode: str,
        trainer_config: Any,
        max_off_policy_threshold: int,
        max_off_policy_strategy: str,
        sampler_kwargs: Any,
        refill_fn: Any,
    ) -> Any:
        module = importlib.import_module(
            "verl.trainer.ppo.v1.replay_buffer"
        )
        name = "ReplayBuffer" if trainer_mode == "sync" else "ReplayBufferAsync"
        sampler_class = getattr(module, name)
        return sampler_class(
            trainer_mode=trainer_mode,
            trainer_config=trainer_config,
            max_off_policy_threshold=max_off_policy_threshold,
            max_off_policy_strategy=max_off_policy_strategy,
            sampler_kwargs=sampler_kwargs,
            refill_fn=refill_fn,
        )


class DeferredScoringFactory:
    """Builds the production pass from the driver-side training stack."""

    def create(
        self, trainer: Any, config: DeferredScoringConfig
    ) -> DeferredScoringPass:
        """Wire TransferQueue, the policy client, and the evidence log."""
        client_class = self._client_class()
        client = trainer.llm_server_manager.get_client(
            client_cls=client_class
        )
        tokenizer = trainer.tokenizer
        template = TokenizerChatTemplate(
            tokenizer, self._template_kwargs(trainer)
        )
        generator = RolloutServerGenerator(client, tokenizer)
        entry_factory = RewardEntryFactory()
        scoring_policy = entry_factory.policy()
        scoring = ScoringSegmentRunner(
            template=template,
            generator=generator,
            parser=ConfidenceParser(),
            rubric=scoring_policy.rubric,
            config=ScoringSegmentConfig(
                max_tokens=config.max_tokens,
                reask_max_tokens=config.reask_max_tokens,
            ),
        )
        runner = DeferredScoringRunner(scoring=scoring, config=config)
        source = TransferQueueRowSource(
            tokenizer=tokenizer, queue=TransferQueueAccess()
        )
        sink = TransferQueueRewardSink(queue=TransferQueueAccess())
        evidence = DeferredScoringEvidence.from_directory(
            config.evidence_dir
        )
        diagnostics = RewardDiagnosticsLog.from_directory(
            config.diagnostics_dir
        )
        return DeferredScoringPass(
            config=config,
            runner=runner,
            source=source,
            sink=sink,
            evidence=evidence,
            diagnostics=diagnostics,
            entry_factory=entry_factory,
            scoring_policy=scoring_policy,
        )

    def _client_class(self) -> type:
        module = importlib.import_module(
            "verl.workers.rollout.llm_server"
        )
        return getattr(module, "FullyAsyncLLMServerClient")

    def _template_kwargs(self, trainer: Any) -> Mapping[str, Any]:
        data = getattr(trainer.config, "data", None)
        if data is None or not hasattr(data, "get"):
            return {}
        return data.get("apply_chat_template_kwargs", {}) or {}
