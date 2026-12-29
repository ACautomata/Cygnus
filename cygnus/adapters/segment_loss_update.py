"""verl adapter seam for the rubric-rlcr-st joint segment loss update.

``DualSegmentBatchExpander`` (#147) produces the solve and scoring training
rows of one rollout batch. This adapter turns those rows plus the actor's new
logprobs into the joint update inputs of the shared actor:

* each segment's token-mean PPO loss over its own effective tokens,
* ``L = L_solve + lambda * L_scoring`` with ``lambda`` from the arm config,
* per-token loss weights whose weighted sum equals the joint loss, so one
  shared actor update can apply both segments without a second backward pass,
* per-segment telemetry, including an explicit gradient-norm evidence gap when
  the training stack does not report one.

The old arm never constructs this adapter: ``from_environment`` rejects any
configuration that is not the explicit ``rubric-rlcr-st`` arm, so the default
update path and its loss stay unchanged.
"""

from __future__ import annotations

import importlib
import json
import logging
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Mapping, Sequence

from cygnus.reward.formula import RewardFormula
from cygnus.reward.scoring_arm import (
    ARM_NAME,
    ScoringTrainingConfig,
    SegmentType,
)
from cygnus.reward.segment_loss import (
    GradientEvidenceStatus,
    PpoClipConfig,
    SegmentGradientEvidence,
    SegmentPolicySample,
    SegmentPolicySampleBuilder,
    SegmentUpdateAssembler,
    SegmentUpdatePlan,
)
from cygnus.reward.segment_training import SegmentGroupTelemetry

if TYPE_CHECKING:
    from cygnus.adapters.dual_segment_training import ExpandedSegmentBatch

JOINT_TOKEN_MEAN_LOSS_MODE = "joint_token_mean"
LOGGER = logging.getLogger("cygnus.segment_loss")


class SegmentGradientEvidenceCollector:
    """Collect per-segment gradient norms, or record the evidence gap."""

    UNAVAILABLE_REASON = (
        "the training stack did not report per-segment gradient norms; the "
        "loss value is not a gradient measurement"
    )

    def __init__(
        self,
        provider: Callable[[SegmentType], float | None] | None = None,
    ) -> None:
        self.provider = provider

    def collect(
        self,
    ) -> tuple[SegmentGradientEvidence, SegmentGradientEvidence]:
        return (
            self._evidence(SegmentType.SOLVE),
            self._evidence(SegmentType.SCORING),
        )

    def _evidence(self, segment_type: SegmentType) -> SegmentGradientEvidence:
        if self.provider is None:
            return SegmentGradientEvidence.unavailable(
                segment_type, self.UNAVAILABLE_REASON
            )
        try:
            norm = self.provider(segment_type)
        except Exception as error:
            return SegmentGradientEvidence.unavailable(
                segment_type,
                "gradient norm provider failed: "
                f"{type(error).__name__}: {error}",
            )
        if norm is None:
            return SegmentGradientEvidence.unavailable(
                segment_type,
                f"the training stack reported no gradient norm for the "
                f"{segment_type.value} segment",
            )
        return SegmentGradientEvidence(
            segment_type=segment_type,
            status=GradientEvidenceStatus.AVAILABLE,
            gradient_norm=float(norm),
        )


class SegmentLossUpdateAdapter:
    """Build the joint segment loss update inputs from expanded rows."""

    def __init__(
        self,
        config: ScoringTrainingConfig | None = None,
        clip: PpoClipConfig | None = None,
        assembler: SegmentUpdateAssembler | None = None,
        sample_builder: SegmentPolicySampleBuilder | None = None,
        evidence_collector: SegmentGradientEvidenceCollector | None = None,
    ) -> None:
        self.config = config or ScoringTrainingConfig()
        self.clip = clip or PpoClipConfig()
        self.assembler = assembler or SegmentUpdateAssembler(
            self.config, self.clip
        )
        self.sample_builder = sample_builder or SegmentPolicySampleBuilder()
        self.evidence_collector = (
            evidence_collector or SegmentGradientEvidenceCollector()
        )

    @classmethod
    def from_environment(
        cls, environ: Mapping[str, str]
    ) -> SegmentLossUpdateAdapter:
        """Build the adapter only for the explicit rubric-rlcr-st arm."""
        arm = environ.get("CYGNUS_SCORING_ARM", "")
        if arm != ARM_NAME:
            raise ValueError(
                "the joint segment loss update activates only for the "
                f"{ARM_NAME!r} arm, got CYGNUS_SCORING_ARM={arm!r}"
            )
        mode = environ.get(
            "CYGNUS_SEGMENT_LOSS_MODE", JOINT_TOKEN_MEAN_LOSS_MODE
        )
        if mode != JOINT_TOKEN_MEAN_LOSS_MODE:
            raise ValueError(
                f"unsupported segment loss mode {mode!r}: rubric-rlcr-st "
                f"requires {JOINT_TOKEN_MEAN_LOSS_MODE!r}"
            )
        clip_ratio = float(environ.get("CYGNUS_SEGMENT_CLIP_RATIO", "0.2"))
        return cls(
            config=ScoringTrainingConfig.from_environment(environ),
            clip=PpoClipConfig(clip_ratio=clip_ratio),
        )

    def assemble(
        self,
        expanded: ExpandedSegmentBatch,
        new_logprobs: Sequence[Sequence[float]],
        gradient_evidence: Sequence[SegmentGradientEvidence] | None = None,
    ) -> SegmentUpdatePlan:
        rows = expanded.rows
        if not rows:
            raise ValueError(
                "the expanded batch has no segment rows to assemble a joint "
                "segment loss from"
            )
        logprobs = tuple(tuple(values) for values in new_logprobs)
        if len(logprobs) != len(rows):
            raise ValueError(
                "new_logprobs must have one row per expanded segment row: "
                f"{len(logprobs)} != {len(rows)}"
            )
        solve_samples: list[SegmentPolicySample] = []
        scoring_samples: list[SegmentPolicySample] = []
        for row, values in zip(rows, logprobs):
            sample = self.sample_builder.from_row(row, values)
            if sample.segment_type is SegmentType.SOLVE:
                solve_samples.append(sample)
            else:
                scoring_samples.append(sample)
        evidence = (
            tuple(gradient_evidence)
            if gradient_evidence is not None
            else self.evidence_collector.collect()
        )
        return self.assembler.assemble(
            solve_samples, scoring_samples, evidence
        )


class SegmentUpdateTelemetryFormatter:
    """Flatten one update plan into per-segment metric keys."""

    def format(self, plan: SegmentUpdatePlan) -> dict[str, Any]:
        metrics: dict[str, Any] = {}
        for telemetry in plan.telemetry:
            prefix = f"segment/{telemetry.segment_type.value}"
            metrics[f"{prefix}/rows"] = telemetry.rows
            metrics[f"{prefix}/effective_tokens"] = telemetry.effective_tokens
            metrics[f"{prefix}/unique_confidences"] = (
                telemetry.unique_confidences
            )
            metrics[f"{prefix}/accepted"] = telemetry.accepted
            metrics[f"{prefix}/parse_failures"] = telemetry.parse_failures
            metrics[f"{prefix}/truncated"] = telemetry.truncated
            metrics[f"{prefix}/loss"] = telemetry.loss
            self._optional(metrics, f"{prefix}/reward_mean", telemetry.reward_mean)
            self._optional(
                metrics,
                f"{prefix}/advantage_mean",
                telemetry.advantage_mean,
            )
            self._optional(
                metrics,
                f"{prefix}/nonzero_advantage_proportion",
                telemetry.nonzero_advantage_proportion,
            )
            summary = telemetry.ratio_summary
            for name in (
                "mean_old_logprob",
                "mean_new_logprob",
                "mean_ratio",
                "min_ratio",
                "max_ratio",
                "clipped_fraction",
            ):
                self._optional(
                    metrics, f"{prefix}/{name}", getattr(summary, name)
                )
            evidence = telemetry.gradient_evidence
            metrics[f"{prefix}/gradient_norm_status"] = evidence.status.value
            if evidence.status is GradientEvidenceStatus.AVAILABLE:
                metrics[f"{prefix}/gradient_norm"] = evidence.gradient_norm
        metrics["segment/joint/loss"] = plan.joint.total
        metrics["segment/joint/solve_loss"] = plan.joint.solve_contribution
        metrics["segment/joint/scoring_loss"] = plan.joint.scoring_contribution
        metrics["segment/joint/scoring_weight"] = plan.joint.scoring_weight
        return metrics

    def format_group(self, group: SegmentGroupTelemetry) -> dict[str, Any]:
        """Flatten one expanded GRPO group's telemetry into a JSON record."""
        return {
            "uid": group.uid,
            "question_group": group.question_group,
            "segment_type": group.segment_type.value,
            "rows": group.total,
            "effective_tokens": group.effective_tokens,
            "reward_mean": group.reward_mean,
            "advantage_mean": group.advantage_mean,
            "nonzero_advantage_proportion": (
                group.nonzero_advantage_proportion
            ),
            "unique_confidences": group.unique_confidences,
            "accepted": group.accepted,
            "parse_failures": group.parse_failures,
            "truncated": group.truncated,
        }

    def _optional(
        self, metrics: dict[str, Any], key: str, value: Any
    ) -> None:
        if value is not None:
            metrics[key] = value


class SegmentUpdateTelemetryLog:
    """Append-only JSONL log of the segment update seam's runtime records."""

    FILE_NAME = "segment_update_telemetry.jsonl"

    def __init__(
        self, path: Path | None = None, logger: Any = LOGGER
    ) -> None:
        self.path = None if path is None else Path(path)
        self.logger = logger

    @classmethod
    def from_environment(
        cls, environ: Mapping[str, str]
    ) -> SegmentUpdateTelemetryLog:
        directory = environ.get(
            "CYGNUS_SEGMENT_UPDATE_TELEMETRY_DIR"
        ) or environ.get("CYGNUS_REWARD_DIAGNOSTICS_DIR")
        if not directory:
            return cls(None)
        return cls(Path(directory) / cls.FILE_NAME)

    def append(self, payload: Mapping[str, Any]) -> None:
        if self.path is None:
            self.logger.info(
                "segment update telemetry: %s",
                json.dumps(dict(payload), ensure_ascii=False),
            )
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(
                json.dumps(dict(payload), ensure_ascii=False) + "\n"
            )
            handle.flush()

    def load(self) -> list[dict[str, Any]]:
        if self.path is None or not self.path.exists():
            return []
        return [
            json.loads(line)
            for line in self.path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]


class SegmentLossUpdateSeam:
    """Framework-free audit and telemetry seam for the joint segment loss.

    The shared actor applies the joint loss through
    ``cygnus.verl.loss.SegmentPolicy``, which reads the
    ``segment_type`` field of the expanded batch and computes the same
    ``L_solve + lambda * L_scoring`` token-mean loss in ``ppo_loss``. This seam
    stays as the framework-independent audit path: the st arm's runtime path
    constructs it, records the expanded segment rows, and exposes the
    update-plan assembly. Every record carries the explicit
    ``pilot_validation_required`` integration status and the pending real
    FSDP2 gradient-evidence boundary so a loss value or framework-free
    update-plan metric is never mistaken for a measured shared-weight gradient.
    """

    INTEGRATION_STATUS = "pilot_validation_required"
    ACTOR_LOSS_PLUGIN = "cygnus.verl.loss.SegmentPolicy"
    EVIDENCE_GAP = (
        "the actor applies the joint segment loss through "
        "cygnus.verl.loss.SegmentPolicy; its optional "
        "first-step direct segment_gradient observer is wired, but real "
        "FSDP2 shared-weight gradient evidence remains pending until the "
        "training pilot; framework-free update_plan metrics are not that "
        "runtime evidence"
    )

    def __init__(
        self,
        adapter: SegmentLossUpdateAdapter | None = None,
        formatter: SegmentUpdateTelemetryFormatter | None = None,
        telemetry_log: SegmentUpdateTelemetryLog | None = None,
        logger: Any = LOGGER,
    ) -> None:
        self.adapter = adapter or SegmentLossUpdateAdapter()
        self.formatter = formatter or SegmentUpdateTelemetryFormatter()
        self.telemetry_log = telemetry_log or SegmentUpdateTelemetryLog()
        self.logger = logger

    @classmethod
    def from_environment(
        cls, environ: Mapping[str, str]
    ) -> SegmentLossUpdateSeam:
        """Build the seam only for the explicit rubric-rlcr-st arm."""
        return cls(
            adapter=SegmentLossUpdateAdapter.from_environment(environ),
            telemetry_log=SegmentUpdateTelemetryLog.from_environment(environ),
        )

    def record_expanded_batch(
        self, expanded: ExpandedSegmentBatch
    ) -> dict[str, Any]:
        """Record the expanded solve/scoring rows and the integration gap."""
        segments = {segment.value: 0 for segment in SegmentType}
        for row in expanded.rows:
            segments[row.segment_type.value] += 1
        payload = {
            "event": "expanded_batch",
            "actor_joint_loss_integration": self.INTEGRATION_STATUS,
            "actor_loss_plugin": self.ACTOR_LOSS_PLUGIN,
            "evidence_gap": self.EVIDENCE_GAP,
            "loss_mode": JOINT_TOKEN_MEAN_LOSS_MODE,
            "rows": len(expanded.rows),
            "missing_pairs": list(expanded.missing_pairs),
            "segments": segments,
            "telemetry": [
                self.formatter.format_group(group)
                for group in expanded.telemetry
            ],
        }
        self.telemetry_log.append(payload)
        return payload

    def assemble_update_plan(
        self,
        expanded: ExpandedSegmentBatch,
        new_logprobs: Sequence[Sequence[float]],
        gradient_evidence: Sequence[SegmentGradientEvidence] | None = None,
    ) -> SegmentUpdatePlan:
        """Assemble the joint update plan and record its per-segment metrics."""
        plan = self.adapter.assemble(
            expanded, new_logprobs, gradient_evidence
        )
        self.telemetry_log.append(
            {
                "event": "update_plan",
                "actor_joint_loss_integration": self.INTEGRATION_STATUS,
                "actor_loss_plugin": self.ACTOR_LOSS_PLUGIN,
                "evidence_gap": self.EVIDENCE_GAP,
                "loss_mode": JOINT_TOKEN_MEAN_LOSS_MODE,
                "metrics": self.formatter.format(plan),
            }
        )
        return plan



class ActorBatchMaterialRecorder:
    """Save the actual post-GRPO actor inputs without changing the update.

    The fixed synchronous trainer computes old logprobs from the same initial
    actor checkpoint used by rollout. Keep those recomputed values separate
    from the original vLLM sampling logprobs; neither is silently relabelled.
    """

    def __init__(
        self,
        telemetry_log: SegmentUpdateTelemetryLog,
        environ: Mapping[str, str] | None = None,
        tokenizer: Any = None,
        batch_tags: Sequence[Mapping[str, Any]] | None = None,
        bypass_recomputing_logprobs: bool = False,
        training_provenance: Mapping[str, Any] | None = None,
    ) -> None:
        self.telemetry_log = telemetry_log
        self.environ = os.environ if environ is None else environ
        self.tokenizer = tokenizer
        self.batch_tags = batch_tags
        self.bypass_recomputing_logprobs = bool(bypass_recomputing_logprobs)
        self.training_provenance = dict(training_provenance or {})

    def record(
        self,
        data: Any,
        batch_keys: Sequence[str],
        partition_id: str,
        global_step: int,
    ) -> dict[str, Any]:
        if (
            self.environ.get("CYGNUS_ST_GRADIENT_PILOT") != "1"
            or partition_id != "train"
            or int(global_step) != 1
        ):
            return {"path": None, "rows": 0}
        fields = (
            "prompts",
            "responses",
            "response_mask",
            "rollout_log_probs",
            "old_log_probs",
            "advantages",
        )
        missing = [field for field in fields if field not in data.batch]
        if missing:
            raise ValueError(
                "ST pilot actor material requires the real TQ tensors; "
                f"missing {missing!r}"
            )
        batch_tags = self.batch_tags
        if batch_tags is None or len(batch_tags) != len(batch_keys):
            raise ValueError("ST pilot actor material requires the real TQ tags")
        real_indices = [
            index
            for index, tag in enumerate(batch_tags)
            if not tag.get("is_padding", False)
        ]
        if not real_indices:
            raise ValueError("ST pilot actor material has no real rows")
        if len(real_indices) != len(batch_keys):
            data = self._real_rows(data, real_indices)
            batch_keys = [batch_keys[index] for index in real_indices]
        extra_fields = data.batch["extra_fields"]
        response_lengths = [
            int(batch_tags[index]["response_len"]) for index in real_indices
        ]
        batch_tags = [batch_tags[index] for index in real_indices]
        old_logprob_source = (
            "rollout_behavior_bypass"
            if self.bypass_recomputing_logprobs
            else "actor_recomputed_same_initial_checkpoint"
        )
        formula = RewardFormula()
        rows = []
        for index, key in enumerate(batch_keys):
            extra = getattr(extra_fields[index], "data", extra_fields[index])
            if not isinstance(extra, Mapping):
                raise ValueError("ST pilot actor material requires extra_fields")
            segment = dict(extra.get("segment_fields", {}))
            response_length = int(response_lengths[index])
            # to_padded_tensor() right-pads 1D TQ prompts with trailing zeros;
            # prompt_len is the unpadded prompt length recorded by the rollout tag.
            prompt_length = int(batch_tags[index]["prompt_len"])
            prompt_ids = self._ids(data.batch["prompts"][index][:prompt_length])
            response_ids = self._ids(
                data.batch["responses"][index][:response_length]
            )
            mask = self._values(
                data.batch["response_mask"][index][:response_length]
            )
            advantages = self._values(
                data.batch["advantages"][index][:response_length]
            )
            rollout_log_probs = self._values(
                data.batch["rollout_log_probs"][index][:response_length]
            )
            old_log_probs = self._values(
                data.batch["old_log_probs"][index][:response_length]
            )
            lengths = {
                len(response_ids),
                len(mask),
                len(advantages),
                len(rollout_log_probs),
                len(old_log_probs),
            }
            if len(lengths) != 1:
                raise ValueError(
                    "ST pilot actor response, mask, advantage and logprob "
                    f"lengths differ for {key!r}: {sorted(lengths)!r}"
                )
            if any(value not in (0, 1) for value in mask):
                raise ValueError("ST pilot response masks must be binary")
            if any(
                advantage != 0
                for advantage, effective in zip(advantages, mask, strict=True)
                if not effective
            ):
                raise ValueError(
                    "ST pilot zero-mask scoring rows must have zero advantage"
                )
            generation_steps = {
                name: int(extra[name])
                for name in (
                    "global_steps",
                    "min_global_steps",
                    "max_global_steps",
                )
            }
            tag = batch_tags[index]
            for name in ("min_global_steps", "max_global_steps"):
                if generation_steps[name] != int(tag[name]):
                    raise ValueError(
                        "ST rollout generation steps disagree with the TQ tag"
                    )
            outcome = segment.get("outcome")
            confidence = segment.get("confidence")
            accepted = bool(segment.get("accepted", False))
            brier_term = None
            if str(segment["segment_type"]) == "scoring" and accepted:
                if outcome is None or confidence is None:
                    raise ValueError(
                        "ST pilot accepted scoring rows require outcome and confidence"
                    )
                brier_term = formula.brier_term(outcome, confidence)
            elif str(segment["segment_type"]) == "scoring":
                brier_term = 0.0
            rows.append(
                {
                    "key": str(key),
                    "uid": str(data.non_tensor_batch["uid"][index]),
                    "segment_type": str(segment["segment_type"]),
                    "prompt_token_ids": prompt_ids,
                    "response_token_ids": response_ids,
                    "response_mask": mask,
                    "rollout_log_probs": rollout_log_probs,
                    "old_log_probs": old_log_probs,
                    "advantages": advantages,
                    "reward": float(data.batch["rm_scores"][index].sum().item()),
                    "generation_steps": generation_steps,
                    "training_provenance": dict(self.training_provenance),
                    "dataloader_global_step": int(batch_tags[index]["global_steps"]),
                    "brier_term": brier_term,
                    "brier_formula": "1 - (outcome - confidence) ** 2",
                    "accepted": accepted,
                    "parse_status": str(segment.get("parse_status", "")),
                    "failure_reason": segment.get("failure_reason"),
                    "truncated": bool(segment.get("truncated", False)),
                    "confidence": confidence,
                    "outcome": outcome,
                    "question": extra.get("question"),
                    "gold_answer": extra.get("gold_answer"),
                    "prompt_messages": extra.get("raw_prompt"),
                    "response_text": self._decode(response_ids, self.tokenizer),
                    "prompt_text": self._decode(prompt_ids, self.tokenizer),
                }
            )
        path = self._path(global_step)
        if path is None:
            return {
                "path": None,
                "rows": rows,
                "old_logprob_source": old_logprob_source,
            }
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        return {
            "path": str(path),
            "rows": rows if path is None else len(rows),
            "row_count": len(rows),
            "effective_tokens": sum(sum(row["response_mask"]) for row in rows),
            "zero_mask_rows": sum(
                not any(row["response_mask"]) for row in rows
            ),
            "nonzero_advantage_rows": sum(
                any(value != 0 for value in row["advantages"])
                for row in rows
            ),
            "scoring_nonzero_advantage_rows": sum(
                row["segment_type"] == "scoring"
                and any(value != 0 for value in row["advantages"])
                for row in rows
            ),
            "invalid_or_truncated_scoring_rows": sum(
                row["segment_type"] == "scoring"
                and (not row["accepted"] or row["truncated"])
                for row in rows
            ),
            "scope": "post_grpo_pre_actor_update_real_rows",
            "old_logprob_source": old_logprob_source,
            "rollout_logprob_source": "vllm_sampling",
        }

    @staticmethod
    def _real_rows(data: Any, indices: Sequence[int]) -> Any:
        """Filter padded TQ rows without int32 nested-tensor indexing.

        verl's DataProto converts list indices to int32, which is not a valid
        index dtype for jagged nested responses on the fixed torch runtime.
        The TensorDict path accepts the same numpy index array used by the
        trainer's non-padding metrics selection.
        """
        np = importlib.import_module("numpy")
        TensorDict = importlib.import_module("tensordict").TensorDict
        selected = np.asarray(indices, dtype=np.int64)
        return type(data)(
            batch=TensorDict(
                {
                    key: value[selected]
                    for key, value in data.batch.items()
                },
                batch_size=[len(indices)],
            ),
            non_tensor_batch={
                key: value[selected]
                for key, value in data.non_tensor_batch.items()
            },
        )

    def _path(self, global_step: int) -> Path | None:
        if self.telemetry_log.path is None:
            return None
        return self.telemetry_log.path.parent / (
            f"actor-batch-material-step-{int(global_step):06d}.jsonl"
        )

    @staticmethod
    def _ids(tensor: Any) -> list[int]:
        return [int(value) for value in tensor.detach().cpu().tolist()]

    @staticmethod
    def _values(tensor: Any) -> list[float]:
        return [float(value) for value in tensor.detach().cpu().tolist()]

    @staticmethod
    def _decode(token_ids: Sequence[int], tokenizer: Any) -> str:
        if not token_ids or tokenizer is None:
            return ""
        return tokenizer.decode(token_ids, skip_special_tokens=False)


class SegmentTqAdvantageRecorder:
    """Observe the actual GRPO groups after the pinned verl computation.

    This adapter never computes or replaces an advantage. It reads the same
    padded DataProto that the pinned trainer writes back to TransferQueue and
    records row-level advantage statistics, keeping zero-masked scoring rows
    visible in reward, group-size and parse diagnostics. The separate
    ActorBatchMaterialRecorder runs only after the nested advantage write-back
    and old-logprob computation, immediately before the shared actor update.
    """

    @classmethod
    def from_environment(
        cls, environ: Mapping[str, str]
    ) -> SegmentTqAdvantageRecorder:
        if environ.get("CYGNUS_SCORING_ARM") != ARM_NAME:
            raise ValueError("ST TQ advantage telemetry requires rubric-rlcr-st")
        mode = environ.get("CYGNUS_SEGMENT_LOSS_MODE")
        if mode != JOINT_TOKEN_MEAN_LOSS_MODE:
            raise ValueError(
                "ST TQ advantage telemetry requires joint_token_mean, got "
                f"{mode!r}"
            )
        return cls(
            telemetry_log=SegmentUpdateTelemetryLog.from_environment(environ)
        )

    def __init__(
        self, telemetry_log: SegmentUpdateTelemetryLog | None = None
    ) -> None:
        self.telemetry_log = telemetry_log or SegmentUpdateTelemetryLog()

    def record(
        self,
        data: Any,
        batch_keys: Sequence[str],
        partition_id: str,
        global_step: int,
    ) -> dict[str, Any]:
        rows = self._rows(data, batch_keys)
        groups = self._groups(rows)
        payload = {
            "event": "grpo_advantage",
            "actor_joint_loss_integration": (
                SegmentLossUpdateSeam.INTEGRATION_STATUS
            ),
            "evidence_gap": SegmentLossUpdateSeam.EVIDENCE_GAP,
            "partition_id": partition_id,
            "global_step": int(global_step),
            "rows": len(rows),
            "groups": groups,
        }
        self.telemetry_log.append(payload)
        return payload

    def _rows(
        self, data: Any, batch_keys: Sequence[str]
    ) -> list[dict[str, Any]]:
        extra_fields = list(data.batch["extra_fields"])
        uids = [str(value) for value in data.non_tensor_batch["uid"]]
        if not (len(batch_keys) == len(uids) == len(extra_fields)):
            raise ValueError("ST GRPO telemetry fields have inconsistent row counts")
        sessions: dict[str, str] = {}
        rows = []
        for index, (key, uid, extra) in enumerate(
            zip(batch_keys, uids, extra_fields, strict=True)
        ):
            fields = self._segment_fields(extra)
            segment = str(fields["segment_type"])
            session = self._session(key, uid, segment, fields)
            previous = sessions.setdefault(session, segment)
            if previous != segment:
                raise ValueError(
                    f"ST TQ session {session!r} mixes segment types "
                    f"{previous!r} and {segment!r}; scoring advantages must "
                    "not broadcast to solve rows"
                )
            mask = data.batch["response_mask"][index].bool()
            advantages = data.batch["advantages"][index][mask]
            reward = float(data.batch["rm_scores"][index].sum().item())
            row_advantage = (
                float(advantages.mean().item()) if advantages.numel() else 0.0
            )
            rows.append(
                {
                    "key": key,
                    "uid": uid,
                    "question_group": str(fields["question_group"]),
                    "segment_type": segment,
                    "reward": reward,
                    "effective_tokens": int(mask.sum().item()),
                    "advantage": row_advantage,
                    "nonzero_advantage": bool((advantages != 0).any().item()),
                    "confidence": fields.get("confidence"),
                    "accepted": bool(fields.get("accepted", False)),
                    "parse_status": str(fields.get("parse_status", "")),
                    "failure_reason": fields.get("failure_reason"),
                    "truncated": bool(fields.get("truncated", False)),
                }
            )
        return rows

    def _segment_fields(self, extra: Any) -> Mapping[str, Any]:
        extra = getattr(extra, "data", extra)
        if not isinstance(extra, Mapping):
            raise ValueError("ST GRPO telemetry requires per-row extra_fields")
        fields = extra.get("segment_fields")
        if not isinstance(fields, Mapping):
            raise ValueError("ST GRPO telemetry requires segment_fields")
        return fields

    def _session(
        self,
        key: str,
        uid: str,
        segment: str,
        fields: Mapping[str, Any],
    ) -> str:
        parts = key.rsplit("_", 2)
        if len(parts) != 3:
            raise ValueError(f"invalid ST trajectory key {key!r}")
        session = f"{parts[0]}_{parts[1]}"
        int(parts[2])
        expected_uid = f"{fields['question_group']}:{segment}"
        if uid != expected_uid:
            raise ValueError(
                f"ST GRPO uid {uid!r} does not match {expected_uid!r}"
            )
        if not session.startswith(f"{fields['question_group']}_{segment}_"):
            raise ValueError(
                f"ST trajectory key {key!r} does not isolate the {segment} "
                "session from the raw prompt uid"
            )
        return session

    def _groups(self, rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        order: list[str] = []
        grouped: dict[str, list[Mapping[str, Any]]] = {}
        for row in rows:
            uid = str(row["uid"])
            if uid not in grouped:
                order.append(uid)
                grouped[uid] = []
            grouped[uid].append(row)
        return [self._group(uid, grouped[uid]) for uid in order]

    def _group(
        self, uid: str, rows: Sequence[Mapping[str, Any]]
    ) -> dict[str, Any]:
        confidences = {
            float(row["confidence"])
            for row in rows
            if row["accepted"] and row["confidence"] is not None
        }
        parse_failures = sum(
            1
            for row in rows
            if row["parse_status"] == "failed"
            and row["failure_reason"] != "truncated"
        )
        return {
            "uid": uid,
            "question_group": rows[0]["question_group"],
            "segment_type": rows[0]["segment_type"],
            "rows": len(rows),
            "effective_tokens": sum(int(row["effective_tokens"]) for row in rows),
            "reward_mean": sum(float(row["reward"]) for row in rows) / len(rows),
            "advantage_mean": (
                sum(float(row["advantage"]) for row in rows) / len(rows)
            ),
            "nonzero_advantage_proportion": (
                sum(1 for row in rows if row["nonzero_advantage"]) / len(rows)
            ),
            "unique_confidences": len(confidences),
            "accepted": sum(1 for row in rows if row["accepted"]),
            "parse_failures": parse_failures,
            "truncated": sum(1 for row in rows if row["truncated"]),
        }
