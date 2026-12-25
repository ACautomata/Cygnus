"""Audit the rubric-rlcr-st actor joint segment loss patch and its wiring."""

from __future__ import annotations

from pathlib import Path

import pytest

from cygnus.adapters.segment_loss_update import SegmentLossUpdateSeam
from tests.adapters.test_dcu_patches import AuditedBaseFixture

ROOT = Path(__file__).resolve().parents[2]
PATCH = ROOT / "patches" / "verl" / "0007-segment-token-mean-loss.patch"
ST_CONFIG = ROOT / "configs" / "verl" / "rubric-rlcr-st.yaml"
SYNC_LAUNCHER = ROOT / "scripts" / "launch_rubric_rlcr_cygnus.sh"
APPLY_SCRIPT = ROOT / "scripts" / "apply_dcu_patches.sh"


class PatchedLossTree:
    """Apply the audited verl patches to a reconstructed base tree."""

    def __init__(self, path: Path) -> None:
        self.fixture = AuditedBaseFixture(path)
        self.fixture.apply_audited_patches()
        self.losses = (
            self.fixture.submodule / "verl" / "workers" / "utils" / "losses.py"
        )
        self.transformer = (
            self.fixture.submodule
            / "verl"
            / "workers"
            / "engine"
            / "fsdp"
            / "transformer_impl.py"
        )

    def source(self) -> str:
        return self.losses.read_text(encoding="utf-8")

    def transformer_source(self) -> str:
        return self.transformer.read_text(encoding="utf-8")


def test_patch_applies_to_the_audited_base_and_adds_the_segment_loss(tmp_path):
    tree = PatchedLossTree(tmp_path)

    source = tree.source()
    assert "verl/workers/utils/losses.py" in PATCH.read_text(encoding="utf-8")
    assert "def _segment_token_mean_policy_loss(" in source
    assert 'SEGMENT_LOSS_MODE_ENV = "CYGNUS_SEGMENT_LOSS_MODE"' in source
    assert 'SEGMENT_LOSS_MODE_JOINT_TOKEN_MEAN = "joint_token_mean"' in source
    assert 'SCORING_LOSS_WEIGHT_ENV = "CYGNUS_SCORING_LOSS_WEIGHT"' in source


def test_patch_computes_separate_token_means_and_combines_with_the_weight(tmp_path):
    source = PatchedLossTree(tmp_path).source()

    # The pinned loss delegates its real arithmetic to the Cygnus adapter;
    # numerical behavior is exercised with real torch in test_segment_actor.py.
    assert "JointSegmentActorLoss(trace=SEGMENT_LOSS_TRACE).compute(" in source
    assert "segment_batch_num_tokens" in source
    assert "SegmentMiniBatchNormalizer().prepare" in PATCH.read_text(
        encoding="utf-8"
    )


def test_patch_activates_only_for_the_explicit_st_mode_and_fails_fast(tmp_path):
    source = PatchedLossTree(tmp_path).source()

    assert (
        'if os.environ.get(SEGMENT_LOSS_MODE_ENV, "") == SEGMENT_LOSS_MODE_JOINT_TOKEN_MEAN:'
        in source
    )
    assert "requires a per-row " in source
    assert 'if loss_agg_mode != "token-mean":' in source
    assert 'if loss_mode != "vanilla":' in source
    # The default path keeps the original single merged token-mean call.
    assert "    else:\n        pg_loss, pg_metrics = policy_loss_fn(" in source


def test_st_arm_recipe_and_launcher_enable_the_segment_loss_mode():
    config = ST_CONFIG.read_text(encoding="utf-8")
    launcher = SYNC_LAUNCHER.read_text(encoding="utf-8")

    assert "actor_rollout_ref.actor.loss_agg_mode: token-mean" in config
    assert "algorithm.adv_estimator: grpo" in config
    assert 'SEGMENT_LOSS_MODE="joint_token_mean"' in launcher
    assert 'export CYGNUS_SEGMENT_LOSS_MODE="${SEGMENT_LOSS_MODE}"' in launcher
    assert 'export CYGNUS_SCORING_LOSS_WEIGHT="${SCORING_LOSS_WEIGHT}"' in launcher
    assert "env_vars.CYGNUS_SEGMENT_LOSS_MODE=" in launcher
    assert "env_vars.CYGNUS_SCORING_LOSS_WEIGHT=" in launcher
    # Only the st arm sets the joint loss mode; the old arm never does.
    assert launcher.count('SEGMENT_LOSS_MODE="joint_token_mean"') == 1


def test_apply_script_includes_the_segment_loss_patch():
    text = APPLY_SCRIPT.read_text(encoding="utf-8")

    assert "0007-segment-token-mean-loss.patch" in text
    assert "0009-st-expanded-batch-validation.patch" in text
    assert "M verl/workers/utils/losses.py" in text
    assert "M verl/utils/config.py" in text


def test_st_patch_validates_expanded_rows_without_changing_the_old_arm(tmp_path):
    fixture = AuditedBaseFixture(tmp_path)
    fixture.apply_audited_patches()
    source = (
        fixture.submodule / "verl" / "utils" / "config.py"
    ).read_text(encoding="utf-8")

    assert "SegmentExpandedBatchValidation().prompt_rows(" in source
    assert "train_batch_size=config.data.train_batch_size" in source
    assert "actor_config.validate(n_gpus, prompt_rows," in source
    assert "actor_config.validate(n_gpus, config.data.train_batch_size," not in source




def test_fsdp_pilot_passes_actual_actor_inputs_to_the_gradient_observer():
    patch = PATCH.read_text(encoding="utf-8")
    assert 'metrics.pop("segment_gradient_inputs", {})' in patch
    assert "return terms, inputs" in patch
    assert "solve_loss=terms[\"solve\"]" in patch
    assert "scoring_loss=terms[\"scoring\"]" in patch
    assert "input_metrics=inputs" in patch


def test_fsdp_pilot_captures_leaf_gradients_without_touching_shared_accumulation(tmp_path):
    source = PatchedLossTree(tmp_path).transformer_source()

    assert "class FSDPDirectGradientShard:" in source
    assert "gradient_shards.append(" in source
    assert "self.get_data_parallel_group()" in source
    assert "self.get_data_parallel_size()" in source
    assert "fsdp_param.unsharded_param.register_post_accumulate_grad_hook(" in source
    assert "def begin(self):" in source
    assert "def process(self):" in source
    assert "def end(self):" in source
    assert "self._handle.remove()" in source
    assert "parameter.grad = None" in source
    assert 'gradient.detach().to(device="cpu", copy=True)' in source
    capture = source.index("def _capture(self, parameter):")
    end = source.index("def map(self, gradient):", capture)
    assert "all_reduce" not in source[capture:end]
    process = source.index("def process(self):")
    assert "return self.map(captured)" in source[process:]
    assert "_chunk_with_empty" in source and "_from_local_no_grad" in source
    assert "shard = self._averaged_shard(chunks, mesh)" in source
    assert "if mesh.shard_mesh_size != self._dp_size:" in source
    assert "op=dist.ReduceOp.AVG" in source
    assert "piece.copy_(shard.narrow(0, start, count))" in source
    assert 'dtype=torch.float32, device="cpu"' in source
    assert 'gradient.to(device="cuda", dtype=torch.float32).clone()' not in source
    assert "scale=int(dp_size) ** 2" not in PATCH.read_text(encoding="utf-8")
    assert "tuple(shard.shape) != tuple(fsdp_param.sharded_size)" in source
    assert "return self._from_local(shard, fsdp_param._sharding_spec)" in source
    assert "if fsdp_param.is_dtensor:" in source


def test_fsdp_pilot_measures_before_the_joint_backward_and_restores_its_gradients():
    patch = PATCH.read_text(encoding="utf-8")

    assert 'metrics.pop("segment_gradient_terms", None)' in patch
    assert "gradient_observer = DirectSegmentGradientEvidence()" in patch
    assert "SegmentGradientPilot.enabled(os.environ, global_step)" in patch
    assert "gradient_pilot = SEGMENT_LOSS_TRACE.activate(" in patch
    observer = patch.index("_observe_segment_gradients(")
    backward = patch.index("                        loss.backward()")
    assert observer < backward
    assert patch.index("gradient_observer.restore()", observer) < backward
    record = patch.index("_record_segment_gradients(self, data, gradient_observer)")
    assert backward < record
    assert "get_requires_gradient_sync()" not in patch
    assert "set_requires_gradient_sync(False)" in patch
    assert patch.index("gradient_observer.restore()") < patch.index(
        "scaler.scale(loss).backward()"
    )
    assert "loss.backward(retain_graph=terms is not None)" not in patch


def test_fsdp_pilot_restores_the_sync_state_for_each_ordinary_joint_backward(
    tmp_path,
):
    source = PatchedLossTree(tmp_path).transformer_source()

    restore = """                        finally:
                            gradient_observer.restore()
                            self.module.set_requires_gradient_sync(
                                micro_batch_idx == len(micro_batches) - 1
                            )"""
    assert restore in source
    for backward in (
        "scaler.scale(loss).backward()",
        "loss.backward()",
    ):
        assert source.index(restore) < source.index(backward)


def test_fsdp_pilot_restores_sync_even_when_observation_fails(tmp_path):
    source = PatchedLossTree(tmp_path).transformer_source()

    observer = source.index("_observe_segment_gradients(")
    restore = source.index("gradient_observer.restore()", observer)
    assert source.index("finally:", observer) < restore
    sync_restore = (
        "self.module.set_requires_gradient_sync(\n"
        "                                micro_batch_idx == len(micro_batches) - 1\n"
        "                            )"
    )
    assert restore < source.index(sync_restore, observer)


def test_fsdp_and_policy_loss_share_the_worker_local_trace():
    patch = PATCH.read_text(encoding="utf-8")

    assert patch.count("SEGMENT_LOSS_TRACE = SegmentLossTrace()") == 1
    assert "from verl.workers.engine.fsdp.transformer_impl import SEGMENT_LOSS_TRACE" in patch
    assert "JointSegmentActorLoss(trace=SEGMENT_LOSS_TRACE).compute(" in patch
    assert "gradient_pilot = SEGMENT_LOSS_TRACE.activate(" in patch
    assert "SEGMENT_LOSS_TRACE.enabled = False" in patch


def test_seam_names_the_actor_loss_patch_and_keeps_the_gradient_evidence_gap(
    tmp_path,
):
    assert SegmentLossUpdateSeam.ACTOR_LOSS_PATCH == (
        "patches/verl/0007-segment-token-mean-loss.patch"
    )
    assert "gradient" in SegmentLossUpdateSeam.EVIDENCE_GAP
    assert SegmentLossUpdateSeam.INTEGRATION_STATUS == "pilot_validation_required"
    assert PATCH.exists()


def test_patch_delegates_per_row_segment_parsing_to_the_adapter():
    patch = PATCH.read_text(encoding="utf-8")

    assert "def _read_segment_types(data: TensorDict)" in patch
    assert "SegmentMiniBatchNormalizer.segment_types(data)" in patch
