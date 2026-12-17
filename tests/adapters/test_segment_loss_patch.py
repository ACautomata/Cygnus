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

    def source(self) -> str:
        return self.losses.read_text(encoding="utf-8")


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

    # Each segment is normalized by its own global effective-token count.
    assert 'loss_agg_mode="token-sum"' in source
    assert "torch.distributed.all_reduce(global_counts" in source
    assert "solve_loss = solve_sum / solve_tokens.clamp(min=1.0)" in source
    assert "scoring_loss = scoring_sum / scoring_tokens.clamp(min=1.0)" in source
    assert "joint_loss = solve_loss + scoring_weight * scoring_loss" in source
    # Both segments keep their own ratio/clip through the vanilla policy loss.
    assert "response_mask=solve_mask" in source
    assert "response_mask=scoring_mask" in source
    assert "rollout_is_weights=rollout_is_weights" in source
    # Per-segment telemetry and the scoring weight provenance.
    assert 'segment_metrics[f"segment/{segment}/loss"]' in source
    assert 'segment_metrics["segment/joint/scoring_weight"]' in source


def test_patch_activates_only_for_the_explicit_st_mode_and_fails_fast(tmp_path):
    source = PatchedLossTree(tmp_path).source()

    assert (
        'if os.environ.get(SEGMENT_LOSS_MODE_ENV, "") == SEGMENT_LOSS_MODE_JOINT_TOKEN_MEAN:'
        in source
    )
    assert "requires a per-row " in source
    assert "unsupported segment_type values" in source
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
    assert "M verl/workers/utils/losses.py" in text


def test_seam_names_the_actor_loss_patch_and_keeps_the_gradient_evidence_gap(
    tmp_path,
):
    assert SegmentLossUpdateSeam.ACTOR_LOSS_PATCH == (
        "patches/verl/0007-segment-token-mean-loss.patch"
    )
    assert "gradient" in SegmentLossUpdateSeam.EVIDENCE_GAP
    assert SegmentLossUpdateSeam.INTEGRATION_STATUS == "pilot_validation_required"
    assert PATCH.exists()


@pytest.mark.parametrize(
    "fragment",
    [
        "def _read_segment_types(data: TensorDict)",
        "if hasattr(value, \"tolist\"):",
        "solve_rows = torch.tensor(",
        "scoring_rows = torch.tensor(",
        "solve_mask = response_mask & solve_rows.unsqueeze(-1)",
        "scoring_mask = response_mask & scoring_rows.unsqueeze(-1)",
    ],
)
def test_patch_derives_segment_masks_from_the_per_row_segment_type(fragment):
    assert fragment in PATCH.read_text(encoding="utf-8")
