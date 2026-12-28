"""Public business-contract seam for HotPotQA experiment and dataset invariants."""

from cygnus.hotpotqa.model import (
    HotpotQaCheckpointContract,
    HotpotQaDatasetContract,
    HotpotQaDeferredWeightPolicy,
    HotpotQaExperimentContract,
    HotpotQaFullRunPolicy,
)
import unittest
import tempfile
from pathlib import Path


class TestHotpotQaModel(unittest.TestCase):

    def _tmp_path(self):
        folder = tempfile.TemporaryDirectory(prefix="cygnus-test-")
        self.addCleanup(folder.cleanup)
        return Path(folder.name).resolve()

    def test_full_and_smoke_scales_share_one_checkpoint_contract(self):
        contract = HotpotQaExperimentContract()

        assert contract.scale("full").save_steps == (60, 120, 180, 240, 300, 312)
        assert contract.scale("smoke").save_steps == (4,)
        assert HotpotQaDatasetContract.TRAIN_COUNT == 20_000
        assert HotpotQaDatasetContract.TEST_COUNT == 500
        assert contract.MIN_SCORING_CONTEXT == 7168
        assert contract.WORLD_SIZE == 8

    def test_checkpoint_rule_names_every_recoverable_rank_file(self):
        contract = HotpotQaCheckpointContract()

        assert len(contract.required_rank_files()) == 24
        assert contract.required_step_files(4)[0].as_posix() == "data.pt"
        assert contract.recoverable_final_step("full") == 312
        assert contract.recoverable_final_step("smoke") == 4

    def test_weight_policy_rejects_future_reask_and_stale_generation(self):
        payload = {
            "trainer_steps": [1],
            "solve_weight_steps": {"0": 2},
            "scoring_weight_steps": {"0": 2},
            "weight_step_pairs": {"1->0": 2},
            "rollouts_scored_after_generation_version": 0,
            "version_gap_generation_to_scoring": {"min": -1, "max": -1, "mean": -1},
            "kernel_parse_status_counts": {"reasked_success": 1},
            "by_step": {"1": {"scoring_weight_steps": {"0": 2}, "reask_weight_steps": {"4": 1}}},
        }

        problems = HotpotQaDeferredWeightPolicy().validate(payload, 1)

        assert any("生成版本晚于" in problem.message for problem in problems)
        assert any("reask_weight_steps" in problem.message for problem in problems)

    def test_full_run_rule_binds_only_the_final_checkpoint(self):
        tmp_path = self._tmp_path()
        run_dir = tmp_path / "cygnus" / "hotpotqa-full-run" / "runs"
        paths = HotpotQaFullRunPolicy().bind(
            run_dir,
            {
                "EXPERIMENT_MODE": "full",
                "TOTAL_STEPS": "312",
                "RUN_NAME": "hotpotqa-full-run",
                "CKPT_DIR": str(run_dir.parent / "checkpoints"),
            },
        )

        assert paths.run_name == "hotpotqa-full-run"
        assert paths.checkpoint_step == 312
        assert paths.ckpt_dir == run_dir.parent / "checkpoints"

    def test_weight_policy_rejects_contradictory_global_and_step_counts(self):
        payload = {
            "n": 1,
            "trainer_steps": [1],
            "solve_weight_steps": {"0": 1},
            "scoring_weight_steps": {"0": 2},
            "weight_step_pairs": {"0->0": 2},
            "rollouts_scored_after_generation_version": 0,
            "version_gap_generation_to_scoring": {"min": 0, "max": 0, "mean": 0},
            "kernel_parse_status_counts": {"success": 1},
            "by_step": {"1": {"n": 1, "scoring_weight_steps": {"0": 1}}},
        }

        problems = HotpotQaDeferredWeightPolicy().validate(payload, 1)

        assert any("计数" in problem.message for problem in problems)

    def test_weight_policy_requires_missing_reask_versions_even_after_imputation(self):
        payload = {
            "n": 1,
            "trainer_steps": [1],
            "solve_weight_steps": {"0": 1},
            "scoring_weight_steps": {"0": 1},
            "weight_step_pairs": {"0->0": 1},
            "rollouts_scored_after_generation_version": 0,
            "version_gap_generation_to_scoring": {"min": 0, "max": 0, "mean": 0},
            "kernel_parse_status_counts": {"success": 1},
            "by_step": {
                "1": {
                    "n": 1,
                    "scoring_weight_steps": {"0": 1},
                    "reask_count": 1,
                }
            },
        }

        problems = HotpotQaDeferredWeightPolicy().validate(payload, 1)

        assert any("reask_weight_steps" in problem.message for problem in problems)
