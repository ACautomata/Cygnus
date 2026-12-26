"""Fixed launch environment shared by plan and execution."""

import os
from collections.abc import Mapping
from dataclasses import dataclass

from cygnus.hotpotqa.model import HotpotQaExperimentContract, HotpotQaLaunchPolicy


@dataclass(frozen=True)
class HotpotQaShellContract:
    """Renders fixed full/smoke defaults without another constants table."""

    def defaults(
        self, mode: str, env: Mapping[str, str] = os.environ
    ) -> dict[str, str]:
        profile = HotpotQaLaunchPolicy().profile(mode)
        contract = HotpotQaExperimentContract
        values: dict[str, object] = {
            "TOTAL_STEPS": profile.total_steps,
            "TRAIN_BATCH": profile.train_batch,
            "MINI_BATCH": profile.mini_batch,
            "SAVE_FREQ": profile.save_frequency,
            "RESUME_MODE": profile.resume_mode,
            "ROLLOUT_N": contract.ROLLOUT_N,
            "MICRO_BATCH": contract.MICRO_BATCH,
            "MAX_PROMPT_LEN": contract.MAX_PROMPT_LENGTH,
            "MAX_RESPONSE_LEN": contract.MAX_RESPONSE_LENGTH,
            "MAX_MODEL_LEN": contract.MIN_SCORING_CONTEXT,
            "SCORING_MAX_TOKENS": contract.SCORING_MAX_TOKENS,
            "SCORING_REASK_MAX_TOKENS": contract.SCORING_REASK_MAX_TOKENS,
            "SCORING_CONCURRENCY": contract.SCORING_CONCURRENCY,
            "REWARD_NUM_WORKERS": contract.REWARD_NUM_WORKERS,
            "TENSOR_PARALLEL": contract.TENSOR_PARALLEL,
            "GPU_MEM_UTIL": contract.GPU_MEMORY_UTILIZATION,
            "OPTIMIZER_OFFLOAD": "true" if contract.OPTIMIZER_OFFLOAD else "false",
            "FSDP_OFFLOAD_POLICY": "true" if contract.FSDP_OFFLOAD_POLICY else "false",
        }
        rendered = {key: str(value) for key, value in values.items()}
        overridden = {key: value for key, value in rendered.items() if key in env}
        if overridden:
            names = ", ".join(sorted(overridden))
            raise ValueError(
                f"HotPotQA fixed contract rejects environment overrides: {names}"
            )
        return rendered
