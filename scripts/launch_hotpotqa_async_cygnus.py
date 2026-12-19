"""Shell-facing values derived from the inner HotPotQA experiment contract."""

from __future__ import annotations

import argparse
import os
import shlex
import sys
from dataclasses import dataclass

from cygnus.hotpotqa.model import HotpotQaExperimentContract, HotpotQaLaunchPolicy


@dataclass(frozen=True)
class HotpotQaShellContract:
    """Renders fixed full/smoke defaults without another constants table."""

    def defaults(self, mode: str) -> dict[str, str]:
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
        overridden = {
            key: value for key, value in rendered.items()
            if key in os.environ
        }
        if overridden:
            names = ", ".join(sorted(overridden))
            raise ValueError(
                f"HotPotQA fixed contract rejects environment overrides: {names}"
            )
        return rendered


class HotpotQaShellContractCommand:
    def run(self, argv: list[str]) -> int:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("mode", choices=("full", "smoke"))
        args = parser.parse_args(argv)
        try:
            values = HotpotQaShellContract().defaults(args.mode)
        except ValueError as error:
            print(f"ERROR: {error}", file=sys.stderr)
            return 2
        for key, value in values.items():
            print(f"{key}={shlex.quote(value)}")
        return 0


def main(argv: list[str] | None = None) -> int:
    return HotpotQaShellContractCommand().run(argv or sys.argv[1:])


if __name__ == "__main__":
    raise SystemExit(main())
