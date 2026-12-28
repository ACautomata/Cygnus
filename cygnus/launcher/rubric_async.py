"""Colocated asynchronous rollouts with deferred rubric scoring."""

from pathlib import Path
from typing import Mapping


class DeferredScoring:
    worker_settings = {
        "ROLLOUT_N": "ROLLOUT_N",
        "DEFERRED_SCORING": "DEFERRED_SCORING",
        "SCORING_MAX_TOKENS": "SCORING_MAX_TOKENS",
        "SCORING_REASK_MAX_TOKENS": "SCORING_REASK_MAX_TOKENS",
        "SCORING_CONCURRENCY": "SCORING_CONCURRENCY",
        "RUN_NAME": "RUN_NAME",
        "SOURCE_REVISION": "RUN_SHA",
        "HEALTH_ENABLED": "HEALTH_ENABLED",
    }

    def configure(self, v: dict[str, str], environ: Mapping[str, str]) -> None:
        if environ.get("SCORING_ARM"):
            raise ValueError(
                "rubric-rlcr-st requires synchronous scoring training; asynchronous "
                f"deferred scoring is not supported (SCORING_ARM={environ['SCORING_ARM']})"
            )
        defaults = {
            "DATA_DIR": str(Path(v["PROJECT_ROOT"]) / "data/big-math-digits"),
            "SAVE_FREQ": "12",
            "CONFIDENCE_SOURCE": "none",
            "REWARD_NUM_WORKERS": "8",
            "DEFERRED_SCORING": "1",
            "SCORING_MAX_TOKENS": "512",
            "SCORING_REASK_MAX_TOKENS": "20",
            "SCORING_CONCURRENCY": "64",
            "HEALTH_ENABLED": "0",
        }
        v.update(
            {key: environ.get(key) or default for key, default in defaults.items()}
        )
        # The rubric quotes the solve segment in addition to its assistant turn.
        v["MAX_MODEL_LEN"] = environ.get("MAX_MODEL_LEN") or str(
            int(v["MAX_PROMPT_LEN"]) + 2 * int(v["MAX_RESPONSE_LEN"]) + 1024
        )

    def prepare(self, v: dict[str, str], env: dict[str, str], run: Path) -> None:
        rollout = run / "reward_diagnostics_rollout"
        evidence = run / "deferred_scoring"
        rollout.mkdir(exist_ok=True)
        evidence.mkdir(exist_ok=True)
        v["EVIDENCE_DIR"] = str(evidence)
        env.update(
            CYGNUS_REWARD_DIAGNOSTICS_DIR=str(rollout),
            CYGNUS_DEFERRED_DIAGNOSTICS_DIR=str(run / "reward_diagnostics"),
            CYGNUS_DEFERRED_SCORING_DIR=str(evidence),
        )
        for name, key in self.worker_settings.items():
            env[f"CYGNUS_{name}"] = v[key]

    def metadata(self, v: dict[str, str]) -> str:
        return f"""ckpt_root={v["CKPT_ROOT"]} ckpt_dir={v["CKPT_DIR"]}
reward_num_workers={v["REWARD_NUM_WORKERS"]}
deferred_scoring={v["DEFERRED_SCORING"]} evidence_dir={v["EVIDENCE_DIR"]} diagnostics_dir={v["DIAG_DIR"]} placeholder_diagnostics_dir={v["ROLLOUT_DIAG_DIR"]}
scoring_max_tokens={v["SCORING_MAX_TOKENS"]} reask_max_tokens={v["SCORING_REASK_MAX_TOKENS"]} concurrency={v["SCORING_CONCURRENCY"]}
"""

    def overrides(self, v: dict[str, str]) -> list[str]:
        ray = "+ray_kwargs.ray_init.runtime_env.env_vars.CYGNUS_"
        return [
            f"trainer.v1.sampler.custom_sampler.path={v['REPO_ROOT']}/cygnus/adapters/deferred_sampling.py",
            "trainer.v1.sampler.custom_sampler.name=CygnusDeferredScoringReplayBuffer",
            f"reward.num_workers={v['REWARD_NUM_WORKERS']}",
            f"{ray}DEFERRED_SCORING_DIR={v['EVIDENCE_DIR']}",
            f"{ray}DEFERRED_DIAGNOSTICS_DIR={v['DIAG_DIR']}",
            *(f'{ray}{name}="{v[key]}"' for name, key in self.worker_settings.items()),
        ]

    def summaries(self, run: Path) -> list[list[str]]:
        return [
            [
                "scoring-costs",
                str(run / "reward_summary.json"),
                str(run / "metrics.jsonl"),
                str(run / "scoring_costs.json"),
            ],
            [
                "deferred-scoring",
                str(run / "deferred_scoring"),
                str(run / "deferred_scoring_summary.json"),
            ],
        ]
