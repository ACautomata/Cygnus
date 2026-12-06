# verl framework patches for T4

These patches apply inside `third_party/verl`. They are applied by
`scripts/apply_dcu_patches.sh`, which also verifies that no other tracked
changes exist.

`0004-linear-lr-scheduler.patch` adds the paper's `linear` LR schedule to the
FSDP2 optimizer path. verl 0.9 accepted only `constant` and `cosine`; the
patch adds `get_linear_schedule_with_warmup` and the corresponding config and
engine branches.

`0005-truncated-rollout-mask.patch` keeps vLLM's `finish_reason="length"` in
`stop_reason` and sets `response_mask=0` for a length-truncated rollout in the
single-turn agent loop. The rollout therefore contributes no token gradient.
It still enters the GRPO group mean because the advantage estimator reads the
reward, not the mask; excluding it from group statistics would require dropping
the sample from the batch.

`0006-rollout-corr-distribution.patch` adds the quantile and histogram metrics
of the applied token-level IS weights to `compute_is_metrics`. The computation
lives in `cygnus/adapters/rollout_correction.py` (pure Python, on PYTHONPATH);
verl only converts the masked tensor to a Python list. The metric keys keep the
helper's `rollout_corr/` prefix, for example
`rollout_corr/rollout_is_quantile_p50` and
`rollout_corr/rollout_is_histogram_0.00_0.25`.
