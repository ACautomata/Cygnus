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
