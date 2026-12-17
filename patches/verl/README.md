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

`0007-segment-token-mean-loss.patch` is the actor-side joint segment loss of
the `rubric-rlcr-st` arm (ADR-0008, ticket #148). It changes `ppo_loss` in
`verl/workers/utils/losses.py` to read the per-row `segment_type` non-tensor
field that `DualSegmentBatchExpander` writes into the expanded batch and to
compute two separate token-mean PPO losses:

    L_solve   = sum over solve tokens   of the PPO surrogate / N_solve
    L_scoring = sum over scoring tokens of the PPO surrogate / N_scoring
    L         = L_solve + lambda * L_scoring

`N_solve` and `N_scoring` are the global effective-token counts of each segment
(all-reduced over the data-parallel group), so the much longer solve segment
does not set the scoring weight through token count. Both segments keep their
own old logprob, importance ratio, PPO clip, dual-clip lower bound, and rollout
correction weights because the patch reuses the configured vanilla policy loss
function on each segment mask. Invalid or length-truncated scoring rows carry
`response_mask=0`, so they contribute no scoring tokens and no scoring loss. A
segment with zero effective tokens contributes exactly zero loss (no NaN).

The patch is inert unless the actor process sees
`CYGNUS_SEGMENT_LOSS_MODE=joint_token_mean`. The synchronous launcher exports
that variable (and `CYGNUS_SCORING_LOSS_WEIGHT`, the `lambda` of the arm, default
`1.0`) for the `rubric-rlcr-st` arm only, both in the driver environment and in
`ray_kwargs.ray_init.runtime_env.env_vars`, so every other arm keeps the default
merged token-mean loss unchanged. When the mode is active the patch fails fast
if `segment_type` is missing, has values other than `solve`/`scoring`, or if
`loss_agg_mode` is not `token-mean` or `policy_loss.loss_mode` is not `vanilla`.
The joint loss is reported as `actor/pg_loss`; the patch also emits
`segment/{solve,scoring}/{loss,effective_tokens,pg_clipfrac,ppo_kl,pg_clipfrac_lower}`
and `segment/joint/scoring_weight` metrics.

Per-segment gradient norms are not measured inside the actor: FSDP2 accumulates
one joint backward over the combined loss, and a per-segment norm would need a
separate backward pass. That evidence gap is recorded explicitly by
`SegmentLossUpdateSeam` (`segment/<type>/gradient_norm_status=unavailable` in
the segment update telemetry) and must be closed by the training pilot, not by
the loss value. `cygnus/adapters/segment_loss_update.py` remains the
framework-free audit and telemetry seam for the same math; the patch is the
runtime implementation that actually reaches the shared actor update.
