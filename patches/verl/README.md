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

Before FSDP splits a mini batch into micro batches, the patched engine calls
`SegmentMiniBatchNormalizer.prepare`. It computes `N_solve` and `N_scoring`
once for that mini batch and all-reduces them over the data-parallel group.
The patched `ppo_loss` then delegates to `JointSegmentActorLoss`, which reuses
vanilla PPO with `token-sum` and divides by those same mini-batch denominators.
Consequently differently sized micro batches cannot change the joint objective
by averaging independent micro-batch means; after FSDP's DP gradient averaging,
`token-sum` yields the global token mean. The much longer solve segment does
not set the scoring weight through token count. Both segments keep their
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

The ordinary actor update still performs one joint backward. For #150 only,
the explicit `CYGNUS_ST_GRADIENT_PILOT=1` switch and real `global_steps=1`
activate a worker-local `SegmentLossTrace`, which is shared by the patched
`ppo_loss` and FSDP engine. The joint loss then retains its solve/scoring
terms privately. Before each ordinary joint backward,
`DirectSegmentGradientEvidence` suspends FSDP2 gradient sync, observes both
live segment terms, runs one real no-sync segment backward for each term,
retains their gradients separately, and leaves the exact accumulated
gradients from earlier micro-batches untouched. FSDP2 does not expose these
gradients on the sharded parameter's ``.grad`` in this no-sync window: its
post-backward hook moves them into the private ``unsharded_accumulated_grad``
buffer. A real ``backward`` is required for that hook to reshard parameters;
``torch.autograd.grad`` skips ``AccumulateGrad`` and leaves every parameter
unsharded, which ran the fixed DCU pilot out of memory on the second segment
pass. The patched shard reader registers a PyTorch post-accumulate-grad hook
on each ``unsharded_param``. The hook runs before FSDP2's post-backward,
captures the full leaf gradient to CPU, and sets the leaf ``.grad`` to
``None`` so FSDP2 neither adds the observation into its shared no-sync
accumulation buffer (as a full float32 copy) nor reduce-scatters it; the
ordinary joint backward therefore sees exactly the stock accumulation.
Collectives run only after `backward` returns, in the deterministic FSDP
parameter traversal order: autograd leaf order can differ across ranks under
asynchronous unshard/offload, and an all-reduce inside the hook deadlocked
the 8-rank DCU pilot. It maps each full gradient back to the real local
DTensor shard with the pinned PyTorch chunk/spec implementation. Every rank
reduces the same parameter row region for each FSDP shard, so the DP mean
covers identical coordinates; the reduction runs on bounded accelerator
chunks and the accumulated local shard stays on CPU because the largest
Qwen2.5-7B gradient is 2 GiB in float32 while the actor update has under
1 GiB free. Norms are computed from local-shard scalar square sums in bounded
chunks; gathering a full tensor on every rank before the square sum would
duplicate every shard. Unsupported FSDP+TP layouts and non-DP shard meshes
fail fast. Direct observation clears each leaf ``.grad`` before FSDP2's
post-backward and does not perform a segment reduce-scatter; the ordinary
joint backward still owns the actual shared update. CPU-offload DTensor norms move only the scalar square sum to the
accelerator before scalar reduction because the fixed DCU runtime has no CPU
DTensor collective backend. It also explicitly
restores FSDP2 gradient sync for the last micro batch (and leaves it disabled
for earlier micro batches), because the fixed last-micro-batch sync context
only yields and cannot undo the observer's temporary no-sync setting. The
ordinary joint backward then runs with the original accumulation and sync
semantics. This ordering avoids observing after the final
synchronized backward has released its graph or reduce-scattered the local
shards. Segment gradients are summed across micro-batches before their norm;
the real joint norm is measured after the ordinary backward and before
clipping. Observation uses sum-of-squares-before-sqrt over parameters and
DTensor shards, after DP-averaging each shard's row region. A
DP>1 non-DTensor gradient fails fast rather than being reported as a global
norm. The pilot alone retains the graph for these direct backward passes;
full training exports
`CYGNUS_ST_GRADIENT_PILOT=0` and retains no terms or extra backward. The
Every DP rank appends its own event to the pilot telemetry JSONL, tagged with
its actual data-parallel rank; rank 0 is not a whole-batch gradient summary.
The pilot event also records per-microbatch effective tokens, nonzero advantage
counts, old-logprob counts, masked ratio/clip statistics, and the retained
solve/scoring loss scalars so a zero gradient cannot be mistaken for missing
actor inputs. These
mechanics are covered by local real-autograd and static patch tests; the
actual patched FSDP2 event and shared optimizer update remain pending server
pilot evidence. Framework-free `update_plan` gradient values do not count as
that evidence. `cygnus/adapters/segment_loss_update.py` remains the
framework-independent audit and telemetry seam for the same math; the patch is
the runtime implementation that actually reaches the shared actor update.


Every ST micro-batch emits the vanilla PPO metric keys for both segments,
including an empty segment mask. The pinned PPO implementation returns zero
for those masked means; retaining that value keeps each DP rank's
``Metric.values`` list the same length before ``Metric.aggregate_dp``. Skipping
an empty segment previously aborted actor training when different ranks
received different solve/scoring micro-batch layouts. This telemetry rule does
not add tokens, change either loss denominator, or alter the joint backward.
The regression executes the pinned vanilla PPO and ``Metric`` implementations
with solve-only/scoring-only micro-batches on opposite DP ranks.

`0008-dual-segment-tq-rollout.patch` moves rubric-rlcr-st expansion to the
actual `AgentLoopWorkerTQ._agent_loop_postprocess` seam. The normal TQ manager
only dispatches prompt tensors and returns no completed DataProto, so the old
manager-side expansion could never see the recorded trajectories. The ST worker
uses `DualSegmentAgentLoopWorker` to expand and score the completed rollout
before writing two separately keyed `{question}_solve_{session}_0` and
`{question}_scoring_{session}_0` trajectories. The raw prompt UID before the
first underscore keeps replay selection intact; putting the segment in the
middle session component prevents verl's final-row broadcast from mixing the
two segments. The row `uid` remains `{question}:solve` or
`{question}:scoring`, which is the actual GRPO group identifier. Each row has
its own prompt, response, loss/response mask, old logprobs, `segment_type` and
`rm_scores`.

The trainer portion of the patch reads `extra_fields` only for ST and invokes
`SegmentTqAdvantageRecorder` after the original
`compute_advantage_for_multi_trajectories` returns, before advantages are
written back to TQ. It records the actual replay-sampled groups, reward and
nonzero-advantage proportions, effective tokens, confidence diversity and
parse/truncation diagnostics. It never computes or replaces an advantage.
Invalid scoring rows remain visible in their group even though their zero
response mask contributes no advantage or loss token. With the explicit
first-step gradient pilot, the separate ``ActorBatchMaterialRecorder`` runs in
``_update_actor`` after old-logprob computation and the nested GRPO advantage
write-back, immediately before the one shared ``update_actor(batch)`` call. It
reads those actual response-scoped TQ tensors and converts them with the same
``to_padded_tensor()`` boundary used by the trainer's GRPO observer. It does
not apply the prompt+response-only ``response_from_nested`` helper to prompts,
responses, or non-tensor fields. Per-row response lengths come from TQ tags. It writes one
create-new ``actor-batch-material-step-000001.jsonl`` snapshot in the run's
reward diagnostics directory. Real TQ padding is filtered with the batch tags
before token decoding or integer metadata conversion; the snapshot preserves
invalid scoring response tokens with zero loss masks, independent advantages,
Brier inputs, parse/truncation state and generation-step bounds.
The synchronous recipe does not enable rollout-correction bypass: its
``old_log_probs`` are recomputed by the actor before update from the same
initial checkpoint used by rollout. They are recorded separately from the
original vLLM sampling logprobs, not relabelled as byte-identical sampler
outputs. Full runs and non-pilot steps do not materialize token payloads.
The stock Ray actor
contains a narrow conditional delegation to the Cygnus adapter: it does not inherit from an actor class, and its manager still
creates the stock actor. The ordinary arm keeps the unmodified postprocess and
GRPO path. The ST adapter also copies the rollout server's
`global_steps/min_global_steps/max_global_steps` into both segment
`extra_fields`; TQ tags use the request's global step but preserve those real
behavior-policy bounds, using the server-reported global step for a missing
single-generation bound just as the pinned client does. A missing server
version fails before writing rather than being replaced by the current
request step. Consequently synthetic
padding inherits integer-convertible tags from its real source and is still
excluded from GRPO and loss by its independent UID and zero mask.

`0009-st-expanded-batch-validation.patch` handles verl's pre-rollout
`ActorConfig.validate` boundary for the explicit ST arm. The stock validator
compares the configured mini batch with the unexpanded prompt count, while ST
creates one solve and one scoring prompt per input prompt. Only when
`CYGNUS_SCORING_ARM=rubric-rlcr-st` and
`CYGNUS_SEGMENT_LOSS_MODE=joint_token_mean` are both selected, the patched
validator uses `SegmentExpandedBatchValidation` to validate against twice the
input prompt count. Any ambiguous partial mode fails. Ordinary arms keep the
original count.

This does not change the actor mini batch: `ppo_mini_batch_size=2` and
`rollout.n=8` still yield 16 segment rows for the one-prompt pilot. TransferQueue
pads its two real segment groups with 14 synthetic groups, yielding 16 group
keys (128 rows, 16 per DP rank); the synthetic rows have zero loss masks. All
real solve/scoring rows therefore remain in one shared optimizer step rather than being split into two updates.
