# Requirement-to-Runtime Trace

During integration review, follow each changed requirement from its production entry
through the call chain to an observable effect. Record the evidence and any unverified
runtime boundary in the PR. Test-only callers do not establish production use.

For ST, follow `cygnus.verlplugin` from the launcher into Ray, TransferQueue and
FSDP. Direct gradient evidence requires a real first-step pilot. The finite proof
boundary is recorded in `docs/wiki/research/rubric-rlcr-st-segment-algebra.md`.

## Proof evidence for runtime requirements

Look up stable IDs in the matching commit's reward-identity artifact. Join
each manifest relation's test IDs to the top-level tests map and check the
manifest coverage, tests map and suite outcomes. The decorator owns the theorem
mapping.

| Runtime behavior | Example relation IDs |
| --- | --- |
| Paper reward and invalid protocol output | `reward.brier_term`, `reward.compose`, `confidence.paper_invalid` |
| Confidence imputation and reporting | `confidence.group_fill`, `confidence.evaluation_mean` |
| Partition means of present Brier scores | `confidence.metric_mean`, `confidence.partition_mean` |
| Bimodal gate range and correct minus incorrect reward | `confidence.reference_gate`, `confidence.correct_premium` |
| ST centering and loss | `training.segment_training.centered_rewards.segment_centered_sum`, `training.segment_loss.compute.segment_invalid_group_zero_loss` |
| Estimator audit | `training.estimator.group_gradient.audit_loo_unbiased`, `training.estimator.group_gradient.audit_self_inclusive_scaling` |

The gate theorem bounds the real value in [0, 1]. Independent decimal samples
check the rational enclosure at interior reports. Enclosure accuracy and the
filtering of missing scores remain Python test obligations.

A passing relation establishes neither execution of the launcher nor a measured
training effect. Report production observations and experiment results separately.

## Production paths

The standalone commands `cygnus train hotpotqa-contract` and `cygnus train provenance` are auxiliary checks. The launchers call the Python methods traced below directly.

### two-arm-launcher-selection

The production launcher selects the paper or bimodal arm, renders the arm recipe, records the shared arm deployment, exports the reward shape and tau, and the reward manager resolves that shape and tau at runtime.

- `uv run poe train-rubric-rlcr`
- `cygnus/launcher/rubric.py` arm selection maps REWARD_ARM to paper or bimodal shape
- `cygnus/launcher/rubric.py` renders the selected arm with `ArmRecipeRenderer`
- `cygnus/launcher/rubric.py` arm deployment record is written to the shared record directory
- `cygnus/launcher/rubric.py` reward shape and tau are exported to the training process
- `cygnus/launcher/rubric.py` bimodal tau is exported alongside the shape
- `cygnus/adapters/reward_entry.py` reward entry factory resolves the exported shape and tau
- `cygnus/adapters/reward_entry.py` reward entry factory resolves the bimodal tau
- `cygnus/adapters/verl_reward.py` verl reward manager constructs the reward entry factory

### hotpotqa-launcher-recipe-deferred-async

The HotPotQA launcher derives its full/smoke recipe from the inner contract, validates an independent smoke for later full launches, freezes the rendered recipe, and starts deferred asynchronous training.

- `uv run poe train-hotpotqa`
- `cygnus/launcher/hotpotqa.py` launcher resolves the shared full/smoke contract
- `HotpotQaShellContract().defaults(mode, env)` supplies the full/smoke settings that `HotpotQaLaunchContract.effective_recipe()` applies to the recipe
- `cygnus/hotpotqa/model.py` inner launch policy supplies mode scales and recipe values
- `cygnus train smoke-gate` read-only admission requires a passing independent smoke
- `cygnus train prepare-hotpotqa` prepare writes the frozen launch record and recipe overrides
- `cygnus/adapters/hotpotqa_launch.py` launch contract validates and renders the verl recipe
- `cygnus/adapters/verl_config.py` recipe validator composes full and smoke values from the same contract
- `cygnus/launcher/hotpotqa.py` training starts through verl colocate_async recipe

### hotpotqa-deferred-current-policy-qa-reward-transferqueue

The deferred replay-buffer sampler scores the sampled old rollouts with the trainer policy client, applies the shared QA rubric and normalized-exact-match reward, records current scoring/re-ask versions, and writes rewards back to TransferQueue.

- `uv run poe train-hotpotqa`
- `cygnus/launcher/hotpotqa.py` launcher publishes the verl custom sampler and reward modules
- `cygnus/adapters/deferred_sampling.py` custom sampler re-exports the deferred replay buffer
- `cygnus/adapters/deferred_scoring.py` sample obtains the actual batch then runs the deferred pass
- `cygnus/adapters/deferred_scoring.py` production factory obtains the trainer-owned policy client
- `cygnus/reward/policy.py` the QA domain policy assembles rubric and normalized exact match
- `cygnus/adapters/deferred_scoring.py` deferred evidence records trainer, scoring, and re-ask versions
- `cygnus/adapters/deferred_scoring.py` TransferQueue sink writes computed rm_scores and diagnostics
- `cygnus/adapters/deferred_scoring.py` TransferQueue adapter performs the actual kv batch write

### hotpotqa-final-checkpoint-export

The final-checkpoint exporter resolves the full step-312 run, merges complete FSDP actor shards, and installs and verifies a servable HuggingFace checkpoint for held-out evaluation.

- `cygnus train export-checkpoint`
- `cygnus train export-checkpoint` export CLI resolves a complete full run
- `cygnus/adapters/hotpotqa_evaluation.py` full-run resolver binds mode, final step, and checkpoint layout
- `cygnus/adapters/hotpotqa_checkpoint.py` checkpoint exporter validates source and staged output
- `cygnus/adapters/hotpotqa_checkpoint.py` model merger invokes verl FSDP merge backend
- `cygnus/adapters/hotpotqa_evaluation.py` evaluation binding validates the installed HuggingFace weights

### hotpotqa-held-out-same-policy-500-row-evaluation

Held-out evaluation binds the final full checkpoint, loads the frozen 500-row test split, and evaluates with the same QA domain policy, producing the per-sample journal and summary consumed by the run report.

- `cygnus eval hotpotqa`
- `cygnus eval hotpotqa` evaluation CLI binds the final checkpoint before generation
- `cygnus/adapters/hotpotqa_evaluation.py` held-out loader requires exactly 500 unique frozen test rows
- `cygnus/reward/policy.py` same QA policy supplies rubric and exact match to production evaluation
- `cygnus/adapters/eval.py` evaluation journal writes each solve, confidence, outcome, and truncation
- `cygnus/adapters/metrics.py` result writer persists the 500-row summary

### hotpotqa-held-out-same-policy-500-row-report

Held-out evaluation binds the final full checkpoint, loads the frozen 500-row test split, evaluates with the same QA domain policy, and produces per-sample journals whose outcomes and calibration metrics are recomputed by the HotPotQA report.

- `uv run poe train-hotpotqa`
- `cygnus/launcher/hotpotqa.py` launcher invokes finalization after training and device sampling
- `cygnus train finalize-hotpotqa` launcher postprocessing invokes the report generator
- `cygnus/adapters/hotpotqa_finalization.py` postprocessor calls the report script as a real production step
- `cygnus/adapters/hotpotqa_report.py` report recomputes normalized exact match from saved responses

### st-arm-sampling-provenance

The ST launcher derives versioned rubric provenance and fixed temperature 0.7, top_p 1.0 and lambda 1, exports them to Ray actors, and the synchronous scoring loop uses those sampling parameters.

- `uv run poe train-rubric-rlcr`
- `cygnus/launcher/rubric.py` ST arm selects the synchronous dual-segment recipe
- `cygnus/launcher/rubric.py` launcher derives provenance instead of inheriting ambient values
- `ScoringTrainingConfig(...).provenance()` validates the ST configuration and supplies the prompt hash, sampling parameters and loss weight to the launcher
- `cygnus/reward/scoring_arm.py` domain config fixes sampling and the main-arm loss weight
- `cygnus/reward/scoring_arm.py` scoring config exposes sampled generation parameters
- `cygnus/launcher/rubric.py` Ray actor environment receives the fixed scoring sampling parameters
- `cygnus/launcher/rubric.py` Ray actor environment receives the fixed scoring loss weight
- `cygnus/adapters/scoring_training_loop.py` configured ST agent loop receives sampled scoring generation

### st-completed-rollout-segment-rewards

The audited TQ worker expands each completed rollout into independent solve and scoring rows, routes solve to the paper reward and scoring only to its Brier term, masks invalid scoring loss, and writes isolated replay keys and in-row GRPO uids before streaming reward processing.

- `uv run poe train-rubric-rlcr`
- `cygnus/launcher/rubric.py` launcher selects the dual-segment TQ manager
- `cygnus/verl/integration.py` TQ worker expands only after one completed rollout
- `cygnus/adapters/dual_segment_training.py` Cygnus worker expands and scores each segment before TQ write
- `cygnus/reward/segment_training.py` business row builder preserves independent segment identities and masks
- `cygnus/adapters/dual_segment_training.py` reward router sends each expanded row to its segment reward
- `cygnus/reward/formula.py` Brier formula is the scoring reward source
- `cygnus/adapters/dual_segment_training.py` TQ writer isolates replay sessions and in-row GRPO uids

### st-actual-grpo-group-telemetry

The pinned trainer reads ST extra fields, executes its original multi-trajectory GRPO computation unchanged, and then records actual independent solve and scoring group rewards, effective tokens, advantages, confidence diversity and invalid-row diagnostics.

- `uv run poe train-rubric-rlcr`
- `cygnus/launcher/rubric.py` launcher enables ST TQ telemetry on remote actors
- `cygnus/verl/trainer.py` trainer reads extra fields required by the observer
- `cygnus/verl/trainer.py` trainer keeps the original GRPO call and records only its result
- `cygnus/adapters/segment_loss_update.py` observer validates isolated sessions and records actual GRPO rows
- `cygnus/verl/trainer.py` trainer reads the actual actor tensors after GRPO and before the shared update
- `cygnus/adapters/segment_loss_update.py` pilot filters TQ padding and saves real rows before actor update
- `cygnus/adapters/segment_loss_update.py` observer writes machine-readable per-group evidence

### st-joint-actor-token-mean-loss

The ST FSDP mini-batch computes global solve and scoring effective-token denominators before micro-batch splitting, retains vanilla PPO ratio and clip, and combines independent segment token means as L_solve plus lambda L_scoring in one shared actor loss.

- `uv run poe train-rubric-rlcr`
- `cygnus/launcher/rubric.py` launcher fixes the ST loss mode and main-arm weight
- `cygnus/launcher/rubric.py` Ray actor environment enables the audited joint loss
- `cygnus/verl/engine.py` FSDP prepares global segment denominators before micro batches
- `cygnus/verl/loss.py` actor ppo_loss delegates only ST rows to the Cygnus joint loss
- `cygnus/adapters/segment_actor.py` normalizer counts and all-reduces segment loss-mask tokens
- `cygnus/adapters/segment_actor.py` joint adapter retains vanilla token-sum PPO terms per segment
- `cygnus/adapters/segment_actor.py` one shared actor objective adds the weighted scoring mean

### st-first-step-direct-gradient-evidence

An explicit one-step ST pilot shares a worker-local loss trace, retains both segment terms only at real global step 1, observes both live segment graphs before each ordinary joint backward, restores the accumulated joint gradients for that backward, accumulates segment gradients across micro-batches, and writes their norms without making full training pay the extra backward.

- `uv run poe train-rubric-rlcr`
- `cygnus/launcher/rubric.py` pilot launcher exports the explicit first-step switch and full exports zero
- `cygnus/launcher/rubric.py` Ray actor receives the isolated pilot switch
- `cygnus/verl/integration.py` trainer supplies the real actor global step
- `cygnus/verl/engine.py` FSDP plugin shares one worker-local trace with the joint loss
- `cygnus/adapters/segment_actor.py` trace validates the explicit switch and first global step
- `cygnus/adapters/segment_actor.py` loss retains private terms only while the shared trace is enabled
- `cygnus/verl/engine.py` FSDP captures FSDP2 leaf gradients through post-accumulate hooks and maps them to the actual DTensor shard
- `cygnus/adapters/segment_actor.py` observer binds the capture hooks around each real segment backward and reduces after backward in deterministic parameter order
- `cygnus/verl/engine.py` FSDP DP-averages each shard row region in bounded accelerator chunks and keeps the local shard on CPU
- `cygnus/adapters/segment_actor.py` direct evidence sums local-shard scalar squares in bounded chunks without a whole-shard accelerator copy
- `cygnus/verl/engine.py` FSDP observes and restores before the ordinary joint backward
- `cygnus/verl/engine.py` FSDP restores the original last-microbatch gradient sync before the ordinary joint backward
- `cygnus/adapters/segment_actor.py` observer writes direct segment gradient events
- `cygnus/verl/engine.py` FSDP identifies the actual DP rank of each event
- `cygnus report rubric-rlcr` run report distinguishes direct actor evidence from framework-free diagnostics

### st-fixed-checkpoint-rubric-prompt-comparison

The production comparison command verifies one fixed checkpoint, saves each solve/outcome once, issues one greedy request to each of the legacy single-user and reflective rubrics, resumes only identical provenance, and reports strict-parse calibration and explicit prompt-quality proxies.

- `cygnus eval prompt-comparison`
- `cygnus eval prompt-comparison` CLI verifies every served replica against the configured fixed checkpoint
- `cygnus/adapters/prompt_comparison.py` adapter journals one solve then one response per prompt version
- `cygnus/reward/prompt_comparison.py` inner catalog constructs the unchanged legacy rubric and versioned reflective single-user requests
- `cygnus/evaluation/prompt_comparison.py` strict training gate and calibration summaries retain missing confidence as missing
- `cygnus/adapters/prompt_comparison_report.py` report renderer exposes evidence status, metrics, and review decision

### st-saved-training-solve-paired-smoke

The production paired command selects one exact saved solve from the one-step ST actor batch, validates the frozen launch and served checkpoint before generation, reuses its outcome for both confidence paths, and saves greedy messages, decoding, parse/truncation and pairing evidence.

- `cygnus eval paired-confidence`
- `cygnus eval paired-confidence` CLI binds the frozen rollout source to the configured model
- `cygnus eval paired-confidence` CLI verifies the served model root before either confidence request
- `cygnus/adapters/saved_solve_pairing.py` importer selects exactly one saved solve rollout
- `cygnus/adapters/saved_solve_pairing.py` importer validates the frozen ST launch and recipe
- `cygnus/adapters/saved_solve_pairing.py` imported solve retains the sampled rollout and original outcome
- `cygnus/adapters/paired_eval.py` paired runner allows sampled decoding only for an explicit imported solve
- `cygnus/adapters/paired_eval.py` two paths consume the same saved solve without generating a replacement
- `cygnus/adapters/paired_eval.py` request audit preserves messages, greedy decoding and interpretation
- `cygnus/adapters/paired_records.py` paired summary binds the saved solve to both path records
- `cygnus/adapters/segment_loss_update.py` pre-actor observer writes the real solve question and sampled token material
