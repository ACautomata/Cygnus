# Requirement-to-Runtime Trace

Single source of truth for the requirement-to-runtime trace required by the
completion protocol (`docs/agents/completion-protocol.md`). The
`requirement-trace` check in `scripts/validate.py` reads the machine-readable
block below: a component whose only callers are tests is not runtime complete.

## Adding a requirement

Add one entry to the `requirements` list with:

- `id`: stable identifier used in check output.
- `requirement`: the definition-of-done requirement in one sentence.
- `production_entry`: `path` plus `markers` that must appear in that file.
- `call_chain`: ordered `step`, `path`, and `marker` entries starting at the
  production entry point and ending at the runtime effect.
- `tests`: `path`, `name`, and `exercises` (the traced production path the test
  drives).

## ST evidence boundary

The `st-*` entries below trace source wiring from the production launcher
through the exact audited verl patches into Cygnus adapters. For patch callers,
the checker parses only added, non-comment Python import statements and literal
`importlib.import_module` arguments; removed lines and context are not callers.
A passing trace does not execute the patched Ray/TQ/FSDP runtime. In particular, the
first-step direct-gradient entry proves source wiring and local autograd behavior only;
its `segment_gradient` runtime evidence remains pending until #150 runs on the server. The fixed-checkpoint prompt-comparison trace covers only local orchestration and provenance; real model metrics and the retain/review decision remain pending #145. The finite
claim-to-theorem mapping and its empirical boundaries are recorded in
`docs/research/rubric-rlcr-st-segment-algebra.md`.

## Machine-readable trace

```json requirement-runtime-trace
{
  "version": 1,
  "requirements": [
    {
      "id": "two-arm-launcher-selection",
      "requirement": "The production launcher selects the paper or bimodal arm, renders the arm recipe, records the shared arm deployment, exports the reward shape and tau, and the reward manager resolves that shape and tau at runtime.",
      "production_entry": {
        "path": "scripts/launch_rubric_rlcr_cygnus.sh",
        "markers": [
          "REWARD_ARM=${REWARD_ARM:-}",
          "REWARD_SHAPE=bimodal"
        ]
      },
      "call_chain": [
        {
          "step": "arm selection maps REWARD_ARM to paper or bimodal shape",
          "path": "scripts/launch_rubric_rlcr_cygnus.sh",
          "marker": "REWARD_SHAPE=bimodal"
        },
        {
          "step": "recipe rendering passes the arm selection to render_verl_recipe.py",
          "path": "scripts/launch_rubric_rlcr_cygnus.sh",
          "marker": "\"${PYTHON_BIN}\" \"${REPO_ROOT}/scripts/render_verl_recipe.py\" \"${RECIPE_PATH}\" \"${RECIPE_MODE_ARGS[@]}\" \"${REWARD_ARGS[@]}\" > \"${RECIPE_RENDER}\""
        },
        {
          "step": "arm deployment record is written to the shared record directory",
          "path": "scripts/launch_rubric_rlcr_cygnus.sh",
          "marker": "check_arm_symmetry.py\" record"
        },
        {
          "step": "reward shape and tau are exported to the training process",
          "path": "scripts/launch_rubric_rlcr_cygnus.sh",
          "marker": "export CYGNUS_REWARD_SHAPE=\"${REWARD_SHAPE}\""
        },
        {
          "step": "bimodal tau is exported alongside the shape",
          "path": "scripts/launch_rubric_rlcr_cygnus.sh",
          "marker": "export CYGNUS_REWARD_TAU=\"${REWARD_TAU}\""
        },
        {
          "step": "reward entry factory resolves the exported shape and tau",
          "path": "cygnus/adapters/reward_entry.py",
          "marker": "os.environ.get(\"CYGNUS_REWARD_SHAPE\", self.DEFAULT_SHAPE)"
        },
        {
          "step": "reward entry factory resolves the bimodal tau",
          "path": "cygnus/adapters/reward_entry.py",
          "marker": "os.environ.get(\"CYGNUS_REWARD_TAU\", self.DEFAULT_TAU)"
        },
        {
          "step": "verl reward manager constructs the reward entry factory",
          "path": "cygnus/adapters/verl_reward.py",
          "marker": "RewardEntryFactory()"
        }
      ],
      "tests": [
        {
          "path": "tests/adapters/test_launcher_plan_contract.py",
          "name": "test_the_paper_arm_plan_renders_its_recipe_and_shared_record",
          "exercises": "scripts/launch_rubric_rlcr_cygnus.sh"
        },
        {
          "path": "tests/adapters/test_launcher_plan_contract.py",
          "name": "test_the_bimodal_arm_plan_renders_its_recipe_and_shared_record",
          "exercises": "scripts/launch_rubric_rlcr_cygnus.sh"
        },
        {
          "path": "tests/adapters/test_launcher_plan_contract.py",
          "name": "test_the_paper_arm_plan_export_selects_the_paper_reward_shape",
          "exercises": "scripts/launch_rubric_rlcr_cygnus.sh"
        },
        {
          "path": "tests/adapters/test_launcher_plan_contract.py",
          "name": "test_the_bimodal_arm_plan_export_selects_the_bimodal_shape_and_tau",
          "exercises": "scripts/launch_rubric_rlcr_cygnus.sh"
        },
        {
          "path": "tests/adapters/test_launcher_plan_contract.py",
          "name": "test_the_two_arms_share_one_record_directory_and_compare",
          "exercises": "scripts/launch_rubric_rlcr_cygnus.sh"
        }
      ]
    },
    {
      "id": "st-arm-sampling-provenance",
      "requirement": "The ST launcher derives versioned rubric provenance and fixed temperature 0.7, top_p 1.0 and lambda 1, exports them to Ray actors, and the synchronous scoring loop uses those sampling parameters.",
      "production_entry": {
        "path": "scripts/launch_rubric_rlcr_cygnus.sh",
        "markers": [
          "SCORING_ARM=${SCORING_ARM:-}",
          "scoring_arm_provenance.py"
        ]
      },
      "call_chain": [
        {
          "step": "ST arm selects the synchronous dual-segment recipe",
          "path": "scripts/launch_rubric_rlcr_cygnus.sh",
          "marker": "RECIPE_PATH=${RECIPE_PATH:-${REPO_ROOT}/configs/verl/rubric-rlcr-st.yaml}"
        },
        {
          "step": "launcher derives provenance instead of inheriting ambient values",
          "path": "scripts/launch_rubric_rlcr_cygnus.sh",
          "marker": "\"${PYTHON_BIN}\" \"${REPO_ROOT}/scripts/scoring_arm_provenance.py\""
        },
        {
          "step": "provenance command validates the ST configuration",
          "path": "scripts/scoring_arm_provenance.py",
          "marker": "ScoringTrainingConfig.from_environment(os.environ)"
        },
        {
          "step": "domain config fixes sampling and the main-arm loss weight",
          "path": "cygnus/reward/scoring_arm.py",
          "marker": "if self.scoring_temperature != 0.7:"
        },
        {
          "step": "scoring config exposes sampled generation parameters",
          "path": "cygnus/reward/scoring_arm.py",
          "marker": "\"temperature\": self.scoring_temperature,"
        },
        {
          "step": "Ray actor environment receives the fixed scoring sampling parameters",
          "path": "scripts/launch_rubric_rlcr_cygnus.sh",
          "marker": "env_vars.CYGNUS_SCORING_TEMPERATURE="
        },
        {
          "step": "Ray actor environment receives the fixed scoring loss weight",
          "path": "scripts/launch_rubric_rlcr_cygnus.sh",
          "marker": "env_vars.CYGNUS_SCORING_LOSS_WEIGHT="
        },
        {
          "step": "configured ST agent loop receives sampled scoring generation",
          "path": "cygnus/adapters/scoring_training_loop.py",
          "marker": "self.config.scoring_sampling_params(self.scoring_max_tokens)"
        }
      ],
      "tests": [
        {
          "path": "tests/adapters/test_scoring_arm_launcher.py",
          "name": "test_provenance_command_prints_arm_rubric_hash_sampling_and_weight",
          "exercises": "scripts/scoring_arm_provenance.py"
        },
        {
          "path": "tests/adapters/test_scoring_arm_launcher.py",
          "name": "test_the_sync_launcher_records_the_st_arm_provenance",
          "exercises": "scripts/launch_rubric_rlcr_cygnus.sh"
        },
        {
          "path": "tests/adapters/test_scoring_training_loop.py",
          "name": "test_scoring_generation_samples_at_temperature_0_7_and_top_p_1_0",
          "exercises": "cygnus/adapters/scoring_training_loop.py"
        },
        {
          "path": "tests/reward/test_scoring_arm.py",
          "name": "test_scoring_sampling_params_are_sampling_not_greedy",
          "exercises": "cygnus/reward/scoring_arm.py"
        }
      ]
    },
    {
      "id": "st-completed-rollout-segment-rewards",
      "requirement": "The audited TQ worker expands each completed rollout into independent solve and scoring rows, routes solve to the paper reward and scoring only to its Brier term, masks invalid scoring loss, and writes isolated replay keys and in-row GRPO uids before streaming reward processing.",
      "production_entry": {
        "path": "scripts/launch_rubric_rlcr_cygnus.sh",
        "markers": [
          "AGENT_LOOP_MANAGER_CLASS=${AGENT_LOOP_MANAGER_CLASS:-cygnus.adapters.dual_segment_training.DualSegmentAgentLoopManager}",
          "apply_dcu_patches.sh"
        ]
      },
      "call_chain": [
        {
          "step": "launcher selects the dual-segment TQ manager",
          "path": "scripts/launch_rubric_rlcr_cygnus.sh",
          "marker": "cygnus.adapters.dual_segment_training.DualSegmentAgentLoopManager"
        },
        {
          "step": "launcher applies only the exact audited framework patches",
          "path": "scripts/apply_dcu_patches.sh",
          "marker": "0008-dual-segment-tq-rollout.patch"
        },
        {
          "step": "patched TQ worker expands only after one completed rollout",
          "path": "patches/verl/0008-dual-segment-tq-rollout.patch",
          "marker": "await adapter.postprocess(output, kwargs, validate)"
        },
        {
          "step": "Cygnus worker expands and scores each segment before TQ write",
          "path": "cygnus/adapters/dual_segment_training.py",
          "marker": "def expand_completed_rollout(self, data: Any)"
        },
        {
          "step": "business row builder preserves independent segment identities and masks",
          "path": "cygnus/reward/segment_training.py",
          "marker": "class SegmentTrainingRowBuilder:"
        },
        {
          "step": "reward router sends each expanded row to its segment reward",
          "path": "cygnus/adapters/dual_segment_training.py",
          "marker": "def route(self, row: Any) -> RoutedSegmentReward:"
        },
        {
          "step": "Brier formula is the scoring reward source",
          "path": "cygnus/reward/formula.py",
          "marker": "return 1.0 - (float(outcome) - float(confidence)) ** 2"
        },
        {
          "step": "TQ writer isolates replay sessions and in-row GRPO uids",
          "path": "cygnus/adapters/dual_segment_training.py",
          "marker": "f\"{kwargs['uid']}_{output.segment_type.value}_\""
        }
      ],
      "tests": [
        {
          "path": "tests/adapters/test_dual_segment_tq_patch.py",
          "name": "test_completed_rollout_writes_replayable_real_tensordict_segments",
          "exercises": "cygnus/adapters/dual_segment_training.py"
        },
        {
          "path": "tests/adapters/test_dual_segment_tq_patch.py",
          "name": "test_invalid_scoring_retains_tokens_but_masks_reward_and_loss",
          "exercises": "cygnus/adapters/dual_segment_training.py"
        },
        {
          "path": "tests/adapters/test_dual_segment_tq_patch.py",
          "name": "test_missing_scoring_pair_fails_before_writing_an_outcome_only_solve_row",
          "exercises": "cygnus/adapters/dual_segment_training.py"
        },
        {
          "path": "tests/adapters/test_dual_segment_training.py",
          "name": "test_reward_manager_routes_solve_and_scoring_rows_to_their_rewards",
          "exercises": "cygnus/adapters/dual_segment_training.py"
        },
        {
          "path": "tests/reward/test_segment_training.py",
          "name": "test_scoring_row_reuses_the_solve_outcome_and_pure_brier_reward",
          "exercises": "cygnus/reward/segment_training.py"
        },
        {
          "path": "tests/reward/test_segment_training.py",
          "name": "test_invalid_scoring_rows_stay_in_group_statistics_and_diagnostics",
          "exercises": "cygnus/reward/segment_training.py"
        }
      ]
    },
    {
      "id": "st-actual-grpo-group-telemetry",
      "requirement": "The pinned trainer reads ST extra fields, executes its original multi-trajectory GRPO computation unchanged, and then records actual independent solve and scoring group rewards, effective tokens, advantages, confidence diversity and invalid-row diagnostics.",
      "production_entry": {
        "path": "scripts/launch_rubric_rlcr_cygnus.sh",
        "markers": [
          "env_vars.CYGNUS_SEGMENT_LOSS_MODE=",
          "apply_dcu_patches.sh"
        ]
      },
      "call_chain": [
        {
          "step": "launcher enables ST TQ telemetry on remote actors",
          "path": "scripts/launch_rubric_rlcr_cygnus.sh",
          "marker": "env_vars.CYGNUS_SEGMENT_UPDATE_TELEMETRY_DIR="
        },
        {
          "step": "audited deployment includes the trainer GRPO observer",
          "path": "scripts/apply_dcu_patches.sh",
          "marker": "0008-dual-segment-tq-rollout.patch"
        },
        {
          "step": "trainer reads extra fields required by the observer",
          "path": "patches/verl/0008-dual-segment-tq-rollout.patch",
          "marker": "fields.append(\"extra_fields\")"
        },
        {
          "step": "trainer keeps the original GRPO call and records only its result",
          "path": "patches/verl/0008-dual-segment-tq-rollout.patch",
          "marker": "segment_recorder.record("
        },
        {
          "step": "observer validates isolated sessions and records actual GRPO rows",
          "path": "cygnus/adapters/segment_loss_update.py",
          "marker": "class SegmentTqAdvantageRecorder:"
        },
        {
          "step": "observer writes machine-readable per-group evidence",
          "path": "cygnus/adapters/segment_loss_update.py",
          "marker": "\"event\": \"grpo_advantage\","
        }
      ],
      "tests": [
        {
          "path": "tests/adapters/test_segment_tq_advantage.py",
          "name": "test_observer_reports_independent_actual_grpo_group_statistics",
          "exercises": "cygnus/adapters/segment_loss_update.py"
        },
        {
          "path": "tests/adapters/test_segment_tq_advantage.py",
          "name": "test_observer_rejects_a_session_whose_advantage_broadcasts_across_segments",
          "exercises": "cygnus/adapters/segment_loss_update.py"
        },
        {
          "path": "tests/adapters/test_segment_tq_advantage.py",
          "name": "test_pinned_trainer_observes_after_original_grpo_without_replacing_it",
          "exercises": "patches/verl/0008-dual-segment-tq-rollout.patch"
        }
      ]
    },
    {
      "id": "st-joint-actor-token-mean-loss",
      "requirement": "The ST FSDP mini-batch computes global solve and scoring effective-token denominators before micro-batch splitting, retains vanilla PPO ratio and clip, and combines independent segment token means as L_solve plus lambda L_scoring in one shared actor loss.",
      "production_entry": {
        "path": "scripts/launch_rubric_rlcr_cygnus.sh",
        "markers": [
          "SEGMENT_LOSS_MODE=\"joint_token_mean\"",
          "env_vars.CYGNUS_SEGMENT_LOSS_MODE="
        ]
      },
      "call_chain": [
        {
          "step": "launcher fixes the ST loss mode and main-arm weight",
          "path": "scripts/launch_rubric_rlcr_cygnus.sh",
          "marker": "SEGMENT_LOSS_MODE=\"joint_token_mean\""
        },
        {
          "step": "Ray actor environment enables the audited joint loss",
          "path": "scripts/launch_rubric_rlcr_cygnus.sh",
          "marker": "env_vars.CYGNUS_SEGMENT_LOSS_MODE="
        },
        {
          "step": "audited deployment includes both loss and FSDP hunks",
          "path": "scripts/apply_dcu_patches.sh",
          "marker": "0007-segment-token-mean-loss.patch"
        },
        {
          "step": "FSDP prepares global segment denominators before micro batches",
          "path": "patches/verl/0007-segment-token-mean-loss.patch",
          "marker": "_prepare_segment_batch_num_tokens(data, self.get_data_parallel_group())"
        },
        {
          "step": "actor ppo_loss delegates only ST rows to the Cygnus joint loss",
          "path": "patches/verl/0007-segment-token-mean-loss.patch",
          "marker": "return JointSegmentActorLoss(trace=SEGMENT_LOSS_TRACE).compute("
        },
        {
          "step": "normalizer counts and all-reduces segment loss-mask tokens",
          "path": "cygnus/adapters/segment_actor.py",
          "marker": "class SegmentMiniBatchNormalizer:"
        },
        {
          "step": "joint adapter retains vanilla token-sum PPO terms per segment",
          "path": "cygnus/adapters/segment_actor.py",
          "marker": "loss_agg_mode=\"token-sum\","
        },
        {
          "step": "one shared actor objective adds the weighted scoring mean",
          "path": "cygnus/adapters/segment_actor.py",
          "marker": "joint_loss = losses[\"solve\"] + scoring_weight * losses[\"scoring\"]"
        }
      ],
      "tests": [
        {
          "path": "tests/adapters/test_segment_actor.py",
          "name": "test_unequal_micro_batches_accumulate_one_global_token_mean",
          "exercises": "cygnus/adapters/segment_actor.py"
        },
        {
          "path": "tests/adapters/test_segment_actor.py",
          "name": "test_invalid_scoring_rows_add_no_tokens_or_gradient",
          "exercises": "cygnus/adapters/segment_actor.py"
        },
        {
          "path": "tests/adapters/test_segment_actor.py",
          "name": "test_minibatch_preparation_counts_segment_masks_before_microbatch_split",
          "exercises": "cygnus/adapters/segment_actor.py"
        },
        {
          "path": "tests/adapters/test_segment_actor.py",
          "name": "test_nontensor_denominators_survive_preparation_and_dp_averaging",
          "exercises": "cygnus/adapters/segment_actor.py"
        },
        {
          "path": "tests/adapters/test_segment_loss_patch.py",
          "name": "test_patch_delegates_per_row_segment_parsing_to_the_adapter",
          "exercises": "patches/verl/0007-segment-token-mean-loss.patch"
        },
        {
          "path": "tests/adapters/test_segment_loss_patch.py",
          "name": "test_fsdp_and_policy_loss_share_the_worker_local_trace",
          "exercises": "patches/verl/0007-segment-token-mean-loss.patch"
        }
      ]
    },
    {
      "id": "st-first-step-direct-gradient-evidence",
      "requirement": "An explicit one-step ST pilot shares a worker-local loss trace, retains both segment terms only at real global step 1, performs the ordinary joint backward before direct segment observation, restores the joint gradients, and writes per-segment norms without making full training pay the extra backward.",
      "production_entry": {
        "path": "scripts/launch_rubric_rlcr_cygnus.sh",
        "markers": [
          "EXPERIMENT_MODE=${EXPERIMENT_MODE:-full}",
          "env_vars.CYGNUS_ST_GRADIENT_PILOT="
        ]
      },
      "call_chain": [
        {
          "step": "pilot launcher exports the explicit first-step switch and full exports zero",
          "path": "scripts/launch_rubric_rlcr_cygnus.sh",
          "marker": "export CYGNUS_ST_GRADIENT_PILOT=1"
        },
        {
          "step": "Ray actor receives the isolated pilot switch",
          "path": "scripts/launch_rubric_rlcr_cygnus.sh",
          "marker": "env_vars.CYGNUS_ST_GRADIENT_PILOT="
        },
        {
          "step": "trainer supplies the real actor global step",
          "path": "patches/verl/0008-dual-segment-tq-rollout.patch",
          "marker": "extra_info[\"global_steps\"] = self.global_steps"
        },
        {
          "step": "audited FSDP patch shares one worker-local trace with the joint loss",
          "path": "patches/verl/0007-segment-token-mean-loss.patch",
          "marker": "SEGMENT_LOSS_TRACE = SegmentLossTrace()"
        },
        {
          "step": "trace validates the explicit switch and first global step",
          "path": "cygnus/adapters/segment_actor.py",
          "marker": "self.enabled = SegmentGradientPilot.enabled(environ, global_step)"
        },
        {
          "step": "loss retains private terms only while the shared trace is enabled",
          "path": "cygnus/adapters/segment_actor.py",
          "marker": "metrics[\"segment_gradient_terms\"] = losses"
        },
        {
          "step": "patched FSDP measures after joint backward and before optimizer step",
          "path": "patches/verl/0007-segment-token-mean-loss.patch",
          "marker": "DirectSegmentGradientEvidence().measure("
        },
        {
          "step": "observer writes direct segment gradient events",
          "path": "cygnus/adapters/segment_actor.py",
          "marker": "\"event\": \"segment_gradient\","
        },
        {
          "step": "run report distinguishes direct patched actor evidence from framework-free diagnostics",
          "path": "scripts/report_rubric_rlcr_run.py",
          "marker": "record.get(\"event\") == \"segment_gradient\""
        }
      ],
      "tests": [
        {
          "path": "tests/adapters/test_segment_actor.py",
          "name": "test_direct_segment_gradient_norms_measure_real_shared_parameters",
          "exercises": "cygnus/adapters/segment_actor.py"
        },
        {
          "path": "tests/adapters/test_segment_actor.py",
          "name": "test_joint_loss_retains_each_segment_term_only_for_gradient_observation",
          "exercises": "cygnus/adapters/segment_actor.py"
        },
        {
          "path": "tests/adapters/test_segment_actor.py",
          "name": "test_full_run_joint_loss_does_not_retain_autograd_terms",
          "exercises": "cygnus/adapters/segment_actor.py"
        },
        {
          "path": "tests/adapters/test_segment_loss_patch.py",
          "name": "test_fsdp_pilot_observes_retained_terms_before_the_shared_optimizer_step",
          "exercises": "patches/verl/0007-segment-token-mean-loss.patch"
        },
        {
          "path": "tests/adapters/test_scoring_arm_launcher.py",
          "name": "test_the_st_pilot_mode_is_explicit_and_keeps_the_real_deployment_checks",
          "exercises": "scripts/launch_rubric_rlcr_cygnus.sh"
        },
        {
          "path": "tests/adapters/test_scoring_arm_run_report.py",
          "name": "test_update_plan_norms_do_not_count_as_direct_patched_actor_evidence",
          "exercises": "scripts/report_rubric_rlcr_run.py"
        },
        {
          "path": "tests/adapters/test_segment_tq_advantage.py",
          "name": "test_st_actor_update_passes_its_real_global_step_to_the_gradient_pilot",
          "exercises": "patches/verl/0008-dual-segment-tq-rollout.patch"
        }
      ]
    },
    {
      "id": "st-fixed-checkpoint-rubric-prompt-comparison",
      "requirement": "The production comparison command verifies one fixed checkpoint, saves each solve/outcome once, issues one greedy request to each of the legacy single-user and reflective rubrics, resumes only identical provenance, and reports strict-parse calibration and explicit prompt-quality proxies.",
      "production_entry": {
        "path": "scripts/eval_rubric_prompt_comparison.py",
        "markers": [
          "RubricPromptComparisonCommand",
          "RubricPromptComparisonRun"
        ]
      },
      "call_chain": [
        {
          "step": "CLI verifies every served replica against the configured fixed checkpoint",
          "path": "scripts/eval_rubric_prompt_comparison.py",
          "marker": "self.model_catalog.verify_checkpoint(urls, served_model, model.model_id, args.timeout)"
        },
        {
          "step": "adapter journals one solve then one response per prompt version",
          "path": "cygnus/adapters/prompt_comparison.py",
          "marker": "class RubricPromptComparisonRun:"
        },
        {
          "step": "inner catalog constructs the unchanged legacy rubric and versioned reflective single-user requests",
          "path": "cygnus/reward/prompt_comparison.py",
          "marker": "class RubricComparisonPromptCatalog:"
        },
        {
          "step": "strict training gate and calibration summaries retain missing confidence as missing",
          "path": "cygnus/evaluation/prompt_comparison.py",
          "marker": "calibration = self.calibrator.report(confidences, outcomes)"
        },
        {
          "step": "report renderer exposes evidence status, metrics, and review decision",
          "path": "cygnus/adapters/prompt_comparison_report.py",
          "marker": "class RubricPromptComparisonReport:"
        }
      ],
      "tests": [
        {
          "path": "tests/adapters/test_rubric_prompt_comparison_cli.py",
          "name": "test_one_saved_solve_feeds_old_and_new_single_user_requests",
          "exercises": "scripts/eval_rubric_prompt_comparison.py"
        },
        {
          "path": "tests/adapters/test_rubric_prompt_comparison_cli.py",
          "name": "test_resume_recomputes_the_full_request_and_refuses_tampering",
          "exercises": "cygnus/adapters/prompt_comparison.py"
        },
        {
          "path": "tests/adapters/test_rubric_prompt_comparison_cli.py",
          "name": "test_quality_report_separates_grounding_resolving_and_length",
          "exercises": "cygnus/evaluation/prompt_comparison.py"
        }
      ]
    }
  ]
}
```
