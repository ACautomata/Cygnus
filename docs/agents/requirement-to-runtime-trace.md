# Requirement-to-Runtime Trace

Single source of truth for the requirement-to-runtime trace required by the
completion protocol (`docs/agents/completion-protocol.md`). For each core
functional definition-of-done requirement it records the production entry
point, the call chain from that entry point to the runtime effect, and the
tests that exercise the entry point.

A component whose only callers are tests is not runtime complete. The
`requirement-trace` check in `scripts/validate.py` enforces this mechanically:

```bash
uv run python scripts/validate.py --scope full --check requirement-trace
```

The check reads the machine-readable block below and verifies that every
production entry point exists and is executable production code (under
`scripts/` or `cygnus/cli.py`), that every marker is present in its file, that
every call-chain component is referenced by production code outside `tests/`,
and that every traced test exists and references the production path it
exercises. Disconnecting a traced production caller therefore fails the check
even when the component-level tests still pass.

## Adding a requirement

Add one entry to the `requirements` list with:

- `id`: stable identifier used in check output.
- `requirement`: the definition-of-done requirement in one sentence.
- `production_entry`: `path` plus `markers` that must appear in that file.
- `call_chain`: ordered `step`, `path`, and `marker` entries starting at the
  production entry point and ending at the runtime effect.
- `tests`: `path`, `name`, and `exercises` (the traced production path the test
  drives).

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
      "id": "hotpotqa-launcher-recipe-deferred-async",
      "requirement": "The HotPotQA launcher derives its full/smoke recipe from the inner contract, validates an independent smoke for later full launches, freezes the rendered recipe, and starts deferred asynchronous training.",
      "production_entry": {
        "path": "scripts/launch_hotpotqa_async_cygnus.sh",
        "markers": [
          "scripts/launch_hotpotqa_async_cygnus.py",
          "precheck_hotpotqa_smoke.py",
          "prepare_hotpotqa_run.py",
          "verl.trainer.main_ppo"
        ]
      },
      "call_chain": [
        {
          "step": "shell resolves the shared full/smoke contract",
          "path": "scripts/launch_hotpotqa_async_cygnus.sh",
          "marker": "scripts/launch_hotpotqa_async_cygnus.py"
        },
        {
          "step": "shell-facing defaults derive from the inner experiment policy",
          "path": "scripts/launch_hotpotqa_async_cygnus.py",
          "marker": "HotpotQaShellContract().defaults"
        },
        {
          "step": "inner launch policy supplies mode scales and recipe values",
          "path": "cygnus/hotpotqa/model.py",
          "marker": "class HotpotQaLaunchPolicy:"
        },
        {
          "step": "read-only admission requires a passing independent smoke",
          "path": "scripts/precheck_hotpotqa_smoke.py",
          "marker": "HotpotQaSmokeAdmission"
        },
        {
          "step": "prepare writes the frozen launch record and recipe overrides",
          "path": "scripts/prepare_hotpotqa_run.py",
          "marker": "HotpotQaRunPreparer(settings).prepare(recipe)"
        },
        {
          "step": "launch contract validates and renders the verl recipe",
          "path": "cygnus/adapters/hotpotqa_launch.py",
          "marker": "class HotpotQaLaunchContract:"
        },
        {
          "step": "recipe validator composes full and smoke values from the same contract",
          "path": "cygnus/adapters/verl_config.py",
          "marker": "HotpotQaLaunchPolicy().recipe_scale"
        },
        {
          "step": "training starts through verl colocate_async recipe",
          "path": "scripts/launch_hotpotqa_async_cygnus.sh",
          "marker": "-m verl.trainer.main_ppo"
        }
      ],
      "tests": [
        {
          "path": "tests/adapters/test_hotpotqa_launcher.py",
          "name": "test_launcher_precheck_runs_before_any_directory_or_ray_creation",
          "exercises": "scripts/launch_hotpotqa_async_cygnus.sh"
        },
        {
          "path": "tests/adapters/test_hotpotqa_launcher.py",
          "name": "test_full_launch_requires_independent_smoke_before_any_run_or_ray",
          "exercises": "scripts/launch_hotpotqa_async_cygnus.sh"
        },
        {
          "path": "tests/adapters/test_hotpotqa_launcher.py",
          "name": "test_full_launcher_uses_shared_contract_values_and_smoke_gate",
          "exercises": "scripts/launch_hotpotqa_async_cygnus.py"
        },
        {
          "path": "tests/adapters/test_hotpotqa_launch_contract.py",
          "name": "test_full_contract_and_persistent_layout",
          "exercises": "cygnus/adapters/hotpotqa_launch.py"
        },
        {
          "path": "tests/adapters/test_hotpotqa_report.py",
          "name": "test_full_admission_selects_only_an_independent_current_revision_smoke",
          "exercises": "scripts/precheck_hotpotqa_smoke.py"
        }
      ]
    },
    {
      "id": "hotpotqa-deferred-current-policy-qa-reward-transferqueue",
      "requirement": "The deferred replay-buffer sampler scores the sampled old rollouts with the trainer policy client, applies the shared QA rubric and normalized-exact-match reward, records current scoring/re-ask versions, and writes rewards back to TransferQueue.",
      "production_entry": {
        "path": "scripts/launch_hotpotqa_async_cygnus.sh",
        "markers": [
          "deferred_sampling.py",
          "verl_reward.py"
        ]
      },
      "call_chain": [
        {
          "step": "launcher publishes the verl custom sampler and reward modules",
          "path": "scripts/launch_hotpotqa_async_cygnus.sh",
          "marker": "deferred_sampling.py"
        },
        {
          "step": "custom sampler re-exports the deferred replay buffer",
          "path": "cygnus/adapters/deferred_sampling.py",
          "marker": "CygnusDeferredScoringReplayBuffer"
        },
        {
          "step": "sample obtains the actual batch then runs the deferred pass",
          "path": "cygnus/adapters/deferred_scoring.py",
          "marker": "self._deferred_pass().run(batch, global_steps)"
        },
        {
          "step": "production factory obtains the trainer-owned policy client",
          "path": "cygnus/adapters/deferred_scoring.py",
          "marker": "trainer.llm_server_manager.get_client"
        },
        {
          "step": "the QA domain policy assembles rubric and normalized exact match",
          "path": "cygnus/reward/policy.py",
          "marker": "rubric=QaRubric()"
        },
        {
          "step": "deferred evidence records trainer, scoring, and re-ask versions",
          "path": "cygnus/adapters/deferred_scoring.py",
          "marker": "\"reask_weight_step\": item.reask_weight_step"
        },
        {
          "step": "TransferQueue sink writes computed rm_scores and diagnostics",
          "path": "cygnus/adapters/deferred_scoring.py",
          "marker": "\"rm_scores\": torch.nested.as_nested_tensor("
        },
        {
          "step": "TransferQueue adapter performs the actual kv batch write",
          "path": "cygnus/adapters/deferred_scoring.py",
          "marker": "transfer.kv_batch_put("
        }
      ],
      "tests": [
        {
          "path": "tests/adapters/test_qa_deferred_tracer.py",
          "name": "test_qa_deferred_replay_buffer_writes_back_qa_rewards_and_audit_fields",
          "exercises": "cygnus/adapters/deferred_scoring.py"
        },
        {
          "path": "tests/adapters/test_qa_deferred_tracer.py",
          "name": "test_qa_deferred_evidence_records_steps_versions_and_recomputable_qa_diagnostics",
          "exercises": "cygnus/adapters/deferred_scoring.py"
        },
        {
          "path": "tests/adapters/test_deferred_scoring.py",
          "name": "test_reask_weight_from_another_step_fails_the_inner_version_policy",
          "exercises": "cygnus/adapters/deferred_scoring.py"
        },
        {
          "path": "tests/reward/test_qa_domain.py",
          "name": "test_catalog_builds_the_qa_rubric_and_normalized_exact_match",
          "exercises": "cygnus/reward/policy.py"
        }
      ]
    },
    {
      "id": "hotpotqa-final-checkpoint-export",
      "requirement": "The final-checkpoint exporter resolves the full step-312 run, merges complete FSDP actor shards, and installs and verifies a servable HuggingFace checkpoint for held-out evaluation.",
      "production_entry": {
        "path": "scripts/export_hotpotqa_checkpoint.py",
        "markers": [
          "HotpotQaCheckpointExportCommand",
          "HotpotQaCheckpointExporter",
          "SubprocessModelMerger"
        ]
      },
      "call_chain": [
        {
          "step": "export CLI resolves a complete full run",
          "path": "scripts/export_hotpotqa_checkpoint.py",
          "marker": "paths = self.resolver.resolve(Path(raw_run_dir))"
        },
        {
          "step": "full-run resolver binds mode, final step, and checkpoint layout",
          "path": "cygnus/adapters/hotpotqa_evaluation.py",
          "marker": "class HotpotQaFullRunResolver:"
        },
        {
          "step": "checkpoint exporter validates source and staged output",
          "path": "cygnus/adapters/hotpotqa_checkpoint.py",
          "marker": "runner.merge(actor_dir, staging)"
        },
        {
          "step": "model merger invokes verl FSDP merge backend",
          "path": "cygnus/adapters/hotpotqa_checkpoint.py",
          "marker": "\"--backend\",\n            self.BACKEND,"
        },
        {
          "step": "evaluation binding validates the installed HuggingFace weights",
          "path": "cygnus/adapters/hotpotqa_evaluation.py",
          "marker": "cls.validate_checkpoint(checkpoint)"
        }
      ],
      "tests": [
        {
          "path": "tests/adapters/test_hotpotqa_eval.py",
          "name": "test_export_cli_merges_or_verifies_and_reports_errors",
          "exercises": "scripts/export_hotpotqa_checkpoint.py"
        },
        {
          "path": "tests/adapters/test_hotpotqa_eval.py",
          "name": "test_exporter_merges_staged_weights_and_preserves_config_and_tokenizer",
          "exercises": "cygnus/adapters/hotpotqa_checkpoint.py"
        }
      ]
    },
    {
      "id": "hotpotqa-held-out-same-policy-500-row-evaluation",
      "requirement": "Held-out evaluation binds the final full checkpoint, loads the frozen 500-row test split, and evaluates with the same QA domain policy, producing the per-sample journal and summary consumed by the run report.",
      "production_entry": {
        "path": "scripts/eval_hotpotqa.py",
        "markers": [
          "HotpotQaEvaluationBinding.load",
          "DomainPolicyCatalog().for_domain(\"qa\")",
          "generations.jsonl",
          "summary.json"
        ]
      },
      "call_chain": [
        {
          "step": "evaluation CLI binds the final checkpoint before generation",
          "path": "scripts/eval_hotpotqa.py",
          "marker": "binding = HotpotQaEvaluationBinding.load(Path(run_dir))"
        },
        {
          "step": "held-out loader requires exactly 500 unique frozen test rows",
          "path": "cygnus/adapters/hotpotqa_evaluation.py",
          "marker": "class HotpotQaTestDatasetLoader:"
        },
        {
          "step": "same QA policy supplies rubric and exact match to production evaluation",
          "path": "cygnus/reward/policy.py",
          "marker": "outcome_judge=NormalizedExactMatchJudge()"
        },
        {
          "step": "evaluation journal writes each solve, confidence, outcome, and truncation",
          "path": "cygnus/adapters/eval.py",
          "marker": "outcome=int(judgement.correct)"
        },
        {
          "step": "result writer persists the 500-row summary",
          "path": "cygnus/adapters/metrics.py",
          "marker": "class JsonResultWriter:"
        }
      ],
      "tests": [
        {
          "path": "tests/adapters/test_hotpotqa_eval.py",
          "name": "test_held_out_cli_writes_summary_that_the_report_auditor_accepts",
          "exercises": "scripts/eval_hotpotqa.py"
        },
        {
          "path": "tests/adapters/test_hotpotqa_eval.py",
          "name": "test_eval_cli_dry_run_binds_checkpoint_and_served_model_without_generation",
          "exercises": "scripts/eval_hotpotqa.py"
        }
      ]
    },
    {
      "id": "hotpotqa-held-out-same-policy-500-row-report",
      "requirement": "Held-out evaluation binds the final full checkpoint, loads the frozen 500-row test split, evaluates with the same QA domain policy, and produces per-sample journals whose outcomes and calibration metrics are recomputed by the HotPotQA report.",
      "production_entry": {
        "path": "scripts/launch_hotpotqa_async_cygnus.sh",
        "markers": [
          "finalize_hotpotqa_run.py"
        ]
      },
      "call_chain": [
        {
          "step": "launcher invokes finalization after training and device sampling",
          "path": "scripts/launch_hotpotqa_async_cygnus.sh",
          "marker": "finalize_hotpotqa_run.py"
        },
        {
          "step": "launcher postprocessing invokes the report generator",
          "path": "scripts/finalize_hotpotqa_run.py",
          "marker": "HotpotQaFinalizeCommand"
        },
        {
          "step": "postprocessor calls the report script as a real production step",
          "path": "cygnus/adapters/hotpotqa_finalization.py",
          "marker": "\"report_hotpotqa_run.py\""
        },
        {
          "step": "report recomputes normalized exact match from saved responses",
          "path": "cygnus/adapters/hotpotqa_report.py",
          "marker": "recomputed_outcome = int(judgement.correct)"
        }
      ],
      "tests": [
        {
          "path": "tests/adapters/test_hotpotqa_report.py",
          "name": "test_held_out_rejects_synchronized_forged_outcome_and_accuracy",
          "exercises": "cygnus/adapters/hotpotqa_report.py"
        },
        {
          "path": "tests/adapters/test_hotpotqa_finalize.py",
          "name": "test_finalize_cli_succeeds_when_summaries_and_report_run",
          "exercises": "scripts/finalize_hotpotqa_run.py"
        },
        {
          "path": "tests/adapters/test_hotpotqa_report.py",
          "name": "test_report_cli_writes_json_and_markdown_reports",
          "exercises": "cygnus/adapters/hotpotqa_report.py"
        },
        {
          "path": "tests/adapters/test_hotpotqa_launcher.py",
          "name": "test_launcher_checks_checkpoint_completeness_and_writes_summaries",
          "exercises": "scripts/launch_hotpotqa_async_cygnus.sh"
        }
      ]
    }
  ]
}
```
