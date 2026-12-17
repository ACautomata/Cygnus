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
    }
  ]
}
```
