# Cygnus

Run `uv run cygnus --help` to discover commands and `uv run poe --help` to
list launcher and maintenance tasks. For example, preview the overrides for
[arm B](docs/two-arm-recipes.md) without starting a training job.

```sh
uv run cygnus train recipe configs/verl/rubric-rlcr.yaml --arm b
```

## Training with verl

Use a clean verl-das checkout at `580141f9` with its pinned verl submodule
`88512193`. For an older deployment with local patches, prepare a fresh checkout
and point `VERL_DAS_ROOT` there. The launchers never reset or edit either tree.
Install Cygnus dependencies (including `wrapt`) in the driver and Ray worker
environments. Check the checkout with `uv run poe check-verl`.

For existing runs, keep the original clean release at the absolute path
frozen in each `launch.sh`. Older scripts still call release checks, recipe
renderers and summaries under that checkout's `scripts/` directory. Deploy
the new release in a separate directory and choose a new `RUN_NAME`. To
replay an old run, restore its original environment and execute its unchanged
`./launch.sh` from the run directory. An in-place upgrade breaks that path.

From a clean release checkout, run `uv run poe check-experiment-release`
before submitting a job. With `MODEL_PATH`, `DATA_DIR`, `HEALTH_SLICE_PATH` and `CKPT_ROOT`
configured, run `uv run poe train-rubric-rlcr`. On a training host
without uv or Poe, run the same launcher from the repository root with the
training dependencies installed for the system interpreter.

```sh
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
/usr/bin/python3 -m cygnus.cli train rubric-rlcr
```

The same environment variables apply to both forms. The `train-hotpotqa`
task uses `train hotpotqa-async` in the CLI.

Installed packages expose the `cygnus` entry point in `verl.plugins`. Select it
with `VERL_USE_EXTERNAL_PLUGINS=cygnus`. For source deployments, the launchers set `VERL_USE_EXTERNAL_MODULES=cygnus.verlplugin` for the driver
and workers. The plugin uses import callbacks for the backend APIs that verl
0.9.0 does not expose as registries. Only the explicit ST arm installs the joint
loss, gradient observer and TransferQueue extensions. See
[the plugin registration](cygnus/verl/integration.py) for the affected APIs.

## Development

Use Python 3.11+ for [Ordo](https://github.com/ACautomata/Ordo/tree/04e48cb6ff3ee6721da611d8873900d01037b29b)
hooks and run `uv run poe install-git-hooks` once per clone. Run
`uv run python .github/scripts/validate.py --scope ticket` for targeted checks. See
[Git Flow](docs/agents/git-flow.md) and [validation](docs/agents/workspace-protocol.md).
