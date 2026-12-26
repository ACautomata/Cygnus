# Cygnus

## Training with verl

Use a clean verl-das checkout at `580141f9` with its pinned verl submodule
`88512193`. For an older deployment with local patches, prepare a fresh checkout
and point `VERL_DAS_ROOT` there. The launchers never reset or edit either tree.
Install Cygnus dependencies (including `wrapt`) in the driver and Ray worker
environments. Check the checkout with `bash scripts/check_verl.sh`.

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
