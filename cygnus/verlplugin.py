"""Explicit Cygnus plugin for installed and PYTHONPATH-based verl deployments."""

import os

import verl

from cygnus.verl.integration import CygnusPlugin

# An editable Cygnus install should not affect unrelated verl jobs that
# auto-discover every entry point. Source deployments opt in by module name.
modules = os.getenv("VERL_USE_EXTERNAL_MODULES", "").split(",")
plugins = os.getenv("VERL_USE_EXTERNAL_PLUGINS", "").lower().split(",")
if __name__ in modules or "cygnus" in {name.strip() for name in plugins}:
    CygnusPlugin().install(verl.__version__)
