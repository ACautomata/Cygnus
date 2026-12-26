"""Cygnus command line and legacy scoring demo."""

from __future__ import annotations

import argparse
import importlib
import sys
from typing import Sequence


COMMANDS = {
    "check release": "check_release",
    "check verl": "check_verl",
    "train recipe": "render_verl_recipe",
    "train arm-symmetry": "check_arm_symmetry",
    "train provenance": "scoring_arm_provenance",
    "train precheck-hotpotqa": "precheck_hotpotqa",
    "train smoke-gate": "precheck_hotpotqa_smoke",
    "train prepare-hotpotqa": "prepare_hotpotqa_run",
    "train sample-devices": "sample_hotpotqa_devices",
    "train finalize-hotpotqa": "finalize_hotpotqa_run",
    "train export-checkpoint": "export_hotpotqa_checkpoint",
    "train hotpotqa-contract": "launch_hotpotqa_async_cygnus",
    "data build big-math-digits": "build_big_math_digits",
    "data build health-slice": "build_health_slice",
    "data build hotpotqa": "build_hotpot_qa",
    "data fetch paper-eval": "fetch_paper_eval_data",
    "summarize scoring-costs": "summarize_scoring_costs",
    "summarize reward-diagnostics": "summarize_reward_diagnostics",
    "summarize deferred-scoring": "summarize_deferred_scoring",
    "report rubric-rlcr": "report_rubric_rlcr_run",
    "report prompt-comparison": "report_rubric_prompt_comparison",
    "report paired-confidence": "report_paired_confidence",
    "report hotpotqa": "report_hotpotqa_run",
}


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or (args[0].startswith("-") and args[0] not in ("-h", "--help")):
        return importlib.import_module("cygnus.cli.demo").DemoCommand().run(args)

    # Parse one word at a time so each command owns its flags, including --help.
    path = ""
    while path not in COMMANDS:
        prefix = f"{path} " if path else ""
        choices = sorted({
            name.removeprefix(prefix).split()[0]
            for name in COMMANDS if name.startswith(prefix)
        })
        parser = argparse.ArgumentParser(
            prog=f"cygnus {path}".rstrip(),
            description=None if path else "Without a command, score sample rollouts.",
        )
        parser.add_argument("command", choices=choices)
        path = prefix + parser.parse_args(args[:1]).command
        args = args[1:]
    return importlib.import_module(f"cygnus.cli.{COMMANDS[path]}").main(args)
