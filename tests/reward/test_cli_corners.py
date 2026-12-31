"""The CLI demonstrates the four bimodal corners end to end.

The four corner rewards (1.5, 1.3, 0.7, 0.05) must be visible on the real
command-line output, not just in unit tests. This drives the shipped example
files through ``cygnus.cli.main`` exactly as a researcher would.
"""

import io
import json
from contextlib import redirect_stdout
from pathlib import Path

from cygnus.cli import main
import unittest

ROOT = Path(__file__).resolve().parents[2]
ROLLOUTS = ROOT / "examples" / "bimodal-corners-rollouts.jsonl"
SCORER = ROOT / "examples" / "scripted-scorer-corners.json"


class CliRun:
    def output(self, *args: str) -> str:
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            exit_code = main(
                ["--rollouts", str(ROLLOUTS), "--scorer", str(SCORER), *args]
            )
        assert exit_code == 0
        return buffer.getvalue()


class TestCliCorners(unittest.TestCase):
    def test_the_corner_examples_cover_the_four_quadrants(self):
        rows = [
            json.loads(line)
            for line in ROLLOUTS.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

        assert [row["rollout_id"] for row in rows] == [
            "correct_sure",
            "wrong_unsure",
            "correct_unsure",
            "wrong_sure",
        ]
        script = json.loads(SCORER.read_text(encoding="utf-8"))
        assert set(script) == {row["rollout_id"] for row in rows}

    def test_the_cli_prints_all_four_corner_rewards_for_the_bimodal_shape(self):
        output = CliRun().output("--reward-shape", "bimodal")

        assert "rollout correct_sure reward=1.500" in output
        assert "rollout wrong_unsure reward=1.300" in output
        assert "rollout correct_unsure reward=0.700" in output
        assert "rollout wrong_sure reward=0.050" in output
        assert "shape=bimodal" in output

    def test_the_wrong_sure_corner_is_the_global_minimum_in_the_output(self):
        output = CliRun().output("--reward-shape", "bimodal")

        rewards = {}
        for line in output.splitlines():
            if not line.startswith("rollout "):
                continue
            parts = line.split()
            rewards[parts[1]] = float(parts[2].split("=")[1])

        assert min(rewards, key=rewards.get) == "wrong_sure"
        assert rewards["wrong_sure"] < rewards["correct_unsure"] < rewards[
            "wrong_unsure"
        ] < rewards["correct_sure"]
