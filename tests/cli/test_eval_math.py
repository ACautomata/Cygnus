import os
import subprocess
import sys
from pathlib import Path

import pytest

from cygnus.adapters.eval import EvaluationConfigLoader
from cygnus.cli.evaluation import EvaluationSetup
import unittest

ROOT = Path(__file__).resolve().parents[2]


class TestEvalMath(unittest.TestCase):

    def test_entry_point_explains_the_server_options_without_touching_a_server(self):
        result = subprocess.run(
            [sys.executable, "-m", "cygnus.cli", "eval", "math", "--help"],
            cwd=ROOT,
            env={**os.environ, "PYTHONPATH": str(ROOT)},
            capture_output=True,
            text=True,
            check=False,
        )

        assert result.returncode == 0
        assert "--model" in result.stdout
        assert "--base-url" in result.stdout
        assert "--datasets" in result.stdout
        assert "--output" in result.stdout
        assert "--judge-base-url" in result.stdout
        assert "--config" in result.stdout

    def test_paper_config_selection_applies_the_smoke_limit_to_every_dataset(self):
        config = EvaluationConfigLoader().load(
            ROOT / "configs" / "eval" / "paper-all.json"
        )
        command = EvaluationSetup(SystemExit)

        datasets = command.select_datasets(config, None, 20)

        assert len(datasets) == 8
        assert {dataset.limit for dataset in datasets} == {20}

    def test_unknown_model_name_is_rejected_with_the_available_choices(self):
        config = EvaluationConfigLoader().load(
            ROOT / "configs" / "eval" / "math-paper.json"
        )
        command = EvaluationSetup(SystemExit)

        with pytest.raises(SystemExit, match="unknown model"):
            command.select_models(config, "missing")

    def test_eval_command_splits_comma_separated_endpoints(self):
        command = EvaluationSetup(SystemExit)

        assert command.endpoint_urls(
            "http://127.0.0.1:8000/v1, http://127.0.0.1:8001/v1"
        ) == ("http://127.0.0.1:8000/v1", "http://127.0.0.1:8001/v1")
