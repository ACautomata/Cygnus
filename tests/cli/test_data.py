import tempfile
import unittest
from pathlib import Path
import subprocess
import sys

import pytest

from cygnus.adapters.prompts import TABC_PROMPT
from cygnus.cli import main
from cygnus.cli.build_big_math_digits import BigMathDigitsBuild
from tests.adapters.fakes import (
    ExampleDatasets,
    RecordingParquetWriter,
    StaticDatasetLoader,
)


class TestDataCommands:
    def test_help_lists_data_group(self):
        result = subprocess.run(
            [sys.executable, "-m", "cygnus.cli", "--help"],
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, result.stderr
        assert "data" in result.stdout

    @pytest.mark.parametrize(("command", "option"), [
        ("build big-math-digits", "--prompt-name"),
        ("build health-slice", "--source-parquet"),
        ("build hotpotqa", "--validate-full"),
        ("fetch paper-eval", "--output-dir"),
    ])
    def test_data_options(self, command, option, capsys):
        with pytest.raises(SystemExit) as result:
            main(["data", *command.split(), "--help"])
        assert result.value.code == 0
        assert option in capsys.readouterr().out


class TestData(unittest.TestCase):
    def setUp(self):
        tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(tmp_dir.cleanup)
        self._tmp_path = Path(tmp_dir.name)

    def test_build_command_exports_the_requested_prompt_variant(self):
        tmp_path = self._tmp_path
        examples = ExampleDatasets()
        loader = StaticDatasetLoader(
            {"big-math-digits": [examples.make("q1", "What is 3 + 4?", "7")]}
        )
        writer = RecordingParquetWriter()

        exit_code = BigMathDigitsBuild(loader, writer).run(
            [
                "--output-dir",
                str(tmp_path),
                "--prompt-name",
                "tabc",
                "--limit-train",
                "1",
                "--limit-test",
                "1",
            ]
        )

        assert exit_code == 0
        train_rows, _ = writer.calls[0]
        assert train_rows[0]["prompt"][0]["content"] == TABC_PROMPT
        assert train_rows[0]["reward_model"]["ground_truth"] == "7"
        assert train_rows[0]["extra_info"]["question"] == "What is 3 + 4?"
