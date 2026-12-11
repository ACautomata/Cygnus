import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

from cygnus.adapters.eval import EvaluationConfigLoader
from cygnus.adapters.prompts import TABC_PROMPT
from tests.adapters.fakes import (
    ExampleDatasets,
    RecordingParquetWriter,
    StaticDatasetLoader,
)

ROOT = Path(__file__).resolve().parents[2]


class ScriptModuleLoader:
    """Loads one scripts/*.py entry point as an importable module."""

    def load(self, name: str):
        path = ROOT / "scripts" / f"{name}.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module


def test_entry_point_explains_the_server_options_without_touching_a_server():
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "eval_math.py"), "--help"],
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


def test_paper_config_selection_applies_the_smoke_limit_to_every_dataset():
    module = ScriptModuleLoader().load("eval_math")
    config = EvaluationConfigLoader().load(
        ROOT / "configs" / "eval" / "paper-all.json"
    )
    command = module.PaperEvalCommand()

    datasets = command.select_datasets(config, None, 20)

    assert len(datasets) == 8
    assert {dataset.limit for dataset in datasets} == {20}


def test_unknown_model_name_is_rejected_with_the_available_choices():
    module = ScriptModuleLoader().load("eval_math")
    config = EvaluationConfigLoader().load(
        ROOT / "configs" / "eval" / "math-paper.json"
    )
    command = module.PaperEvalCommand()

    with pytest.raises(SystemExit, match="unknown model"):
        command.select_models(config, "missing")


def test_build_command_exports_the_requested_prompt_variant(tmp_path):
    module = ScriptModuleLoader().load("build_big_math_digits")
    examples = ExampleDatasets()
    loader = StaticDatasetLoader(
        {"big-math-digits": [examples.make("q1", "What is 3 + 4?", "7")]}
    )
    writer = RecordingParquetWriter()

    exit_code = module.BigMathDigitsBuild(loader, writer).run(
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


def test_eval_command_splits_comma_separated_endpoints():
    module = ScriptModuleLoader().load("eval_math")
    command = module.PaperEvalCommand()

    assert command.endpoint_urls(
        "http://127.0.0.1:8000/v1, http://127.0.0.1:8001/v1"
    ) == ("http://127.0.0.1:8000/v1", "http://127.0.0.1:8001/v1")


def test_replica_server_uses_external_model_and_hf_paths(tmp_path):
    capture = tmp_path / "setsid-args.txt"
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    setsid = fake_bin / "setsid"
    setsid.write_text(
        "#!/bin/sh\nprintf '%s\\n' \"$@\" > \"$CYGNUS_TEST_CAPTURE\"\n",
        encoding="utf-8",
    )
    setsid.chmod(0o755)
    log_dir = tmp_path / "serve-logs"
    environment = {
        **os.environ,
        "PATH": f"{fake_bin}{os.pathsep}{os.environ['PATH']}",
        "CYGNUS_TEST_CAPTURE": str(capture),
        "REPLICAS": "1",
        "CARD_OFFSET": "7",
        "HF_HOME": "/openbayes/model-volume/hf",
    }

    result = subprocess.run(
        [
            "bash",
            "-c",
            'source "$1" start "$2" "$3" "$4" "$5"; wait',
            "bash",
            str(ROOT / "scripts" / "serve_eval_replicas.sh"),
            "/openbayes/checkpoint-volume/rlcr",
            "rlcr-math",
            str(log_dir),
            "18000",
        ],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    arguments = capture.read_text(encoding="utf-8").splitlines()
    assert "/openbayes/checkpoint-volume/rlcr" in arguments
    assert "HIP_VISIBLE_DEVICES=7" in arguments
    assert "HF_HOME=/openbayes/model-volume/hf" in arguments
    assert not any(argument.startswith("HF_HOME=/root") for argument in arguments)
    assert "HF_HUB_OFFLINE=1" in arguments
