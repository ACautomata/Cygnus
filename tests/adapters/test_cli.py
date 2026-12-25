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
    hf_home = tmp_path / "hf-cache"
    hf_home.mkdir()
    environment = {
        **os.environ,
        "PATH": f"{fake_bin}{os.pathsep}{os.environ['PATH']}",
        "CYGNUS_TEST_CAPTURE": str(capture),
        "REPLICAS": "1",
        "CARD_OFFSET": "7",
        "HF_HOME": str(hf_home),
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
    assert f"HF_HOME={hf_home}" in arguments
    assert not any(argument.startswith("HF_HOME=/root") for argument in arguments)
    assert "HF_HUB_OFFLINE=1" in arguments


class CliScenario:
    def run_replica_script(self, tmp_path, model, extra_env=None, replicas="1"):
        capture = tmp_path / "setsid-args.txt"
        fake_bin = tmp_path / "bin"
        fake_bin.mkdir(exist_ok=True)
        setsid = fake_bin / "setsid"
        setsid.write_text(
            "#!/bin/sh\nprintf '%s\\n' \"$@\" >> \"$CYGNUS_TEST_CAPTURE\"\n",
            encoding="utf-8",
        )
        setsid.chmod(0o755)
        log_dir = tmp_path / "serve-logs"
        environment = {
            **os.environ,
            "PATH": f"{fake_bin}{os.pathsep}{os.environ['PATH']}",
            "CYGNUS_TEST_CAPTURE": str(capture),
            "REPLICAS": replicas,
        }
        environment.pop("HF_HOME", None)
        environment.update(extra_env or {})
        result = subprocess.run(
            [
                "bash",
                "-c",
                'source "$1" start "$2" "$3" "$4" "$5"; wait',
                "bash",
                str(ROOT / "scripts" / "serve_eval_replicas.sh"),
                model,
                "served",
                str(log_dir),
                "18000",
            ],
            cwd=ROOT,
            env=environment,
            capture_output=True,
            text=True,
            check=False,
        )
        return result, log_dir, capture


scenario = CliScenario()


def test_replica_server_fails_fast_when_hub_model_has_no_hf_home(tmp_path):
    result, log_dir, capture = scenario.run_replica_script(
        tmp_path, "mehuldamani/big-math-digits-v2-brier-base-tabc"
    )

    assert result.returncode != 0
    assert "HF_HOME" in result.stderr
    assert not log_dir.exists()
    assert not capture.exists()


def test_replica_server_allows_a_local_model_directory_without_hf_home(tmp_path):
    local_model = tmp_path / "checkpoint"
    local_model.mkdir()

    result, _, capture = scenario.run_replica_script(tmp_path, str(local_model))

    assert result.returncode == 0, result.stderr
    assert str(local_model) in capture.read_text(encoding="utf-8")
    assert "HF_HUB_OFFLINE=1" in capture.read_text(encoding="utf-8")


def test_replica_server_rejects_a_non_numeric_card_offset(tmp_path):
    local_model = tmp_path / "checkpoint"
    local_model.mkdir()

    result, log_dir, capture = scenario.run_replica_script(
        tmp_path, str(local_model), extra_env={"CARD_OFFSET": "two"}
    )

    assert result.returncode != 0
    assert "CARD_OFFSET" in result.stderr
    assert not log_dir.exists()
    assert not capture.exists()


def test_replica_server_rejects_a_negative_card_offset(tmp_path):
    local_model = tmp_path / "checkpoint"
    local_model.mkdir()

    result, log_dir, _ = scenario.run_replica_script(
        tmp_path, str(local_model), extra_env={"CARD_OFFSET": "-1"}
    )

    assert result.returncode != 0
    assert "CARD_OFFSET" in result.stderr
    assert not log_dir.exists()


def test_replica_server_rejects_an_invalid_replica_count(tmp_path):
    local_model = tmp_path / "checkpoint"
    local_model.mkdir()

    for replicas in ("0", "eight", "-2"):
        result, log_dir, _ = scenario.run_replica_script(
            tmp_path, str(local_model), replicas=replicas
        )
        assert result.returncode != 0
        assert "REPLICAS" in result.stderr
        assert not log_dir.exists()


def test_replica_server_maps_card_offset_across_replicas(tmp_path):
    local_model = tmp_path / "checkpoint"
    local_model.mkdir()

    result, _, capture = scenario.run_replica_script(
        tmp_path,
        str(local_model),
        extra_env={"CARD_OFFSET": "2"},
        replicas="3",
    )

    assert result.returncode == 0, result.stderr
    lines = capture.read_text(encoding="utf-8").splitlines()
    assert "HIP_VISIBLE_DEVICES=2" in lines
    assert "HIP_VISIBLE_DEVICES=3" in lines
    assert "HIP_VISIBLE_DEVICES=4" in lines


def test_replica_server_rejects_an_empty_hf_home_for_a_hub_model(tmp_path):
    result, log_dir, _ = scenario.run_replica_script(
        tmp_path, "org/model", extra_env={"HF_HOME": ""}
    )

    assert result.returncode != 0
    assert "HF_HOME" in result.stderr
    assert not log_dir.exists()


def test_replica_server_rejects_a_max_model_len_below_the_eval_minimum(tmp_path):
    local_model = tmp_path / "checkpoint"
    local_model.mkdir()

    result, log_dir, capture = scenario.run_replica_script(
        tmp_path, str(local_model), extra_env={"MAX_MODEL_LEN": "6144"}
    )

    assert result.returncode != 0
    assert "MAX_MODEL_LEN" in result.stderr
    assert "12288" in result.stderr
    assert not log_dir.exists()
    assert not capture.exists()


@pytest.mark.parametrize("value", ["zero", "-1", "12k"])
def test_replica_server_rejects_a_non_numeric_max_model_len(tmp_path, value):
    local_model = tmp_path / "checkpoint"
    local_model.mkdir()

    result, log_dir, capture = scenario.run_replica_script(
        tmp_path, str(local_model), extra_env={"MAX_MODEL_LEN": value}
    )

    assert result.returncode != 0
    assert "MAX_MODEL_LEN" in result.stderr
    assert not log_dir.exists()
    assert not capture.exists()


def test_replica_server_passes_the_default_max_model_len_to_vllm(tmp_path):
    local_model = tmp_path / "checkpoint"
    local_model.mkdir()

    result, _, capture = scenario.run_replica_script(tmp_path, str(local_model))

    assert result.returncode == 0, result.stderr
    arguments = capture.read_text(encoding="utf-8").splitlines()
    index = arguments.index("--max-model-len")
    assert arguments[index + 1] == "12288"
