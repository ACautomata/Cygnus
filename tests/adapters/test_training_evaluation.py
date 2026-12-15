import json
import sys
from pathlib import Path

import pytest

from cygnus.adapters.training_evaluation import TrainingEvaluationBinding
from scripts.eval_math import EvaluationRun, PaperEvalCommand

ROOT = Path(__file__).resolve().parents[2]


class TrainingRunFixture:
    def write(self, run_dir: Path, mode: str = "full") -> Path:
        checkpoint = (
            run_dir.parent / "checkpoints" / "global_step_234"
            / "actor" / "huggingface"
        )
        checkpoint.mkdir(parents=True)
        (checkpoint / "config.json").write_text("{}", encoding="utf-8")
        (checkpoint / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {"model.weight": "model-00001-of-00001.safetensors"}}),
            encoding="utf-8",
        )
        (checkpoint / "model-00001-of-00001.safetensors").write_bytes(b"weights")
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "launch_env.txt").write_text(
            "EXPERIMENT_MODE=" + mode + "\n"
            "RUN_NAME=rubric-rlcr-20261208-abcdef1\n"
            "TOTAL_STEPS=234\n"
            f"CKPT_DIR={run_dir.parent / 'checkpoints'}\n",
            encoding="utf-8",
        )
        return checkpoint


def test_training_binding_comes_from_the_final_checkpoint_of_the_same_run(tmp_path):
    run_dir = tmp_path / "rubric-rlcr-20261208-abcdef1" / "runs"
    checkpoint = TrainingRunFixture().write(run_dir)

    binding = TrainingEvaluationBinding.load(run_dir)

    assert binding.as_dict() == {
        "training_run_name": "rubric-rlcr-20261208-abcdef1",
        "checkpoint_dir": str(checkpoint),
        "checkpoint_step": 234,
    }
    assert binding.output_dir == run_dir / "evaluation" / "global_step_234"


def test_training_binding_rejects_a_smoke_run(tmp_path):
    run_dir = tmp_path / "rubric-rlcr-smoke" / "runs"
    TrainingRunFixture().write(run_dir, mode="smoke")

    with pytest.raises(ValueError, match="complete T10"):
        TrainingEvaluationBinding.load(run_dir)


def test_eval_command_passes_binding_to_the_eight_dataset_t8_flow(tmp_path, monkeypatch):
    run_dir = tmp_path / "rubric-rlcr-20261208-abcdef1" / "runs"
    checkpoint = TrainingRunFixture().write(run_dir)
    captured = {}

    def record_run(self, models, datasets, settings, concurrency=1, run_metadata=None, resume=True):
        captured["models"] = models
        captured["datasets"] = datasets
        captured["metadata"] = run_metadata
        captured["resume"] = resume
        capture_launch_before_run()
        return []

    def capture_launch_before_run():
        launch = json.loads((run_dir / "evaluation" / "global_step_234" / "launch.json").read_text())
        captured["launch_before_run"] = launch
        assert "--training-run-dir" in launch["argv"]

    monkeypatch.setattr(EvaluationRun, "run", record_run)
    exit_code = PaperEvalCommand().run([
        "--config", str(ROOT / "configs" / "eval" / "paper-all.json"),
        "--model", "rubric-rlcr",
        "--training-run-dir", str(run_dir),
        "--judge-base-url", "http://127.0.0.1:8007/v1",
        "--judge-served-model", "llama-judge",
    ])

    assert exit_code == 0
    assert len(captured["datasets"]) == 8
    assert captured["resume"] is True
    assert captured["metadata"]["training_run_name"] == "rubric-rlcr-20261208-abcdef1"
    assert captured["metadata"]["checkpoint_dir"] == str(checkpoint)
    assert captured["metadata"]["checkpoint_step"] == 234
    assert captured["metadata"]["judge_base_url"] == "http://127.0.0.1:8007/v1"
    assert all(dataset.limit is None for dataset in captured["datasets"])
    assert json.loads((run_dir / "evaluation" / "global_step_234" / "launch.json").read_text())["training_run_name"] == "rubric-rlcr-20261208-abcdef1"


def test_eval_command_records_real_argv_when_invoked_without_an_explicit_list(tmp_path, monkeypatch):
    run_dir = tmp_path / "rubric-rlcr-20261208-abcdef1" / "runs"
    TrainingRunFixture().write(run_dir)
    captured = {}

    def record_run(self, models, datasets, settings, concurrency=1, run_metadata=None, resume=True):
        captured["launch"] = json.loads((run_dir / "evaluation" / "global_step_234" / "launch.json").read_text())
        return []

    monkeypatch.setattr(EvaluationRun, "run", record_run)
    real_argv = [
        "scripts/eval_math.py",
        "--config", str(ROOT / "configs" / "eval" / "paper-all.json"),
        "--model", "rubric-rlcr",
        "--training-run-dir", str(run_dir),
        "--judge-base-url", "http://127.0.0.1:8007/v1",
    ]
    monkeypatch.setattr(sys, "argv", real_argv)

    exit_code = PaperEvalCommand().run()

    assert exit_code == 0
    assert captured["launch"]["argv"] == real_argv[1:]


def test_eval_command_rejects_an_output_override_with_a_training_run_dir(tmp_path):
    run_dir = tmp_path / "rubric-rlcr-20261208-abcdef1" / "runs"
    TrainingRunFixture().write(run_dir)

    with pytest.raises(SystemExit, match="--output"):
        PaperEvalCommand().run([
            "--config", str(ROOT / "configs" / "eval" / "paper-all.json"),
            "--model", "rubric-rlcr",
            "--training-run-dir", str(run_dir),
            "--output", str(tmp_path / "elsewhere"),
            "--judge-base-url", "http://127.0.0.1:8007/v1",
        ])


def test_training_binding_rejects_an_export_without_actual_weights(tmp_path):
    run_dir = tmp_path / "rubric-rlcr-20261208-abcdef1" / "runs"
    checkpoint = TrainingRunFixture().write(run_dir)
    (checkpoint / "model-00001-of-00001.safetensors").unlink()

    with pytest.raises(ValueError, match="model-00001-of-00001.safetensors"):
        TrainingEvaluationBinding.load(run_dir)


def test_bound_evaluation_rejects_a_different_checkpoint_before_reusing_generations(
    tmp_path, monkeypatch
):
    run_dir = tmp_path / "rubric-rlcr-20261208-abcdef1" / "runs"
    checkpoint = TrainingRunFixture().write(run_dir)
    output = run_dir / "evaluation" / "global_step_234"
    output.mkdir(parents=True)
    (output / "generations.jsonl").write_text('{"model":"rubric-rlcr"}\n')
    (output / "launch.json").write_text(json.dumps({
        "training_run_name": "rubric-rlcr-20261208-abcdef1",
        "checkpoint_dir": str(
            run_dir.parent / "checkpoints" / "global_step_230"
            / "actor" / "huggingface"
        ),
        "checkpoint_step": 230,
    }))
    called = False

    def unexpected_run(self, *args, **kwargs):
        nonlocal called
        called = True

    monkeypatch.setattr(EvaluationRun, "run", unexpected_run)
    with pytest.raises(SystemExit, match="different checkpoint"):
        PaperEvalCommand().run([
            "--config", str(ROOT / "configs" / "eval" / "paper-all.json"),
            "--model", "rubric-rlcr",
            "--training-run-dir", str(run_dir),
            "--judge-base-url", "http://127.0.0.1:8007/v1",
        ])

    assert called is False
    launch = json.loads((output / "launch.json").read_text())
    assert launch["checkpoint_step"] == 230
    assert str(checkpoint) not in launch["checkpoint_dir"]


def test_bound_evaluation_reports_missing_launch_without_a_traceback(tmp_path):
    missing = tmp_path / "missing-run"

    with pytest.raises(SystemExit, match="launch_env.txt") as caught:
        PaperEvalCommand().run([
            "--config", str(ROOT / "configs" / "eval" / "paper-all.json"),
            "--model", "rubric-rlcr",
            "--training-run-dir", str(missing),
        ])

    assert "Traceback" not in str(caught.value)
