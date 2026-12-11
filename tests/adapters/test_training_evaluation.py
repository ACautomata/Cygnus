import json
import threading
import urllib.error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from cygnus.adapters.training_evaluation import TrainingEvaluationBinding
from scripts.eval_math import EvaluationRun, PaperEvalCommand

ROOT = Path(__file__).resolve().parents[2]


class TrainingRunFixture:
    def write(self, run_dir: Path, mode: str = "full") -> Path:
        checkpoint = run_dir.parent / "checkpoints" / "global_step_234" / "huggingface"
        checkpoint.mkdir(parents=True)
        (checkpoint / "config.json").write_text("{}", encoding="utf-8")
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
    assert binding.output_dir == run_dir / "evaluation"


def test_training_binding_rejects_a_smoke_run(tmp_path):
    run_dir = tmp_path / "rubric-rlcr-smoke" / "runs"
    TrainingRunFixture().write(run_dir, mode="smoke")

    with pytest.raises(ValueError, match="complete T10"):
        TrainingEvaluationBinding.load(run_dir)


def test_eval_command_rejects_a_served_model_from_another_checkpoint(
    tmp_path, monkeypatch
):
    run_dir = tmp_path / "rubric-rlcr-20261208-abcdef1" / "runs"
    TrainingRunFixture().write(run_dir)
    monkeypatch.setattr(
        "scripts.eval_math.OpenAIModelCatalog.list_models",
        lambda self, base_url, timeout: [
            {"id": "wrong-checkpoint", "root": "/another/checkpoint"}
        ],
    )
    monkeypatch.setattr(EvaluationRun, "run", lambda *args, **kwargs: pytest.fail("must not run"))

    with pytest.raises(SystemExit, match="not the training checkpoint"):
        PaperEvalCommand().run([
            "--config", str(ROOT / "configs" / "eval" / "paper-all.json"),
            "--model", "rubric-rlcr",
            "--training-run-dir", str(run_dir),
            "--served-model", "wrong-checkpoint",
            "--judge-base-url", "http://127.0.0.1:8007/v1",
            "--judge-served-model", "llama-judge",
        ])


def test_model_catalog_rejects_a_different_root():
    from cygnus.adapters.generator import OpenAIModelCatalog

    catalog = OpenAIModelCatalog()
    catalog.list_models = lambda base_url, timeout: [
        {"id": "policy", "root": "/checkpoint/other"}
    ]
    with pytest.raises(ValueError, match="not the training checkpoint"):
        catalog.verify_checkpoint(["http://localhost/v1"], "policy", "/checkpoint/final")


def test_model_catalog_checks_every_replica_and_the_exact_served_name():
    from cygnus.adapters.generator import OpenAIModelCatalog

    models = {
        "http://first/v1": [{"id": "policy", "root": "/checkpoint/final"}],
        "http://second/v1": [{"id": "policy", "root": "/checkpoint/other"}],
    }
    catalog = OpenAIModelCatalog()
    catalog.list_models = lambda base_url, timeout: models[base_url]

    with pytest.raises(ValueError, match="http://second/v1.*not the training"):
        catalog.verify_checkpoint(list(models), "policy", "/checkpoint/final")

    catalog.list_models = lambda base_url, timeout: [
        {"id": "different", "root": "/checkpoint/final"}
    ]
    with pytest.raises(ValueError, match="'policy' is not exposed"):
        catalog.verify_checkpoint(["http://first/v1"], "policy", "/checkpoint/final")


def test_model_catalog_rejects_a_non_string_root():
    from cygnus.adapters.generator import OpenAIModelCatalog

    catalog = OpenAIModelCatalog()
    catalog.list_models = lambda base_url, timeout: [{"id": "policy", "root": 7}]

    with pytest.raises(ValueError, match="invalid root"):
        catalog.verify_checkpoint(["http://first/v1"], "policy", "/checkpoint/final")


def test_model_catalog_rejects_a_missing_root():
    from cygnus.adapters.generator import OpenAIModelCatalog

    catalog = OpenAIModelCatalog()
    catalog.list_models = lambda base_url, timeout: [{"id": "policy"}]

    with pytest.raises(ValueError, match="has no root"):
        catalog.verify_checkpoint(["http://first/v1"], "policy", "/checkpoint/final")


def test_model_catalog_wraps_an_unreachable_endpoint():
    from cygnus.adapters import generator

    def refuse(*args, **kwargs):
        raise urllib.error.URLError(ConnectionRefusedError("connection refused"))

    catalog = generator.OpenAIModelCatalog()
    catalog.list_models = refuse

    with pytest.raises(RuntimeError, match="cannot verify.*http://offline/v1/models"):
        catalog.verify_checkpoint(["http://offline/v1"], "policy", "/checkpoint/final")


def test_model_catalog_normalizes_existing_local_and_remote_paths(tmp_path):
    from cygnus.adapters.generator import OpenAIModelCatalog

    checkpoint = tmp_path / "final"
    checkpoint.mkdir()
    alias = tmp_path / "checkpoint-alias"
    alias.symlink_to(checkpoint, target_is_directory=True)
    catalog = OpenAIModelCatalog()
    catalog.list_models = lambda base_url, timeout: [
        {"id": "policy", "root": str(alias)}
    ]
    catalog.verify_checkpoint(["http://first/v1"], "policy", checkpoint)
    catalog.verify_checkpoint(["http://first/v1"], "policy", alias)

    catalog.list_models = lambda base_url, timeout: [
        {"id": "policy", "root": "/mnt/checkpoints/a/../final"}
    ]
    catalog.verify_checkpoint(
        ["http://first/v1"], "policy", "/mnt/checkpoints/final"
    )


def test_model_catalog_reads_the_real_models_endpoint(tmp_path):
    from cygnus.adapters.generator import OpenAIModelCatalog

    checkpoint = tmp_path / "final"
    checkpoint.mkdir()
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            requests.append(self.path)
            body = json.dumps(
                {"data": [{"id": "policy", "root": str(checkpoint)}]}
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base_url = f"http://127.0.0.1:{server.server_port}/v1"
        OpenAIModelCatalog().verify_checkpoint([base_url], "policy", checkpoint)
    finally:
        server.shutdown()
        server.server_close()
        thread.join()

    assert requests == ["/v1/models"]


def test_eval_command_uses_real_argv_when_called_without_an_argument_list(
    tmp_path, monkeypatch
):
    from scripts import eval_math

    run_dir = tmp_path / "rubric-rlcr-20261208-abcdef1" / "runs"
    TrainingRunFixture().write(run_dir)
    monkeypatch.setattr(
        eval_math.OpenAIModelCatalog, "verify_checkpoint", lambda *args: None
    )
    argv = [
        "eval_math.py",
        "--config",
        str(ROOT / "configs" / "eval" / "paper-all.json"),
        "--model",
        "rubric-rlcr",
        "--training-run-dir",
        str(run_dir),
        "--judge-base-url",
        "http://127.0.0.1:8007/v1",
        "--judge-served-model",
        "llama-judge",
    ]
    monkeypatch.setattr(eval_math.sys, "argv", argv)
    monkeypatch.setattr(eval_math.EvaluationRun, "run", lambda *args, **kwargs: [])

    assert PaperEvalCommand().run() == 0
    launch = json.loads((run_dir / "evaluation" / "launch.json").read_text())
    assert launch["argv"] == argv[1:]


def test_eval_command_rejects_output_that_would_be_ignored(tmp_path):
    run_dir = tmp_path / "rubric-rlcr-20261208-abcdef1" / "runs"
    TrainingRunFixture().write(run_dir)

    with pytest.raises(SystemExit, match="--output is fixed"):
        PaperEvalCommand().run(
            [
                "--config",
                str(ROOT / "configs" / "eval" / "paper-all.json"),
                "--model",
                "rubric-rlcr",
                "--training-run-dir",
                str(run_dir),
                "--output",
                str(tmp_path / "ignored"),
            ]
        )


def test_eval_command_passes_binding_to_the_eight_dataset_t8_flow(
    tmp_path, monkeypatch
):
    run_dir = tmp_path / "rubric-rlcr-20261208-abcdef1" / "runs"
    checkpoint = TrainingRunFixture().write(run_dir)
    monkeypatch.setattr(
        "scripts.eval_math.OpenAIModelCatalog.verify_checkpoint",
        lambda self, urls, served, expected: (
            served == str(checkpoint) or (_ for _ in ()).throw(
                ValueError(f"served model {served!r} does not match {expected}")
            )
        ),
    )
    captured = {}

    def record_run(
        self, models, datasets, settings, concurrency=1, run_metadata=None, resume=True
    ):
        captured["models"] = models
        captured["datasets"] = datasets
        captured["metadata"] = run_metadata
        captured["resume"] = resume
        capture_launch_before_run()
        return []

    def capture_launch_before_run():
        launch = json.loads((run_dir / "evaluation" / "launch.json").read_text())
        captured["launch_before_run"] = launch
        assert "--training-run-dir" in launch["argv"]

    monkeypatch.setattr(EvaluationRun, "run", record_run)
    exit_code = PaperEvalCommand().run(
        [
            "--config",
            str(ROOT / "configs" / "eval" / "paper-all.json"),
            "--model",
            "rubric-rlcr",
            "--training-run-dir",
            str(run_dir),
            "--judge-base-url",
            "http://127.0.0.1:8007/v1",
            "--judge-served-model",
            "llama-judge",
        ]
    )

    assert exit_code == 0
    assert len(captured["datasets"]) == 8
    assert captured["resume"] is True
    assert captured["metadata"]["training_run_name"] == "rubric-rlcr-20261208-abcdef1"
    assert captured["metadata"]["checkpoint_dir"] == str(checkpoint)
    assert captured["metadata"]["checkpoint_step"] == 234
    assert captured["metadata"]["judge_base_url"] == "http://127.0.0.1:8007/v1"
    assert all(dataset.limit is None for dataset in captured["datasets"])
    assert (
        json.loads((run_dir / "evaluation" / "launch.json").read_text())[
            "training_run_name"
        ]
        == "rubric-rlcr-20261208-abcdef1"
    )
