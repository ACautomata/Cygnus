import json
import sys
import threading
import urllib.error
from pathlib import Path
from wsgiref.simple_server import make_server
import pytest
from cygnus.adapters.training_evaluation import TrainingEvaluationBinding
from cygnus.cli import main
from cygnus.cli.eval_math import EvaluationRun, PaperEvalCommand
from cygnus.cli.report_rubric_rlcr_run import RunReportCommand
from cygnus.adapters.generator import OpenAIModelCatalog
from cygnus.adapters import generator
import unittest
import tempfile


ROOT = Path(__file__).resolve().parents[2]


class ModelsEndpoint:
    def __init__(self, checkpoint):
        self.checkpoint = checkpoint
        self.requests = []

    def __call__(self, environ, start_response):
        self.requests.append(environ["PATH_INFO"])
        body = json.dumps(
            {"data": [{"id": "policy", "root": str(self.checkpoint)}]}
        ).encode()
        start_response(
            "200 OK",
            [
                ("Content-Type", "application/json"),
                ("Content-Length", str(len(body))),
            ],
        )
        return [body]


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


class TrainingEvaluationScenario:
    def bound_arguments(self, run_dir, extra=()):
        return [
            "--config", str(ROOT / "configs" / "eval" / "paper-all.json"),
            "--model", "rubric-rlcr",
            "--training-run-dir", str(run_dir),
            "--judge-base-url", "http://127.0.0.1:8007/v1",
            "--judge-served-model", "llama-judge",
            *extra,
        ]


scenario = TrainingEvaluationScenario()


class TestTrainingEvaluation(unittest.TestCase):
    def _tmp_path(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        return Path(tmp.name).resolve()

    def _monkeypatch(self):
        mp = pytest.MonkeyPatch()
        self.addCleanup(mp.undo)
        return mp

    def test_training_binding_comes_from_the_final_checkpoint_of_the_same_run(self):
        tmp_path = self._tmp_path()
        run_dir = tmp_path / "rubric-rlcr-20261208-abcdef1" / "runs"
        checkpoint = TrainingRunFixture().write(run_dir)

        binding = TrainingEvaluationBinding.load(run_dir)

        assert binding.as_dict() == {
            "training_run_name": "rubric-rlcr-20261208-abcdef1",
            "checkpoint_dir": str(checkpoint),
            "checkpoint_step": 234,
        }
        assert binding.output_dir == run_dir / "evaluation" / "global_step_234"

    def test_training_binding_rejects_a_smoke_run(self):
        tmp_path = self._tmp_path()
        run_dir = tmp_path / "rubric-rlcr-smoke" / "runs"
        TrainingRunFixture().write(run_dir, mode="smoke")

        with pytest.raises(ValueError, match="complete T10"):
            TrainingEvaluationBinding.load(run_dir)

    def test_eval_command_passes_binding_to_the_eight_dataset_t8_flow(self):
        tmp_path = self._tmp_path()
        monkeypatch = self._monkeypatch()
        run_dir = tmp_path / "rubric-rlcr-20261208-abcdef1" / "runs"
        checkpoint = TrainingRunFixture().write(run_dir)
        captured = {}
        monkeypatch.setattr(
            "cygnus.cli.eval_math.OpenAIModelCatalog.verify_checkpoint",
            lambda self, urls, served, expected: None,
        )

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
        launch_record = json.loads((run_dir / "evaluation" / "global_step_234" / "launch.json").read_text())
        assert launch_record["training_run_name"] == "rubric-rlcr-20261208-abcdef1"
        assert launch_record["max_model_len"] == 12288
        assert captured["metadata"]["max_model_len"] == 12288

    def test_eval_command_records_real_argv_when_invoked_without_an_explicit_list(self):
        tmp_path = self._tmp_path()
        monkeypatch = self._monkeypatch()
        run_dir = tmp_path / "rubric-rlcr-20261208-abcdef1" / "runs"
        TrainingRunFixture().write(run_dir)
        captured = {}
        monkeypatch.setattr(
            "cygnus.cli.eval_math.OpenAIModelCatalog.verify_checkpoint",
            lambda self, urls, served, expected: None,
        )

        def record_run(self, models, datasets, settings, concurrency=1, run_metadata=None, resume=True):
            captured["launch"] = json.loads((run_dir / "evaluation" / "global_step_234" / "launch.json").read_text())
            return []

        monkeypatch.setattr(EvaluationRun, "run", record_run)
        real_argv = [
            "cygnus", "eval", "math",
            "--config", str(ROOT / "configs" / "eval" / "paper-all.json"),
            "--model", "rubric-rlcr",
            "--training-run-dir", str(run_dir),
            "--judge-base-url", "http://127.0.0.1:8007/v1",
            "--judge-served-model", "llama-judge",
        ]
        monkeypatch.setattr(sys, "argv", real_argv)

        assert main() == 0
        assert captured["launch"]["argv"] == real_argv[3:]

    def test_bound_evaluation_rejects_a_different_checkpoint_before_reusing_generations(self):
        tmp_path = self._tmp_path()
        monkeypatch = self._monkeypatch()
        run_dir = tmp_path / "rubric-rlcr-20261208-abcdef1" / "runs"
        checkpoint = TrainingRunFixture().write(run_dir)
        output = run_dir / "evaluation" / "global_step_234"
        output.mkdir(parents=True)
        (output / "generations.jsonl").write_text('{"model":"rubric-rlcr"}\n')
        (output / "launch.json").write_text(json.dumps({
            "training_run_name": "rubric-rlcr-20261208-abcdef1",
            "checkpoint_dir": str(run_dir.parent / "checkpoints" / "global_step_230" / "actor" / "huggingface"),
            "checkpoint_step": 230,
        }))
        called = False

        def unexpected_run(self, *args, **kwargs):
            nonlocal called
            called = True

        monkeypatch.setattr(EvaluationRun, "run", unexpected_run)
        with pytest.raises(SystemExit, match="different checkpoint"):
            PaperEvalCommand().run(scenario.bound_arguments(run_dir))

        assert called is False
        assert str(checkpoint) not in json.loads((output / "launch.json").read_text())["checkpoint_dir"]

    def test_bound_evaluation_has_a_fixed_output_and_auditable_argv(self):
        tmp_path = self._tmp_path()
        monkeypatch = self._monkeypatch()
        run_dir = tmp_path / "rubric-rlcr-20261208-abcdef1" / "runs"
        TrainingRunFixture().write(run_dir)
        reports = []
        monkeypatch.setattr(
            "cygnus.cli.eval_math.OpenAIModelCatalog.verify_checkpoint",
            lambda self, urls, served, expected: None,
        )

        def record_run(self, *args, **kwargs):
            return []

        monkeypatch.setattr(EvaluationRun, "run", record_run)
        monkeypatch.setattr(RunReportCommand, "run", lambda self, argv: reports.append(argv) or 0)
        argv = scenario.bound_arguments(run_dir)
        assert PaperEvalCommand().run(argv) == 0

        launch = json.loads((run_dir / "evaluation" / "global_step_234" / "launch.json").read_text())
        assert launch["argv"] == argv
        assert reports == [[str(run_dir)]]

        with pytest.raises(SystemExit, match="--output"):
            PaperEvalCommand().run(scenario.bound_arguments(run_dir, ["--output", str(tmp_path / "other")]))

    def test_bound_evaluation_does_not_guess_the_source_of_an_unlabelled_journal(self):
        tmp_path = self._tmp_path()
        run_dir = tmp_path / "rubric-rlcr-20261208-abcdef1" / "runs"
        TrainingRunFixture().write(run_dir)
        binding = TrainingEvaluationBinding.load(run_dir)
        binding.output_dir.mkdir(parents=True)
        (binding.output_dir / "generations.jsonl").write_text('{"model":"rubric-rlcr"}\n')

        with pytest.raises(ValueError, match="provenance"):
            binding.validate_launch(binding.output_dir)

    def test_training_binding_rejects_an_export_without_actual_weights(self):
        tmp_path = self._tmp_path()
        run_dir = tmp_path / "rubric-rlcr-20261208-abcdef1" / "runs"
        checkpoint = TrainingRunFixture().write(run_dir)
        (checkpoint / "model-00001-of-00001.safetensors").unlink()

        with pytest.raises(ValueError, match="model-00001-of-00001.safetensors"):
            TrainingEvaluationBinding.load(run_dir)

    def test_bound_evaluation_reports_a_missing_run_without_a_traceback(self):
        tmp_path = self._tmp_path()
        with pytest.raises(SystemExit, match="launch_env.txt") as caught:
            PaperEvalCommand().run(scenario.bound_arguments(tmp_path / "missing-run"))

        assert "Traceback" not in str(caught.value)

    def test_training_binding_accepts_a_nonempty_single_file_safetensors_export(self):
        tmp_path = self._tmp_path()
        run_dir = tmp_path / "rubric-rlcr-20261208-abcdef1" / "runs"
        checkpoint = TrainingRunFixture().write(run_dir)
        (checkpoint / "model.safetensors.index.json").unlink()
        (checkpoint / "model-00001-of-00001.safetensors").unlink()
        (checkpoint / "model.safetensors").write_bytes(b"complete merged model")

        binding = TrainingEvaluationBinding.load(run_dir)

        assert binding.checkpoint_dir == checkpoint

    def test_training_binding_rejects_an_empty_single_file_export(self):
        tmp_path = self._tmp_path()
        run_dir = tmp_path / "rubric-rlcr-20261208-abcdef1" / "runs"
        checkpoint = TrainingRunFixture().write(run_dir)
        (checkpoint / "model.safetensors.index.json").unlink()
        (checkpoint / "model-00001-of-00001.safetensors").unlink()
        (checkpoint / "model.safetensors").write_bytes(b"")

        with pytest.raises(ValueError, match="model.safetensors"):
            TrainingEvaluationBinding.load(run_dir)

    def test_training_binding_keeps_output_beside_the_run_when_checkpoint_subpath_is_linked(self):
        tmp_path = self._tmp_path()
        base = tmp_path / "rubric-rlcr-20261208-abcdef1"
        run_dir = base / "runs"
        run_dir.mkdir(parents=True)
        external = tmp_path / "volume" / "global_step_234" / "actor" / "huggingface"
        external.mkdir(parents=True)
        (external / "config.json").write_text("{}", encoding="utf-8")
        (external / "model.safetensors").write_bytes(b"weights")
        checkpoints = base / "checkpoints"
        checkpoints.mkdir()
        (checkpoints / "global_step_234").symlink_to(external.parents[1], target_is_directory=True)
        (run_dir / "launch_env.txt").write_text(
            "EXPERIMENT_MODE=full\n"
            "RUN_NAME=rubric-rlcr-20261208-abcdef1\n"
            "TOTAL_STEPS=234\n"
            f"CKPT_DIR={checkpoints}\n",
            encoding="utf-8",
        )

        binding = TrainingEvaluationBinding.load(run_dir)

        assert binding.output_dir == run_dir / "evaluation" / "global_step_234"

    def test_eval_command_rejects_a_served_model_from_another_checkpoint(self):
        tmp_path = self._tmp_path()
        monkeypatch = self._monkeypatch()
        run_dir = tmp_path / "rubric-rlcr-20261208-abcdef1" / "runs"
        TrainingRunFixture().write(run_dir)
        monkeypatch.setattr(
            "cygnus.cli.eval_math.OpenAIModelCatalog.list_models",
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

    def test_model_catalog_rejects_a_different_root(self):

        catalog = OpenAIModelCatalog()
        catalog.list_models = lambda base_url, timeout: [
            {"id": "policy", "root": "/checkpoint/other"}
        ]
        with pytest.raises(ValueError, match="not the training checkpoint"):
            catalog.verify_checkpoint(["http://localhost/v1"], "policy", "/checkpoint/final")

    def test_model_catalog_checks_every_replica_and_the_exact_served_name(self):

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

    def test_model_catalog_rejects_a_non_string_root(self):

        catalog = OpenAIModelCatalog()
        catalog.list_models = lambda base_url, timeout: [{"id": "policy", "root": 7}]

        with pytest.raises(ValueError, match="invalid root"):
            catalog.verify_checkpoint(["http://first/v1"], "policy", "/checkpoint/final")

    def test_model_catalog_rejects_a_missing_root(self):

        catalog = OpenAIModelCatalog()
        catalog.list_models = lambda base_url, timeout: [{"id": "policy"}]

        with pytest.raises(ValueError, match="has no root"):
            catalog.verify_checkpoint(["http://first/v1"], "policy", "/checkpoint/final")

    def test_model_catalog_wraps_an_unreachable_endpoint(self):

        def refuse(*args, **kwargs):
            raise urllib.error.URLError(ConnectionRefusedError("connection refused"))

        catalog = generator.OpenAIModelCatalog()
        catalog.list_models = refuse

        with pytest.raises(RuntimeError, match="cannot verify.*http://offline/v1/models"):
            catalog.verify_checkpoint(["http://offline/v1"], "policy", "/checkpoint/final")

    def test_model_catalog_normalizes_existing_local_and_remote_paths(self):
        tmp_path = self._tmp_path()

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

    def test_model_catalog_reads_the_real_models_endpoint(self):
        tmp_path = self._tmp_path()

        checkpoint = tmp_path / "final"
        checkpoint.mkdir()
        endpoint = ModelsEndpoint(checkpoint)
        server = make_server("127.0.0.1", 0, endpoint)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            base_url = f"http://127.0.0.1:{server.server_port}/v1"
            OpenAIModelCatalog().verify_checkpoint([base_url], "policy", checkpoint)
        finally:
            server.shutdown()
            server.server_close()
            thread.join()

        assert endpoint.requests == ["/v1/models"]

    def test_eval_command_rejects_output_that_would_be_ignored(self):
        tmp_path = self._tmp_path()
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
