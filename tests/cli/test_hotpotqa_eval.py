"""HotPotQA-Modified held-out evaluation binding, data, and CLI contract."""

from __future__ import annotations

import unittest
import tempfile
import json
import re
import threading
from wsgiref.simple_server import make_server
from pathlib import Path

import pytest

from cygnus.adapters.datasets import DatasetSpec, EvalExample
from cygnus.adapters.hotpot_qa_data import HotpotQaVerlRow
from cygnus.adapters.hotpotqa_report import (
    HotpotQaArtifactReader,
    HotpotQaHeldOutEvaluator,
    HotpotQaRunIdentityReader,
)
from cygnus.evaluation.criteria import CriterionStatus
from cygnus.cli.eval_hotpotqa import HotpotQaEvalCommand
from cygnus.cli.export_hotpotqa_checkpoint import HotpotQaCheckpointExportCommand
from cygnus.adapters.hotpotqa_checkpoint import (
    HotpotQaCheckpointExporter,
    SubprocessModelMerger,
)
from cygnus.adapters.hotpotqa_evaluation import (

    HotpotQaEvaluationLaunch,
    HotpotQaEvaluationBinding,
    HotpotQaHeldOutContract,
    HotpotQaTestDatasetLoader,
)

TRACED_EVAL = "cygnus/cli/eval_hotpotqa.py"
TRACED_EXPORT = "cygnus/cli/export_hotpotqa_checkpoint.py"
TRACED_CHECKPOINT = "cygnus/adapters/hotpotqa_checkpoint.py"

RUN_NAME = "hotpotqa-full-20261216-abcdef1"


class TestRowFactory:
    """Builds realistic HotPotQA-Modified exported test parquet rows."""

    def rows(self, count: int = 500) -> list[dict[str, object]]:
        rows = []
        for index in range(count):
            source_id = f"source-{index}"
            rows.append(self.row(index, source_id))
        return rows

    def row(
        self,
        index: int,
        source_id: str | None = None,
        question: str | None = None,
        answer: str | None = None,
        split: str = "test",
    ) -> dict[str, object]:
        question_text = question or f"question-{index}?"
        gold = answer or f"answer-{index}"
        example = HotpotQaVerlRow(
            example=type(
                "Example",
                (),
                {
                    "question": question_text,
                    "gold_answer": gold,
                    "source": "hotpot",
                    "source_id": source_id or f"source-{index}",
                    "gold_removed": None,
                    "removed_titles": (),
                },
            )(),
            split=split,
            index=index,
        ).as_row()
        example["extra_info"]["source_id"] = source_id or f"source-{index}"
        return example


class RecordingRowsReader:
    """In-memory parquet reader double recording the path it was asked for."""

    def __init__(self, rows):
        self.rows = list(rows)
        self.paths = []

    def read(self, path: Path):
        self.paths.append(Path(path))
        return list(self.rows)


class FullRunFixture:
    """Builds a minimal full HotPotQA launch layout with a merged checkpoint."""

    @classmethod
    def unmerged(cls, tmp_path: Path):
        fixture = cls(tmp_path)
        fixture.write_fsdp_source()
        fixture.write_tokenizer()
        (fixture.checkpoint / "config.json").write_text(
            '{"model_type": "qwen2", "frozen": true}', encoding="utf-8"
        )
        return fixture

    def __init__(self, tmp_path: Path) -> None:
        self.root = tmp_path / "cygnus" / RUN_NAME
        self.run_root = self.root
        self.runs_dir = self.root / "runs"
        self.ckpt_dir = self.root / "checkpoints"
        self.actor = self.ckpt_dir / "global_step_312" / "actor"
        self.checkpoint = self.actor / "huggingface"
        self.runs_dir.mkdir(parents=True)
        self.actor.mkdir(parents=True)
        self.checkpoint.mkdir(parents=True)
        self.write_launch_env()

    def write_launch_env(self, **overrides: str) -> None:
        values = {
            "EXPERIMENT_MODE": "full",
            "RUN_NAME": RUN_NAME,
            "TOTAL_STEPS": "312",
            "CKPT_DIR": str(self.ckpt_dir),
            "RUN_DIR": str(self.runs_dir),
            "PYTHON_EXECUTABLE": "/usr/bin/python3",
            "VERL_DAS_ROOT": str(self.root / "verl-das"),
        }
        values.update(overrides)
        (self.runs_dir / "launch_env.txt").write_text(
            "".join(f"{key}={value}\n" for key, value in values.items()),
            encoding="utf-8",
        )

    def write_launch_record(
        self,
        *,
        mode: str = "full",
        steps: int = 312,
        run_name: str = RUN_NAME,
        ckpt_dir: Path | None = None,
    ) -> None:
        payload = {
            "schema_version": 1,
            "experiment_mode": mode,
            "run_name": run_name,
            "training": {"total_steps": steps},
            "paths": {
                "run_dir": str(self.runs_dir),
                "ckpt_dir": str(ckpt_dir or self.ckpt_dir),
            },
        }
        (self.runs_dir / "launch_record.json").write_text(
            json.dumps(payload), encoding="utf-8"
        )

    def write_fsdp_source(self) -> None:
        (self.actor / "fsdp_config.json").write_text("{}", encoding="utf-8")
        for rank in range(8):
            (self.actor / f"model_world_size_8_rank_{rank}.pt").write_bytes(b"shard")
            (self.actor / f"optim_world_size_8_rank_{rank}.pt").write_bytes(b"optim")
            (self.actor / f"extra_state_world_size_8_rank_{rank}.pt").write_bytes(
                b"extra"
            )

    def write_tokenizer(self) -> None:
        (self.checkpoint / "tokenizer.json").write_text("{}", encoding="utf-8")
        (self.checkpoint / "tokenizer_config.json").write_text("{}", encoding="utf-8")
        (self.checkpoint / "chat_template.jinja").write_text(
            "{{ messages }}", encoding="utf-8"
        )

    def write_weights(self) -> None:
        (self.checkpoint / "config.json").write_text(
            json.dumps({"model_type": "qwen2"}), encoding="utf-8"
        )
        (self.checkpoint / "model.safetensors.index.json").write_text(
            json.dumps(
                {
                    "weight_map": {
                        "model.embed_tokens.weight": "model-00001-of-00001.safetensors"
                    }
                }
            ),
            encoding="utf-8",
        )
        (self.checkpoint / "model-00001-of-00001.safetensors").write_bytes(
            b"merged-weights"
        )

    def complete_checkpoint(self) -> None:
        self.write_fsdp_source()
        self.write_tokenizer()
        self.write_weights()


class RecordingEvaluatorRun:
    """Captures EvaluationRun inputs without generating examples."""

    def __init__(self):
        self.captured = None
        self.launch_snapshot = None
        self.output_dir = None

    def __call__(
        self,
        run,
        models,
        datasets,
        settings,
        concurrency=1,
        run_metadata=None,
        resume=True,
    ):
        self.captured = {
            "models": models,
            "datasets": datasets,
            "settings": settings,
            "concurrency": concurrency,
            "run_metadata": run_metadata,
            "resume": resume,
        }
        output_dir = run.example_log.path.parent
        self.output_dir = output_dir
        launch = output_dir / "launch.json"
        self.launch_snapshot = json.loads(launch.read_text(encoding="utf-8"))
        return []


class FakeModelMerger:
    """Merges FSDP staging output into fake HF weights without torch."""

    def __init__(self, mode: str = "sharded", fail: bool = False):
        self.mode = mode
        self.fail = fail
        self.calls = []

    def merge(self, actor_dir: Path, target_dir: Path) -> None:
        self.calls.append((Path(actor_dir), Path(target_dir)))
        if self.fail:
            raise RuntimeError("model merger failed")
        target_dir.mkdir(parents=True, exist_ok=True)
        if self.mode == "missing":
            return
        if self.mode == "empty":
            (target_dir / "model.safetensors").write_bytes(b"")
            return
        if self.mode == "bad_index":
            (target_dir / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"w": "missing-shard.safetensors"}}),
                encoding="utf-8",
            )
            return
        if self.mode == "single":
            (target_dir / "model.safetensors").write_bytes(b"merged-single")
        else:
            (target_dir / "model.safetensors.index.json").write_text(
                json.dumps(
                    {
                        "weight_map": {
                            "model.embed_tokens.weight": (
                                "model-00001-of-00002.safetensors"
                            ),
                            "lm_head.weight": ("model-00002-of-00002.safetensors"),
                        }
                    }
                ),
                encoding="utf-8",
            )
            (target_dir / "model-00001-of-00002.safetensors").write_bytes(
                b"merged-shard-1"
            )
            (target_dir / "model-00002-of-00002.safetensors").write_bytes(
                b"merged-shard-2"
            )
        # A real merger writes its own config/tokenizer; the exporter must
        # preserve the frozen checkpoint's config/tokenizer.
        (target_dir / "config.json").write_text('{"from": "merger"}', encoding="utf-8")
        (target_dir / "tokenizer_config.json").write_text(
            '{"from": "merger"}', encoding="utf-8"
        )
        (target_dir / "generation_config.json").write_text(
            '{"from": "merger"}', encoding="utf-8"
        )


class CheckpointWeightInspector:
    """Checks the externally visible exported weight artifact."""

    def has_weights(self, checkpoint: Path) -> bool:
        weights = checkpoint / "model.safetensors"
        return weights.is_file() and weights.stat().st_size > 0


class HeldOutCompletionHandler:
    """OpenAI-compatible stub producing deterministic QA solves and rubric scores."""

    def __call__(self, environ, start_response):
        if environ["REQUEST_METHOD"] == "POST":
            return self.complete(environ, start_response)
        if environ["PATH_INFO"].endswith("/models"):
            body = json.dumps(
                {
                    "data": [
                        {
                            "id": self.server.served_model,
                            "root": str(self.server.checkpoint),
                        }
                    ]
                }
            ).encode("utf-8")
            start_response("200 OK", [("Content-Type", "application/json")])
            return [body]
        start_response("404 Not Found", [])
        return [b""]

    def complete(self, environ, start_response):

        length = int(environ["CONTENT_LENGTH"])
        payload = json.loads(environ["wsgi.input"].read(length))
        with self.server.lock:
            self.server.payloads.append(payload)
        messages = payload["messages"]
        last = messages[-1]["content"]
        question_prompt = messages[1]["content"]
        match = re.search(r"question-(\d+)\?", question_prompt)
        assert match is not None, question_prompt
        index = int(match.group(1))
        finish_reason = "stop"
        if last.startswith("Evaluate the solution"):
            if index in (0, 1):
                content = "no confidence tag here"
            elif index == 2:
                content = "<analysis>qa check</analysis><confidence>0.6</confidence>"
            else:
                content = "<analysis>qa check</analysis><confidence>0.9</confidence>"
        elif last.startswith("Thinking time ended"):
            content = "no number" if index == 0 else "80"
        else:
            if index == 3:
                content = "<think>qa</think><answer>wrong-3</answer>"
            else:
                content = f"<think>qa</think><answer>answer-{index}</answer>"
            if index == 4:
                finish_reason = "length"
        body = json.dumps(
            {
                "choices": [
                    {
                        "message": {"content": content},
                        "finish_reason": finish_reason,
                    }
                ]
            }
        ).encode("utf-8")
        start_response("200 OK", [("Content-Type", "application/json")])
        return [body]


class HeldOutEvalServer:
    """Local policy server double for one end-to-end held-out CLI test."""

    def __init__(self, checkpoint: Path):

        handler = HeldOutCompletionHandler()
        self.server = make_server("127.0.0.1", 0, handler)
        handler.server = self.server
        self.server.checkpoint = checkpoint
        self.server.served_model = "rubric-rlcr"
        self.server.payloads = []
        self.server.lock = threading.Lock()
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    @property
    def base_url(self):
        host, port = self.server.server_address
        return f"http://{host}:{port}/v1"

    @property
    def payloads(self):
        return self.server.payloads

    def clear_payloads(self):
        with self.server.lock:
            self.server.payloads.clear()

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *args):
        self.server.shutdown()
        self.server.server_close()


class TestHotpotqaEval(unittest.TestCase):
    def _tmp_path(self):
        return Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()

    def _monkeypatch(self):
        monkeypatch = pytest.MonkeyPatch()
        self.addCleanup(monkeypatch.undo)
        return monkeypatch

    def test_binding_accepts_runs_dir_or_run_root_and_binds_step_312(self):
        tmp_path = self._tmp_path()
        fixture = FullRunFixture(tmp_path)
        fixture.complete_checkpoint()

        from_runs = HotpotQaEvaluationBinding.load(fixture.runs_dir)
        from_root = HotpotQaEvaluationBinding.load(fixture.run_root)

        assert from_runs.as_dict() == {
            "training_run_name": RUN_NAME,
            "checkpoint_dir": str(fixture.checkpoint.resolve()),
            "checkpoint_step": 312,
        }
        assert from_root.as_dict() == from_runs.as_dict()
        assert from_runs.output_dir == (
            fixture.runs_dir.resolve() / "evaluation" / "global_step_312"
        )

    def test_binding_rejects_a_smoke_run(self):
        tmp_path = self._tmp_path()
        fixture = FullRunFixture(tmp_path)
        fixture.complete_checkpoint()
        fixture.write_launch_env(EXPERIMENT_MODE="smoke", TOTAL_STEPS="4")

        with pytest.raises(ValueError, match="full"):
            HotpotQaEvaluationBinding.load(fixture.runs_dir)

    def test_binding_rejects_wrong_step_run_or_checkpoint_path(self):
        for overrides, pattern in [({'TOTAL_STEPS': '234'}, '312'), ({'RUN_NAME': 'hotpotqa-smoke-1'}, 'run'), ({'RUN_NAME': 'wrong'}, 'run'), ({'CKPT_DIR': ''}, 'checkpoint')]:
            tmp_path = self._tmp_path()
            with self.subTest(overrides=overrides, pattern=pattern):
                fixture = FullRunFixture(tmp_path)
                fixture.complete_checkpoint()
                fixture.write_launch_env(**overrides)

                with pytest.raises(ValueError, match=pattern):
                    HotpotQaEvaluationBinding.load(fixture.runs_dir)

    def test_binding_rejects_checkpoint_root_outside_the_run(self):
        tmp_path = self._tmp_path()
        fixture = FullRunFixture(tmp_path)
        fixture.complete_checkpoint()
        other = tmp_path / "elsewhere" / "checkpoints"
        other.mkdir(parents=True)
        fixture.write_launch_env(CKPT_DIR=str(other))

        with pytest.raises(ValueError, match="checkpoint"):
            HotpotQaEvaluationBinding.load(fixture.runs_dir)

    def test_binding_rejects_a_launch_record_for_another_run(self):
        tmp_path = self._tmp_path()
        fixture = FullRunFixture(tmp_path)
        fixture.complete_checkpoint()
        fixture.write_launch_record(run_name="hotpotqa-full-other")

        with pytest.raises(ValueError, match="launch record"):
            HotpotQaEvaluationBinding.load(fixture.runs_dir)

    def test_binding_rejects_launch_record_step_or_mode_mismatch(self):
        tmp_path = self._tmp_path()
        fixture = FullRunFixture(tmp_path)
        fixture.complete_checkpoint()
        fixture.write_launch_record(mode="smoke")

        with pytest.raises(ValueError, match="launch record"):
            HotpotQaEvaluationBinding.load(fixture.runs_dir)

    def test_binding_rejects_incomplete_exported_checkpoint(self):
        for problem in ['missing_config', 'missing_weights', 'empty_shard', 'bad_index']:
            tmp_path = self._tmp_path()
            with self.subTest(problem=problem):
                fixture = FullRunFixture(tmp_path)
                fixture.complete_checkpoint()
                if problem == "missing_config":
                    (fixture.checkpoint / "config.json").unlink()
                elif problem == "missing_weights":
                    for path in fixture.checkpoint.glob("*.safetensors*"):
                        path.unlink()
                elif problem == "empty_shard":
                    (fixture.checkpoint / "model-00001-of-00001.safetensors").write_bytes(b"")
                else:
                    (fixture.checkpoint / "model.safetensors.index.json").write_text(
                        json.dumps({"weight_map": {"w": "../escape.safetensors"}}),
                        encoding="utf-8",
                    )

                with pytest.raises(ValueError):
                    HotpotQaEvaluationBinding.load(fixture.runs_dir)

    def test_test_loader_returns_500_unique_examples_with_stable_ids(self):
        rows = TestRowFactory().rows()
        reader = RecordingRowsReader(rows)
        parquet = Path("/input1/test.parquet")
        loader = HotpotQaTestDatasetLoader(parquet, reader=reader)

        examples = loader.load(
            HotpotQaHeldOutContract().dataset_spec(),
            limit=None,
        )

        assert reader.paths == [parquet]
        assert len(examples) == 500
        assert all(isinstance(example, EvalExample) for example in examples)
        assert len({example.example_id for example in examples}) == 500
        assert examples[0] == EvalExample(
            example_id="HotPotQA-Modified:0",
            question="question-0?",
            gold_answer="answer-0",
        )
        assert examples[499].example_id == "HotPotQA-Modified:499"
        assert examples[499].question == "question-499?"
        assert examples[499].gold_answer == "answer-499"

    def test_test_loader_rejects_missing_or_extra_rows(self):
        for count in (499, 501):
            loader = HotpotQaTestDatasetLoader(
                Path("test.parquet"),
                reader=RecordingRowsReader(TestRowFactory().rows(count)),
            )
            with pytest.raises(ValueError, match="500"):
                loader.load(HotpotQaHeldOutContract().dataset_spec())

    def test_test_loader_rejects_duplicate_indices_or_questions(self):
        factory = TestRowFactory()
        duplicate_index = factory.rows()
        duplicate_index[499]["extra_info"]["index"] = 0
        duplicate_question = factory.rows()
        duplicate_question[499]["extra_info"]["question"] = duplicate_question[0][
            "extra_info"
        ]["question"]
        for rows in (duplicate_index, duplicate_question):
            loader = HotpotQaTestDatasetLoader(
                Path("test.parquet"), reader=RecordingRowsReader(rows)
            )
            with pytest.raises(ValueError, match="duplicate|unique"):
                loader.load(HotpotQaHeldOutContract().dataset_spec())

    def test_test_loader_rejects_wrong_split_or_invalid_metadata(self):
        rows = TestRowFactory().rows()
        rows[0]["extra_info"]["split"] = "train"
        loader = HotpotQaTestDatasetLoader(
            Path("test.parquet"), reader=RecordingRowsReader(rows)
        )
        with pytest.raises(ValueError, match="test"):
            loader.load(HotpotQaHeldOutContract().dataset_spec())

        malformed = TestRowFactory().rows()
        malformed[0]["reward_model"]["ground_truth"] = ""
        loader = HotpotQaTestDatasetLoader(
            Path("test.parquet"), reader=RecordingRowsReader(malformed)
        )
        with pytest.raises(ValueError):
            loader.load(HotpotQaHeldOutContract().dataset_spec())

    def test_test_loader_rejects_a_limit_that_would_reduce_the_sample_count(self):
        loader = HotpotQaTestDatasetLoader(
            Path("test.parquet"),
            reader=RecordingRowsReader(TestRowFactory().rows()),
        )
        with pytest.raises(ValueError, match="500"):
            loader.load(HotpotQaHeldOutContract().dataset_spec(), limit=10)

    def test_contract_specs_match_the_held_out_auditor_binding(self):
        tmp_path = self._tmp_path()
        contract = HotpotQaHeldOutContract()
        model = contract.model_spec(tmp_path / "model")
        dataset = contract.dataset_spec()
        settings = contract.generation_settings()

        assert model.name == "rubric-rlcr"
        assert model.prompt_name == "gen"
        assert model.confidence_source == "rubric"
        assert model.model_id == str(tmp_path / "model")
        assert dataset.name == "HotPotQA-Modified"
        assert dataset.dataset_id == "mehuldamani/hotpot_qa"
        assert dataset.split == "test"
        assert dataset.question_field == "problem"
        assert dataset.answer_field == "answer"
        assert dataset.correctness == "exact"
        assert dataset.domain == "ood"
        assert dataset.limit is None
        assert settings.temperature == 0.0
        assert settings.max_tokens >= 1536
        assert settings.confidence_max_tokens == 20
        assert settings.rubric_max_tokens == 512
        assert settings.rubric_reask_max_tokens == 20
        assert settings.max_model_len >= 12288
        assert isinstance(settings.seed, int) and not isinstance(settings.seed, bool)

    def test_eval_command_verifies_served_checkpoint_and_records_full_protocol(self):
        tmp_path = self._tmp_path()
        monkeypatch = self._monkeypatch()
        fixture = FullRunFixture(tmp_path)
        fixture.complete_checkpoint()
        fixture.write_launch_record()
        rows = TestRowFactory().rows()
        reader = RecordingRowsReader(rows)
        verifications = []
        evaluator_run = RecordingEvaluatorRun()

        def verify(self, urls, served_model, checkpoint):
            verifications.append((tuple(urls), served_model, Path(checkpoint)))

        monkeypatch.setattr(
            "cygnus.cli.eval_hotpotqa.OpenAIModelCatalog.verify_checkpoint", verify
        )
        monkeypatch.setattr(
            "cygnus.cli.eval_hotpotqa.EvaluationRun.run",
            lambda run, *args, **kwargs: evaluator_run(run, *args, **kwargs),
        )

        exit_code = HotpotQaEvalCommand(reader=reader).run(
            [
                str(fixture.run_root),
                "--base-url",
                "http://127.0.0.1:8000/v1, http://127.0.0.1:8001/v1",
                "--served-model",
                "rubric-rlcr",
                "--concurrency",
                "32",
                "--test-parquet",
                str(tmp_path / "test.parquet"),
            ]
        )

        assert exit_code == 0
        assert verifications == [
            (
                (
                    "http://127.0.0.1:8000/v1",
                    "http://127.0.0.1:8001/v1",
                ),
                "rubric-rlcr",
                fixture.checkpoint.resolve(),
            )
        ]
        captured = evaluator_run.captured
        assert captured is not None
        model = captured["models"][0]
        dataset = captured["datasets"][0]
        settings = captured["settings"]
        assert model.name == "rubric-rlcr"
        assert model.model_id == str(fixture.checkpoint.resolve())
        assert model.prompt_name == "gen"
        assert model.confidence_source == "rubric"
        assert dataset.name == "HotPotQA-Modified"
        assert dataset.split == "test"
        assert dataset.correctness == "exact"
        assert dataset.limit is None
        assert settings.temperature == 0.0
        assert settings.max_tokens >= 1536
        assert settings.confidence_max_tokens == 20
        assert settings.rubric_max_tokens == 512
        assert settings.rubric_reask_max_tokens == 20
        assert settings.max_model_len >= 12288
        assert isinstance(settings.seed, int)
        assert captured["concurrency"] == 32
        assert captured["resume"] is True
        metadata = captured["run_metadata"]
        assert metadata["training_run_name"] == RUN_NAME
        assert metadata["checkpoint_step"] == 312
        assert metadata["checkpoint_dir"] == str(fixture.checkpoint.resolve())
        assert metadata["concurrency"] == 32
        assert metadata["resume"] is True
        assert metadata["max_model_len"] == settings.max_model_len
        assert evaluator_run.output_dir == (
            fixture.runs_dir.resolve() / "evaluation" / "global_step_312"
        )
        assert evaluator_run.launch_snapshot["training_run_name"] == RUN_NAME
        assert evaluator_run.launch_snapshot["checkpoint_step"] == 312
        assert evaluator_run.launch_snapshot["checkpoint_dir"] == str(
            fixture.checkpoint.resolve()
        )
        assert evaluator_run.launch_snapshot["max_model_len"] == settings.max_model_len

    def test_eval_command_refuses_to_run_when_served_model_root_differs(self):
        tmp_path = self._tmp_path()
        monkeypatch = self._monkeypatch()
        fixture = FullRunFixture(tmp_path)
        fixture.complete_checkpoint()
        called = False

        def verify(self, urls, served_model, checkpoint):
            raise ValueError("served model uses a different root")

        def unexpected_run(self, *args, **kwargs):
            nonlocal called
            called = True

        monkeypatch.setattr(
            "cygnus.cli.eval_hotpotqa.OpenAIModelCatalog.verify_checkpoint", verify
        )
        monkeypatch.setattr("cygnus.cli.eval_hotpotqa.EvaluationRun.run", unexpected_run)

        with pytest.raises(SystemExit, match="different root"):
            HotpotQaEvalCommand(reader=RecordingRowsReader(TestRowFactory().rows())).run(
                [str(fixture.runs_dir), "--served-model", "rubric-rlcr"]
            )

        assert called is False

    def test_eval_command_rejects_a_smoke_run_before_verifying_served_model(self):
        tmp_path = self._tmp_path()
        monkeypatch = self._monkeypatch()
        fixture = FullRunFixture(tmp_path)
        fixture.complete_checkpoint()
        fixture.write_launch_env(EXPERIMENT_MODE="smoke", TOTAL_STEPS="4")
        verified = False

        def verify(self, *args, **kwargs):
            nonlocal verified
            verified = True

        monkeypatch.setattr(
            "cygnus.cli.eval_hotpotqa.OpenAIModelCatalog.verify_checkpoint", verify
        )

        with pytest.raises(SystemExit, match="full"):
            HotpotQaEvalCommand(reader=RecordingRowsReader(TestRowFactory().rows())).run(
                [str(fixture.runs_dir)]
            )

        assert verified is False

    def test_eval_launch_journal_rejects_a_different_checkpoint_and_output(self):
        tmp_path = self._tmp_path()
        fixture = FullRunFixture(tmp_path)
        fixture.complete_checkpoint()
        binding = HotpotQaEvaluationBinding.load(fixture.runs_dir)
        launch = HotpotQaEvaluationLaunch(binding)
        launch.write_journal(["cygnus", "eval", "hotpotqa"], 12288)
        launch.write_journal(["cygnus", "eval", "hotpotqa"], 12288)

        with pytest.raises(ValueError, match="output directory"):
            launch.binding.validate_launch(tmp_path / "other")

        journal_path = binding.output_dir / "launch.json"
        journal = json.loads(journal_path.read_text(encoding="utf-8"))
        journal["checkpoint_step"] = 234
        journal_path.write_text(json.dumps(journal), encoding="utf-8")
        with pytest.raises(ValueError, match="different checkpoint"):
            launch.write_journal(["cygnus", "eval", "hotpotqa"], 12288)

    def test_exporter_merges_staged_weights_and_preserves_config_and_tokenizer(self):
        tmp_path = self._tmp_path()
        fixture = FullRunFixture.unmerged(tmp_path)
        original_config = (fixture.checkpoint / "config.json").read_text(encoding="utf-8")
        original_tokenizer = (fixture.checkpoint / "tokenizer_config.json").read_text(
            encoding="utf-8"
        )
        merger = FakeModelMerger()

        target = HotpotQaCheckpointExporter(runner=merger).export(fixture.runs_dir)

        assert target == fixture.checkpoint.resolve()
        assert len(merger.calls) == 1
        actor_dir, staging_dir = merger.calls[0]
        assert actor_dir == fixture.actor
        assert staging_dir.parent == fixture.actor
        assert staging_dir != fixture.checkpoint
        assert not staging_dir.exists()
        assert (fixture.checkpoint / "config.json").read_text(
            encoding="utf-8"
        ) == original_config
        assert (fixture.checkpoint / "tokenizer_config.json").read_text(
            encoding="utf-8"
        ) == original_tokenizer
        assert (fixture.checkpoint / "generation_config.json").is_file()
        assert (
            fixture.checkpoint / "model-00001-of-00002.safetensors"
        ).read_bytes() == b"merged-shard-1"
        assert (
            fixture.checkpoint / "model-00002-of-00002.safetensors"
        ).read_bytes() == b"merged-shard-2"
        binding = HotpotQaEvaluationBinding.load(fixture.run_root)
        assert binding.checkpoint_dir == fixture.checkpoint.resolve()

    def test_exporter_is_idempotent_unless_forced(self):
        tmp_path = self._tmp_path()
        fixture = FullRunFixture.unmerged(tmp_path)
        merger = FakeModelMerger(mode="single")
        exporter = HotpotQaCheckpointExporter(runner=merger)

        exporter.export(fixture.runs_dir)
        exporter.export(fixture.runs_dir)
        exporter.export(fixture.runs_dir, force=True)

        assert len(merger.calls) == 2

    def test_exporter_rejects_incomplete_merged_output_without_installing_it(self):
        for mode in ['missing', 'empty', 'bad_index']:
            tmp_path = self._tmp_path()
            with self.subTest(mode=mode):
                fixture = FullRunFixture.unmerged(tmp_path)
                merger = FakeModelMerger(mode=mode)
                exporter = HotpotQaCheckpointExporter(runner=merger)

                with pytest.raises(ValueError):
                    exporter.export(fixture.runs_dir)

                assert not (fixture.checkpoint / "model.safetensors").exists()
                assert not (fixture.checkpoint / "model.safetensors.index.json").exists()
                assert (fixture.checkpoint / "config.json").read_text(
                    encoding="utf-8"
                ) == '{"model_type": "qwen2", "frozen": true}'

    def test_exporter_propagates_merger_failure_without_installing_weights(self):
        tmp_path = self._tmp_path()
        fixture = FullRunFixture.unmerged(tmp_path)
        merger = FakeModelMerger(fail=True)

        with pytest.raises(RuntimeError, match="model merger failed"):
            HotpotQaCheckpointExporter(runner=merger).export(fixture.runs_dir)

        assert not list(fixture.checkpoint.glob("*.safetensors*"))

    def test_exporter_validates_fsdp_source_before_running_the_merger(self):
        tmp_path = self._tmp_path()
        fixture = FullRunFixture.unmerged(tmp_path)
        (fixture.actor / "model_world_size_8_rank_7.pt").unlink()
        merger = FakeModelMerger()

        with pytest.raises(ValueError, match="FSDP|shard"):
            HotpotQaCheckpointExporter(runner=merger).export(fixture.runs_dir)

        assert merger.calls == []

    def test_exporter_verify_only_uses_the_bound_checkpoint_validator(self):
        tmp_path = self._tmp_path()
        fixture = FullRunFixture.unmerged(tmp_path)
        merger = FakeModelMerger(mode="single")
        exporter = HotpotQaCheckpointExporter(runner=merger)
        with pytest.raises(ValueError):
            exporter.verify(fixture.runs_dir)

        exporter.export(fixture.runs_dir)
        assert exporter.verify(fixture.runs_dir) == fixture.checkpoint.resolve()
        assert len(merger.calls) == 1

    def test_export_cli_merges_or_verifies_and_reports_errors(self):
        tmp_path = self._tmp_path()
        fixture = FullRunFixture.unmerged(tmp_path)
        merger = FakeModelMerger(mode="single")
        command = HotpotQaCheckpointExportCommand(runner=merger)

        with pytest.raises(SystemExit, match="exported checkpoint|weights"):
            command.run([str(fixture.runs_dir), "--verify-only"])

        assert command.run([str(fixture.run_root)]) == 0
        assert CheckpointWeightInspector().has_weights(fixture.checkpoint)
        assert command.run([str(fixture.runs_dir), "--verify-only"]) == 0
        assert len(merger.calls) == 1

    def test_subprocess_merger_builds_the_fsdp_merge_command_and_pythonpath(self):
        merger = SubprocessModelMerger(
            python_executable="/usr/bin/python3",
            environment={"VERL_DAS_ROOT": "/opt/verl-das"},
        )

        command = merger.command(Path("/tmp/actor"), Path("/tmp/target"))

        assert command == [
            "/usr/bin/python3",
            "-m",
            "verl.model_merger",
            "merge",
            "--backend",
            "fsdp",
            "--local_dir",
            "/tmp/actor",
            "--target_dir",
            "/tmp/target",
        ]
        environment = merger.build_environment()
        pythonpath = environment["PYTHONPATH"].split(":")
        assert "/opt/verl-das/third_party/verl" in pythonpath

    def test_held_out_cli_writes_summary_that_the_report_auditor_accepts(self):
        tmp_path = self._tmp_path()
        fixture = FullRunFixture(tmp_path)
        fixture.complete_checkpoint()
        fixture.write_launch_record()
        (fixture.runs_dir / "exit_code").write_text("0\n", encoding="utf-8")
        rows = TestRowFactory().rows()
        reader = RecordingRowsReader(rows)

        with HeldOutEvalServer(fixture.checkpoint.resolve()) as server:
            exit_code = HotpotQaEvalCommand(reader=reader).run(
                [
                    str(fixture.runs_dir),
                    "--base-url",
                    server.base_url,
                    "--served-model",
                    "rubric-rlcr",
                    "--concurrency",
                    "4",
                    "--test-parquet",
                    str(tmp_path / "heldout-test.parquet"),
                ]
            )
            assert exit_code == 0
            payloads = list(server.payloads)

            output_dir = fixture.runs_dir / "evaluation" / "global_step_312"
            summary = json.loads((output_dir / "summary.json").read_text(encoding="utf-8"))
            generations = [
                json.loads(line)
                for line in (output_dir / "generations.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
                if line.strip()
            ]

            assert len(generations) == 500
            assert len({record["example_id"] for record in generations}) == 500
            metadata = summary["metadata"]
            assert metadata["training_run_name"] == RUN_NAME
            assert metadata["checkpoint_step"] == 312
            assert metadata["checkpoint_dir"] == str(fixture.checkpoint.resolve())
            assert metadata["models"] == [
                {
                    "name": "rubric-rlcr",
                    "model_id": str(fixture.checkpoint.resolve()),
                    "prompt_name": "gen",
                    "confidence_source": "rubric",
                }
            ]
            assert metadata["datasets"] == [
                {
                    "name": "HotPotQA-Modified",
                    "dataset_id": "mehuldamani/hotpot_qa",
                    "split": "test",
                    "question_field": "problem",
                    "answer_field": "answer",
                    "config_name": None,
                    "mapper": "plain",
                    "correctness": "exact",
                    "domain": "ood",
                    "shuffle_seed": None,
                    "local_path": None,
                    "limit": None,
                }
            ]
            assert metadata["generation"] == {
                "temperature": 0.0,
                "max_tokens": 4096,
                "confidence_max_tokens": 20,
                "rubric_max_tokens": 512,
                "rubric_reask_max_tokens": 20,
                "answer_max_tokens": 50,
                "seed": 42,
                "max_model_len": 12288,
            }
            assert metadata["concurrency"] == 4
            assert metadata["resume"] is True
            assert summary["results"][0]["model"] == "rubric-rlcr"
            assert summary["results"][0]["dataset"] == "HotPotQA-Modified"
            assert summary["results"][0]["n"] == 500
            assert summary["results"][0]["accuracy"] == pytest.approx(499 / 500)
            assert summary["results"][0]["parse_failures"] == 1
            assert summary["results"][0]["reask_count"] == 2
            assert summary["results"][0]["judge_parse_failures"] == 0

            by_index = {
                int(record["example_id"].split(":")[1]): record for record in generations
            }
            assert by_index[0]["parse_status"] == "failed"
            assert by_index[0]["confidence"] is None
            assert by_index[0]["reask_response"] == "no number"
            assert by_index[1]["parse_status"] == "reasked_success"
            assert by_index[1]["confidence"] == pytest.approx(0.8)
            assert by_index[1]["reask_response"] == "80"
            assert by_index[2]["parse_status"] == "success"
            assert by_index[2]["confidence"] == pytest.approx(0.6)
            assert by_index[2]["reask_response"] is None
            assert by_index[3]["outcome"] == 0
            assert by_index[3]["candidate_answer"] == "wrong-3"
            assert by_index[4]["finish_reason"] == "length"
            assert by_index[4]["truncated"] is True
            assert by_index[499]["finish_reason"] == "stop"
            assert by_index[499]["truncated"] is False
            assert all(record["outcome"] == 1 for i, record in by_index.items() if i != 3)

            scoring_requests = [
                payload
                for payload in payloads
                if payload["messages"][-1]["content"].startswith("Evaluate the solution")
            ]
            assert scoring_requests
            qa_prompt = scoring_requests[0]["messages"][-1]["content"]
            assert "supporting information or evidence does not entail it" in qa_prompt
            assert "arithmetic, signs, units" not in qa_prompt
            assert all(payload["temperature"] == 0.0 for payload in payloads)
            assert any(payload.get("max_tokens") == 512 for payload in scoring_requests)

            auditor_reader = HotpotQaArtifactReader(fixture.runs_dir)
            identity = HotpotQaRunIdentityReader().read(auditor_reader)
            section = HotpotQaHeldOutEvaluator().evaluate(auditor_reader, identity)
            assert section.result.status is CriterionStatus.PASS, section.result.evidence
            assert section.details["counts"]["parse_failures"] == 1
            assert section.details["counts"]["reask_count"] == 2
            assert section.details["counts"]["truncated_examples"] == 1
            assert section.details["counts"]["missing_examples"] == 0
            assert section.details["recomputed"]["n"] == 500

            server.clear_payloads()
            last_record_path = output_dir / "generations.jsonl"
            lines = last_record_path.read_text(encoding="utf-8").splitlines()
            last_record_path.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")
            assert (
                HotpotQaEvalCommand(reader=reader).run(
                    [
                        "--run-dir",
                        str(fixture.run_root),
                        "--base-url",
                        server.base_url,
                        "--served-model",
                        "rubric-rlcr",
                        "--concurrency",
                        "2",
                        "--test-parquet",
                        str(tmp_path / "heldout-test.parquet"),
                    ]
                )
                == 0
            )
            assert len(server.payloads) == 2
            resumed_generations = [
                json.loads(line)
                for line in last_record_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            assert len(resumed_generations) == 500
            assert len({record["example_id"] for record in resumed_generations}) == 500
            resumed_section = HotpotQaHeldOutEvaluator().evaluate(
                auditor_reader,
                HotpotQaRunIdentityReader().read(auditor_reader),
            )
            assert resumed_section.result.status is CriterionStatus.PASS

    def test_exporter_rejects_invalid_fsdp_config_before_running_the_merger(self):
        tmp_path = self._tmp_path()
        fixture = FullRunFixture.unmerged(tmp_path)
        (fixture.actor / "fsdp_config.json").write_text(
            '{"world_size": "eight"}', encoding="utf-8"
        )
        merger = FakeModelMerger()

        with pytest.raises(ValueError, match="fsdp_config|world_size"):
            HotpotQaCheckpointExporter(runner=merger).export(fixture.runs_dir)

        assert merger.calls == []

    def test_eval_cli_dry_run_binds_checkpoint_and_served_model_without_generation(self):
        tmp_path = self._tmp_path()
        fixture = FullRunFixture(tmp_path)
        fixture.complete_checkpoint()
        fixture.write_launch_record()
        with HeldOutEvalServer(fixture.checkpoint.resolve()) as server:
            exit_code = HotpotQaEvalCommand().run(
                [
                    str(fixture.runs_dir),
                    "--base-url", server.base_url,
                    "--served-model", "rubric-rlcr",
                    "--dry-run",
                ]
            )

        assert exit_code == 0
        assert not (fixture.runs_dir / "evaluation").exists()
