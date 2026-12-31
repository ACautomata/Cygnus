"""Paired CLI seam.

Traced production paths: cygnus/cli/eval_paired_confidence.py and
cygnus/adapters/saved_solve_pairing.py.
"""

import json
from pathlib import Path

import pytest

from cygnus.adapters.datasets import DatasetSpec, EvalExample
from cygnus.adapters.generator import GenerationResponse
from cygnus.adapters.eval import EvaluationConfigLoader
from cygnus.adapters.judge import JudgeCatalog
from cygnus.reward.reflective import ReflectiveRubric
from cygnus.cli.eval_paired_confidence import PairedConfidenceEvalCommand
from tests.adapters.fakes import StaticDatasetLoader
from tests.adapters.test_paired_eval import PairedEvaluationFixture
from tests.adapters.test_paired_eval import (
    AnswerJudge,
    ScriptedResponseGenerator,
)
import unittest
import tempfile

ROOT = Path(__file__).resolve().parents[2]
DATASET = DatasetSpec(
    name="MATH-500",
    dataset_id="HuggingFaceH4/MATH-500",
    correctness="math",
    domain="id",
)
EXAMPLES = [
    EvalExample(
        example_id="MATH-500:0",
        question="What is 3 + 4?",
        gold_answer="7",
    )
]
SCRIPT = [
    "Let me add. 3 + 4 = 7. <answer>7</answer>",
    PairedEvaluationFixture().scoring_response(0.8),
    "I checked the addition. <confidence>0.6</confidence>",
]


class CliHarness:
    """Builds the CLI command with deterministic collaborators."""

    def __init__(self, tmp_path: Path):
        self.tmp_path = tmp_path
        self.config_path = tmp_path / "eval.json"
        self.config_path.write_text(
            json.dumps(
                {
                    "output_dir": str(tmp_path / "runs"),
                    "generation": {
                        "temperature": 0.0,
                        "seed": 42,
                        "rubric_max_tokens": 2048,
                    },
                    "datasets": [
                        {
                            "name": DATASET.name,
                            "dataset_id": DATASET.dataset_id,
                            "correctness": "math",
                            "domain": "id",
                        }
                    ],
                    "models": [
                        {
                            "name": "rubric-rlcr-st",
                            "model_id": "org/checkpoint-234",
                            "prompt_name": "gen",
                            "confidence_source": "rubric",
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        self.generator = ScriptedResponseGenerator(list(SCRIPT))
        self.loader = StaticDatasetLoader({DATASET.name: EXAMPLES})

    def command(self):
        return PairedConfidenceEvalCommand(
            environment={},
            generator_factory=lambda urls, served, timeout: self.generator,
            judge_catalog_factory=lambda config, args, needs: JudgeCatalog(
                math_judge=AnswerJudge(),
                exact_judge=AnswerJudge(),
            ),
            dataset_loader=self.loader,
        )

    def run(self, *extra):
        return self.command().run(
            [
                "--config",
                str(self.config_path),
                "--model",
                "rubric-rlcr-st",
                "--output",
                str(self.tmp_path / "paired"),
                *extra,
            ]
        )


class ServedCheckpoint:
    """Records the served-name to checkpoint-root verification."""

    def __init__(self, models=None):
        self.calls = []
        self.models = models

    def verify_checkpoint(self, urls, served_model, checkpoint, timeout_seconds):
        self.calls.append((tuple(urls), served_model, checkpoint))
        if self.models is not None:
            for base_url in urls:
                assert self.list_models(base_url, timeout_seconds) == [
                    {"id": served_model, "root": checkpoint}
                ]

    def list_models(self, base_url, timeout_seconds):
        if self.models is None:
            return []
        return self.models(base_url, timeout_seconds)


class SavedTrainingSmokeFixture:
    """Builds real-shaped saved rollout smoke inputs."""

    def material(self, tmp_path):
        """Write two real-shaped solves; the CLI must select exactly one."""
        rows = []
        for key in ("rollout-6", "rollout-7"):
            rows.append(
                {
                    "key": key,
                    "segment_type": "solve",
                    "question": "What is 3 + 4?",
                    "gold_answer": "7",
                    "outcome": 1,
                    "response_text": f"Training sampled solve {key}. <answer>7</answer>",
                    "response_token_ids": [1, 2, 3],
                    "response_mask": [1, 1, 1],
                    "generation_steps": {
                        "global_steps": 1,
                        "min_global_steps": 0,
                        "max_global_steps": 0,
                    },
                    "truncated": False,
                    "training_provenance": {
                        "temperature": 0.7,
                        "top_p": 1.0,
                        "seed": 43,
                        "max_response_tokens": 4096,
                        "source_model_path": "org/checkpoint-234",
                        "source_revision": "abc123",
                    },
                }
            )
        rows.append({"key": "scoring-6", "segment_type": "scoring"})
        material = tmp_path / "actor-batch.jsonl"
        material.write_text(
            "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
        )
        return material


    def launch(self, tmp_path, model_id="org/checkpoint-234"):
        """Write the frozen launch and rendered recipe used by an ST pilot."""
        provenance = tmp_path / "launch_env.txt"
        provenance.write_text(
            "RUN_NAME=pilot\n"
            "RUN_SHA=abc123\n"
            f"MODEL_PATH={model_id}\n"
            "SCORING_ARM=rubric-rlcr-st\n"
            "ST_PILOT=1\n"
            "ST_GRADIENT_PILOT=1\n"
            "SEGMENT_LOSS_MODE=joint_token_mean\n"
            "TOTAL_STEPS=1\n"
            "TRAIN_BATCH=1\n"
            "ROLLOUT_N=8\n"
            "MAX_RESPONSE_LEN=4096\n"
            "RESUME_MODE=disable\n",
            encoding="utf-8",
        )
        (tmp_path / "recipe_overrides.txt").write_text(
            "actor_rollout_ref.rollout.temperature=0.7\n"
            "actor_rollout_ref.rollout.seed=43\n"
            "actor_rollout_ref.rollout.n=32\n"
            "data.max_response_length=4096\n",
            encoding="utf-8",
        )
        return provenance


    def arguments(self, harness, material, provenance, key="rollout-6"):
        served = ServedCheckpoint()
        command = PairedConfidenceEvalCommand(
            environment={},
            generator_factory=lambda urls, served_name, timeout: harness.generator,
            judge_catalog_factory=lambda config, args, needs: JudgeCatalog(
                math_judge=AnswerJudge(), exact_judge=AnswerJudge()
            ),
            dataset_loader=harness.loader,
            model_catalog=served,
        )
        arguments = [
            "--config",
            str(harness.config_path),
            "--model",
            "rubric-rlcr-st",
            "--output",
            str(harness.tmp_path / "paired"),
            "--saved-training-solve",
            str(material),
            "--saved-training-provenance",
            str(provenance),
            "--saved-solve-key",
            key,
        ]
        return command, arguments, served


class TestEvalPairedConfidenceCli(unittest.TestCase):
    def _make_tmp_path(self):
        tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(tmp_dir.cleanup)
        return Path(tmp_dir.name)

    def test_default_paired_config_uses_2048_and_records_parse_failures(self):
        tmp_path = self._make_tmp_path()
        harness = CliHarness(tmp_path)
        generator = ScriptedResponseGenerator(
            [
                GenerationResponse(
                    text="3 + 4 = 7. <answer>7</answer>", finish_reason="stop"
                ),
                GenerationResponse(
                    text="<analysis>\n1. Restarting analysis with 7",
                    finish_reason="length",
                ),
                GenerationResponse(
                    text="1. Analysis restart 72", finish_reason="stop"
                ),
            ]
        )
        command = PairedConfidenceEvalCommand(
            environment={},
            generator_factory=lambda urls, served, timeout: generator,
            judge_catalog_factory=lambda config, args, needs: JudgeCatalog(
                math_judge=AnswerJudge(),
                exact_judge=AnswerJudge(),
            ),
            dataset_loader=harness.loader,
        )
        output_dir = tmp_path / "default-config-paired"

        code = command.run(
            [
                "--model",
                "rubric-rlcr-st",
                "--datasets",
                "MATH-500",
                "--output",
                str(output_dir),
                "--limit",
                "1",
            ]
        )

        assert code == 0
        assert len(generator.requests) == 3
        assert [req.max_tokens for req in generator.requests] == [4096, 2048, 2048]
        confidences = [
            json.loads(line)
            for line in (output_dir / "confidence_records.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ]
        assert len(confidences) == 2
        for row in confidences:
            assert row["parse_status"] == "failed"
            assert row["confidence"] is None
            assert row["parse_failure"] is not None
            assert row["max_tokens"] == 2048
        summary = json.loads(
            (output_dir / "summary.json").read_text(encoding="utf-8")
        )
        assert summary["metadata"]["generation"]["rubric_max_tokens"] == 2048

    def test_cli_writes_both_paths_artifacts_and_the_summary(self):
        tmp_path = self._make_tmp_path()
        harness = CliHarness(tmp_path)

        code = harness.run()

        assert code == 0
        output = tmp_path / "paired"
        solves = [
            json.loads(line)
            for line in (output / "solve_segments.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ]
        confidences = [
            json.loads(line)
            for line in (output / "confidence_records.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ]
        assert len(solves) == 1
        assert [record["request_path"] for record in confidences] == [
            "training_prompt",
            "user_followup",
        ]
        summary = json.loads(
            (output / "summary.json").read_text(encoding="utf-8")
        )
        provenance = {
            entry["request_path"]: entry
            for entry in summary["metadata"]["request_path_provenance"]
        }
        assert provenance["training_prompt"]["rubric_version"] == (
            ReflectiveRubric.VERSION
        )
        assert provenance["user_followup"]["rubric_version"] is None
        assert summary["pairing"]["complete_pairs"] == 1
        assert summary["metadata"]["concurrency"] == 1
        assert len(harness.generator.requests) == 3

    def test_cli_defaults_to_the_rubric_rlcr_st_paired_config(self):
        tmp_path = self._make_tmp_path()
        parser = PairedConfidenceEvalCommand(environment={}).build_parser()

        args = parser.parse_args(["--model", "rubric-rlcr-st"])

        assert args.config == "configs/eval/rubric-rlcr-st-paired.json"

    def test_paired_config_declares_the_rubric_rlcr_st_model_and_concurrency(self):
        config = EvaluationConfigLoader().load(
            ROOT / "configs" / "eval" / "rubric-rlcr-st-paired.json"
        )

        assert [
            (model.name, model.prompt_name, model.confidence_source)
            for model in config.models
        ] == [("rubric-rlcr-st", "gen", "rubric")]
        assert config.concurrency == 32
        assert config.generation.temperature == 0.0
        assert config.generation.seed == 42
        assert {dataset.domain for dataset in config.datasets} == {"id", "ood"}
        assert len(config.datasets) == 8

    def test_cli_rejects_an_unknown_model_with_a_clear_error(self):
        tmp_path = self._make_tmp_path()
        harness = CliHarness(tmp_path)

        code = harness.command().run(
            [
                "--config",
                str(harness.config_path),
                "--model",
                "missing-model",
            ]
        )

        assert code == 2

    def test_cli_reports_a_missing_config_file(self):
        tmp_path = self._make_tmp_path()
        harness = CliHarness(tmp_path)

        code = harness.command().run(
            [
                "--config",
                str(tmp_path / "missing.json"),
                "--model",
                "rubric-rlcr-st",
            ]
        )

        assert code == 2

    def test_cli_reuses_one_selected_training_solve_for_both_paths(self):
        tmp_path = self._make_tmp_path()
        harness = CliHarness(tmp_path)
        harness.generator.responses = [
            PairedEvaluationFixture().scoring_response(0.8),
            "I checked the addition. <confidence>0.6</confidence>",
        ]
        material = SavedTrainingSmokeFixture().material(tmp_path)
        provenance = SavedTrainingSmokeFixture().launch(tmp_path)
        command, arguments, served = SavedTrainingSmokeFixture().arguments(
            harness, material, provenance
        )
        command.model_catalog.models = lambda base_url, timeout: [
            {"id": "org/checkpoint-234", "root": "org/checkpoint-234"}
        ]

        code = command.run(arguments)

        assert code == 0
        assert served.calls == [
            (("http://127.0.0.1:8000/v1",), "org/checkpoint-234", "org/checkpoint-234")
        ]
        assert len(harness.generator.requests) == 2
        assert all(request.temperature == 0.0 for request in harness.generator.requests)
        assert all(request.max_tokens == 2048 for request in harness.generator.requests)
        output = tmp_path / "paired"
        solves = [
            json.loads(line)
            for line in (output / "solve_segments.jsonl")
            .read_text(encoding="utf-8").splitlines()
        ]
        assert len(solves) == 1
        assert solves[0]["temperature"] == 0.7
        assert solves[0]["seed"] == 43
        assert solves[0]["solve_segment"].startswith("Training sampled solve rollout-6")
        assert solves[0]["saved_training_provenance"]["rollout_key"] == "rollout-6"
        assert solves[0]["saved_training_provenance"]["source_run_name"] == "pilot"
        confidences = [
            json.loads(line)
            for line in (output / "confidence_records.jsonl")
            .read_text(encoding="utf-8").splitlines()
        ]
        audits = [
            json.loads(line)
            for line in (output / "request_audit.jsonl")
            .read_text(encoding="utf-8").splitlines()
        ]
        assert len(confidences) == len(audits) == 2
        for record, audit in zip(confidences, audits, strict=True):
            assert record["request_path"] == audit["request_path"]
            assert record["response"] == audit["response"]
            assert record["parse_status"] == audit["parse_status"]
            assert record["parse_failure"] == audit["parse_failure"]
            assert record["truncated"] == audit["truncated"]
            assert audit["saved_solve_rollout_key"] == "rollout-6"
        summary = json.loads((output / "summary.json").read_text())
        assert summary["pairing"]["complete_pairs"] == 1
        assert summary["metadata"]["saved_training_solve"]["source_path"] == str(material)
        assert summary["metadata"]["saved_training_solve"]["selected_rollout_key"] == "rollout-6"
        assert summary["metadata"]["checkpoint_verified"] is False
        assert summary["metadata"]["served_models"] == [
            {
                "base_url": "http://127.0.0.1:8000/v1",
                "models": [{"id": "org/checkpoint-234", "root": "org/checkpoint-234"}],
            }
        ]

    def test_saved_training_smoke_rejects_an_ambiguous_solve_set(self):
        tmp_path = self._make_tmp_path()
        harness = CliHarness(tmp_path)
        material = SavedTrainingSmokeFixture().material(tmp_path)
        provenance = SavedTrainingSmokeFixture().launch(tmp_path)
        command, arguments, _ = SavedTrainingSmokeFixture().arguments(harness, material, provenance)
        arguments = arguments[:-2]

        with pytest.raises(SystemExit) as result:
            command.run(arguments)
        assert result.value.code == 2
        assert not harness.generator.requests

    def test_saved_training_smoke_rejects_a_different_checkpoint(self):
        tmp_path = self._make_tmp_path()
        harness = CliHarness(tmp_path)
        material = SavedTrainingSmokeFixture().material(tmp_path)
        provenance = SavedTrainingSmokeFixture().launch(tmp_path, model_id="org/checkpoint-999")
        command, arguments, served = SavedTrainingSmokeFixture().arguments(harness, material, provenance)

        assert command.run(arguments) == 2
        assert not served.calls
        assert not harness.generator.requests

    def test_saved_training_smoke_rejects_a_missing_frozen_recipe(self):
        tmp_path = self._make_tmp_path()
        harness = CliHarness(tmp_path)
        material = SavedTrainingSmokeFixture().material(tmp_path)
        provenance = SavedTrainingSmokeFixture().launch(tmp_path)
        (tmp_path / "recipe_overrides.txt").unlink()
        command, arguments, served = SavedTrainingSmokeFixture().arguments(harness, material, provenance)

        assert command.run(arguments) == 2
        assert served.calls
        assert not harness.generator.requests

    def test_saved_training_smoke_rejects_an_unknown_rollout_key(self):
        tmp_path = self._make_tmp_path()
        harness = CliHarness(tmp_path)
        material = SavedTrainingSmokeFixture().material(tmp_path)
        provenance = SavedTrainingSmokeFixture().launch(tmp_path)
        command, arguments, _ = SavedTrainingSmokeFixture().arguments(
            harness, material, provenance, key="missing-rollout"
        )

        assert command.run(arguments) == 2
        assert not harness.generator.requests
