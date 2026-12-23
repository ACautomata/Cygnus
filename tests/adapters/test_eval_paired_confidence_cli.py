"""Tests for the paired confidence evaluation CLI composition root."""

import json
from pathlib import Path

import pytest

from cygnus.adapters.datasets import DatasetSpec, EvalExample
from cygnus.adapters.eval import EvaluationConfigLoader
from cygnus.adapters.judge import JudgeCatalog
from cygnus.reward.reflective import ReflectiveRubric
from scripts.eval_paired_confidence import PairedConfidenceEvalCommand
from tests.adapters.fakes import StaticDatasetLoader
from tests.adapters.test_paired_eval import PairedEvaluationFixture
from tests.adapters.test_paired_eval import (
    AnswerJudge,
    ScriptedResponseGenerator,
)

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
    PairedEvaluationFixture.scoring_response(0.8),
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
                    "generation": {"temperature": 0.0, "seed": 42},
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


def test_cli_writes_both_paths_artifacts_and_the_summary(tmp_path):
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


def test_cli_defaults_to_the_rubric_rlcr_st_paired_config(tmp_path):
    parser = PairedConfidenceEvalCommand(environment={}).build_parser()

    args = parser.parse_args(["--model", "rubric-rlcr-st"])

    assert args.config == "configs/eval/rubric-rlcr-st-paired.json"


def test_paired_config_declares_the_rubric_rlcr_st_model_and_concurrency():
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


def test_cli_rejects_an_unknown_model_with_a_clear_error(tmp_path):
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


def test_cli_reports_a_missing_config_file(tmp_path):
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
