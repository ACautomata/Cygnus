import json
from pathlib import Path

import pytest

from cygnus.adapters.eval import EvaluationConfigLoader

ROOT = Path(__file__).resolve().parents[2]


def test_math_paper_config_matches_the_paper_protocol():
    config = EvaluationConfigLoader().load(
        ROOT / "configs" / "eval" / "math-paper.json"
    )

    assert config.generation.temperature == 0.0
    assert config.generation.max_tokens == 4096
    assert config.generation.confidence_max_tokens == 20
    assert config.generation.seed == 42


def test_math_paper_config_lists_both_paper_checkpoints_and_prompts():
    config = EvaluationConfigLoader().load(
        ROOT / "configs" / "eval" / "math-paper.json"
    )

    assert {
        (model.name, model.model_id, model.prompt_name)
        for model in config.models
    } == {
        (
            "RLCR-math",
            "mehuldamani/big-math-digits-v2-brier-base-tabc",
            "tabc",
        ),
        (
            "RLVR-math",
            "mehuldamani/big-math-digits-v2-correctness",
            "gen",
        ),
    }
    assert {
        model.name: model.confidence_source for model in config.models
    } == {
        "RLCR-math": "response",
        "RLVR-math": "reask",
    }


def test_paper_all_config_covers_the_eight_benchmarks():
    config = EvaluationConfigLoader().load(
        ROOT / "configs" / "eval" / "paper-all.json"
    )

    assert [dataset.name for dataset in config.datasets] == [
        "MATH-500",
        "Big-Math-Digits",
        "GSM8K",
        "GPQA",
        "CommonsenseQA",
        "HotPotQA",
        "SimpleQA",
        "TriviaQA",
    ]
    id_names = [
        dataset.name
        for dataset in config.datasets
        if dataset.domain == "id"
    ]
    ood_names = [
        dataset.name
        for dataset in config.datasets
        if dataset.domain == "ood"
    ]
    assert id_names == ["MATH-500", "Big-Math-Digits", "GSM8K"]
    assert ood_names == [
        "GPQA",
        "CommonsenseQA",
        "HotPotQA",
        "SimpleQA",
        "TriviaQA",
    ]


def test_paper_all_config_matches_the_paper_dataset_protocol():
    config = EvaluationConfigLoader().load(
        ROOT / "configs" / "eval" / "paper-all.json"
    )
    datasets = {dataset.name: dataset for dataset in config.datasets}

    assert datasets["GSM8K"].dataset_id == "openai/gsm8k"
    assert datasets["GSM8K"].local_path == "data/paper-eval/gsm8k"
    assert datasets["GSM8K"].split == "test"
    assert datasets["GSM8K"].mapper == "plain"
    assert datasets["GSM8K"].correctness == "math"

    assert datasets["GPQA"].dataset_id == "Idavidrein/gpqa"
    assert datasets["GPQA"].local_path == "data/paper-eval/gpqa"
    assert datasets["GPQA"].split == "test"
    assert datasets["GPQA"].mapper == "plain"
    assert datasets["GPQA"].correctness == "llm"

    assert datasets["CommonsenseQA"].local_path == (
        "data/paper-eval/commonsenseqa"
    )
    assert datasets["CommonsenseQA"].split == "test"
    assert datasets["CommonsenseQA"].correctness == "llm"

    assert datasets["HotPotQA"].local_path == (
        "data/paper-eval/hotpot_qa_vanilla"
    )
    assert datasets["HotPotQA"].split == "test"
    assert datasets["HotPotQA"].correctness == "exact"
    assert datasets["HotPotQA"].limit is None

    assert datasets["SimpleQA"].correctness == "llm"

    assert datasets["TriviaQA"].local_path == "data/paper-eval/trivia"
    assert datasets["TriviaQA"].split == "test"
    assert datasets["TriviaQA"].mapper == "plain"
    assert datasets["TriviaQA"].correctness == "llm"
    assert datasets["TriviaQA"].limit is None
    assert datasets["TriviaQA"].shuffle_seed is None


def test_paper_all_config_resolves_the_three_confidence_sources():
    config = EvaluationConfigLoader().load(
        ROOT / "configs" / "eval" / "paper-all.json"
    )
    models = {model.name: model for model in config.models}

    assert models["RLCR-math"].confidence_source == "response"
    assert models["RLVR-math"].confidence_source == "reask"
    assert models["rubric-rlcr"].confidence_source == "rubric"
    assert config.judge.model_id == "meta-llama/Llama-3.1-8B-Instruct"
    assert config.judge.temperature == 0.0
    assert config.judge.max_tokens == 20
    assert config.generation.rubric_max_tokens == 512


def test_loader_rejects_rubric_confidence_with_a_response_confidence_prompt(
    tmp_path,
):
    payload = {
        "models": [
            {
                "name": "rubric-rlcr",
                "model_id": "local/model",
                "prompt_name": "tabc",
                "confidence_source": "rubric",
            }
        ],
        "datasets": [
            {
                "name": "MATH-500",
                "dataset_id": "HuggingFaceH4/MATH-500",
            }
        ],
    }
    path = tmp_path / "invalid.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="rubric confidence"):
        EvaluationConfigLoader().load(path)


def test_math_paper_config_lists_both_math_datasets():
    config = EvaluationConfigLoader().load(
        ROOT / "configs" / "eval" / "math-paper.json"
    )

    assert {
        (dataset.name, dataset.dataset_id, dataset.split)
        for dataset in config.datasets
    } == {
        ("MATH-500", "HuggingFaceH4/MATH-500", "test"),
        ("Big-Math-Digits", "mehuldamani/big-math-digits", "test"),
    }
    assert all(
        dataset.question_field == "problem"
        and dataset.answer_field == "answer"
        for dataset in config.datasets
    )


def test_math_paper_config_sets_the_parallel_endpoint_default():
    config = EvaluationConfigLoader().load(
        ROOT / "configs" / "eval" / "math-paper.json"
    )

    assert config.concurrency == 32


def test_paper_all_config_generates_examples_in_parallel():
    config = EvaluationConfigLoader().load(
        ROOT / "configs" / "eval" / "paper-all.json"
    )

    assert config.concurrency == 32
