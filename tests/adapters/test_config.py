from pathlib import Path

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
