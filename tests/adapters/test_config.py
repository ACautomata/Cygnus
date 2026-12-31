import json
from pathlib import Path
import pytest
from cygnus.adapters.eval import EvaluationConfigLoader, GenerationSettings
from cygnus.adapters.eval import EvaluationConfigLoader as Loader
import unittest
import tempfile


ROOT = Path(__file__).resolve().parents[2]


class TestEvaluationConfig(unittest.TestCase):
    def _tmp_path(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        return Path(tmp.name).resolve()

    def test_math_paper_config_matches_the_paper_protocol(self):
        config = EvaluationConfigLoader().load(
            ROOT / "configs" / "eval" / "math-paper.json"
        )

        assert config.generation.temperature == 0.0
        assert config.generation.max_tokens == 4096
        assert config.generation.confidence_max_tokens == 20
        assert config.generation.seed == 42

    def test_math_paper_config_lists_both_paper_checkpoints_and_prompts(self):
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

    def test_paper_all_config_covers_the_eight_benchmarks(self):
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

    def test_paper_all_config_matches_the_paper_dataset_protocol(self):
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

    def test_paper_all_config_resolves_the_three_confidence_sources(self):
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

    def test_rubric_rlcr_st_paired_config_uses_2048_and_keeps_legacy_configs(self):
        paired = EvaluationConfigLoader().load(
            ROOT / "configs" / "eval" / "rubric-rlcr-st-paired.json"
        )
        assert paired.generation.rubric_max_tokens == 2048
        assert paired.generation.rubric_reask_max_tokens == 20

        paper_all = EvaluationConfigLoader().load(
            ROOT / "configs" / "eval" / "paper-all.json"
        )
        assert paper_all.generation.rubric_max_tokens == 512
        assert GenerationSettings().rubric_max_tokens == 512

    def test_loader_rejects_rubric_confidence_with_a_response_confidence_prompt(self):
        tmp_path = self._tmp_path()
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

    def test_math_paper_config_lists_both_math_datasets(self):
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

    def test_math_paper_config_sets_the_parallel_endpoint_default(self):
        config = EvaluationConfigLoader().load(
            ROOT / "configs" / "eval" / "math-paper.json"
        )

        assert config.concurrency == 32

    def test_paper_all_config_generates_examples_in_parallel(self):
        config = EvaluationConfigLoader().load(
            ROOT / "configs" / "eval" / "paper-all.json"
        )

        assert config.concurrency == 32

    def test_loader_resolves_external_volume_paths_from_the_environment(self):
        tmp_path = self._tmp_path()
        payload = {
            "output_dir": "${CYGNUS_EVAL_OUTPUT_ROOT}/results",
            "models": [
                {
                    "name": "RLCR-math",
                    "model_id": "${CYGNUS_RLCR_CHECKPOINT}",
                    "prompt_name": "tabc",
                }
            ],
            "datasets": [
                {
                    "name": "MATH-500",
                    "dataset_id": "HuggingFaceH4/MATH-500",
                    "local_path": "${CYGNUS_EVAL_MATH_500}",
                }
            ],
            "judge": {"model_id": "${CYGNUS_LLAMA_JUDGE_MODEL}"},
        }
        path = tmp_path / "external.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        environment = {
            "CYGNUS_EVAL_OUTPUT_ROOT": "/openbayes/output",
            "CYGNUS_RLCR_CHECKPOINT": "/openbayes/checkpoints/rlcr",
            "CYGNUS_EVAL_MATH_500": "/openbayes/datasets/math-500",
            "CYGNUS_LLAMA_JUDGE_MODEL": "/openbayes/models/llama-judge",
        }

        config = EvaluationConfigLoader(environment=environment).load(path)

        assert config.output_dir == "/openbayes/output/results"
        assert config.models[0].model_id == "/openbayes/checkpoints/rlcr"
        assert config.datasets[0].local_path == "/openbayes/datasets/math-500"
        assert config.judge.model_id == "/openbayes/models/llama-judge"

    def test_external_volume_preset_uses_local_paths_for_every_input(self):
        dataset_variables = {
            "MATH-500": "CYGNUS_EVAL_MATH_500",
            "Big-Math-Digits": "CYGNUS_EVAL_BIG_MATH_DIGITS",
            "GSM8K": "CYGNUS_EVAL_GSM8K",
            "GPQA": "CYGNUS_EVAL_GPQA",
            "CommonsenseQA": "CYGNUS_EVAL_COMMONSENSEQA",
            "HotPotQA": "CYGNUS_EVAL_HOTPOTQA",
            "SimpleQA": "CYGNUS_EVAL_SIMPLEQA",
            "TriviaQA": "CYGNUS_EVAL_TRIVIAQA",
        }
        environment = {
            variable: f"/openbayes/dataset-volume/{name}"
            for name, variable in dataset_variables.items()
        }
        environment.update(
            {
                "CYGNUS_EVAL_OUTPUT_ROOT": "/openbayes/output-volume",
                "CYGNUS_RLCR_CHECKPOINT": "/openbayes/checkpoint-volume/rlcr",
                "CYGNUS_RLVR_CHECKPOINT": "/openbayes/checkpoint-volume/rlvr",
                "CYGNUS_RUBRIC_RLCR_CHECKPOINT": (
                    "/openbayes/checkpoint-volume/rubric-rlcr"
                ),
                "CYGNUS_LLAMA_JUDGE_MODEL": "/openbayes/model-volume/llama",
            }
        )

        config = EvaluationConfigLoader(environment=environment).load(
            ROOT / "configs" / "eval" / "paper-all-external.json"
        )

        assert config.output_dir == "/openbayes/output-volume/t8-eval"
        assert [model.model_id for model in config.models] == [
            "/openbayes/checkpoint-volume/rlcr",
            "/openbayes/checkpoint-volume/rlvr",
            "/openbayes/checkpoint-volume/rubric-rlcr",
        ]
        assert config.judge.model_id == "/openbayes/model-volume/llama"
        assert {
            dataset.name: dataset.local_path for dataset in config.datasets
        } == {
            name: environment[variable]
            for name, variable in dataset_variables.items()
        }

    def test_loader_rejects_an_empty_environment_variable_instead_of_a_root_path(self):
        tmp_path = self._tmp_path()
        payload = {
            "output_dir": "${CYGNUS_EVAL_OUTPUT_ROOT}/t8-eval",
            "models": [
                {"name": "RLCR-math", "model_id": "local/rlcr", "prompt_name": "tabc"}
            ],
            "datasets": [
                {"name": "MATH-500", "dataset_id": "HuggingFaceH4/MATH-500"}
            ],
        }
        path = tmp_path / "empty-env.json"
        path.write_text(json.dumps(payload), encoding="utf-8")

        for value in ("", "   "):
            with pytest.raises(ValueError, match="CYGNUS_EVAL_OUTPUT_ROOT"):
                EvaluationConfigLoader(
                    environment={"CYGNUS_EVAL_OUTPUT_ROOT": value}
                ).load(path)

    def test_loader_rejects_an_empty_checkpoint_environment_variable(self):
        tmp_path = self._tmp_path()
        payload = {
            "models": [
                {"name": "RLCR-math", "model_id": "${CYGNUS_RLCR_CHECKPOINT}", "prompt_name": "tabc"}
            ],
            "datasets": [
                {"name": "MATH-500", "dataset_id": "HuggingFaceH4/MATH-500"}
            ],
        }
        path = tmp_path / "empty-checkpoint.json"
        path.write_text(json.dumps(payload), encoding="utf-8")

        with pytest.raises(ValueError, match="CYGNUS_RLCR_CHECKPOINT"):
            EvaluationConfigLoader(
                environment={"CYGNUS_RLCR_CHECKPOINT": ""}
            ).load(path)

    def test_loader_rejects_an_unset_environment_variable(self):
        tmp_path = self._tmp_path()
        payload = {
            "output_dir": "${CYGNUS_EVAL_OUTPUT_ROOT}/t8-eval",
            "models": [
                {"name": "RLCR-math", "model_id": "local/rlcr", "prompt_name": "tabc"}
            ],
            "datasets": [
                {"name": "MATH-500", "dataset_id": "HuggingFaceH4/MATH-500"}
            ],
        }
        path = tmp_path / "unset-env.json"
        path.write_text(json.dumps(payload), encoding="utf-8")

        with pytest.raises(ValueError, match="CYGNUS_EVAL_OUTPUT_ROOT"):
            EvaluationConfigLoader(environment={}).load(path)

    def test_external_preset_matches_local_preset_protocol_when_expanded(self):

        local = Loader().load(ROOT / "configs" / "eval" / "paper-all.json")
        external = Loader(
            environment={
                "CYGNUS_EVAL_OUTPUT_ROOT": "/openbayes/output",
                "CYGNUS_RLCR_CHECKPOINT": "/openbayes/ckpt/rlcr",
                "CYGNUS_RLVR_CHECKPOINT": "/openbayes/ckpt/rlvr",
                "CYGNUS_RUBRIC_RLCR_CHECKPOINT": "/openbayes/ckpt/rubric-rlcr",
                "CYGNUS_LLAMA_JUDGE_MODEL": "/openbayes/models/llama",
                "CYGNUS_EVAL_MATH_500": "/openbayes/ds/math500",
                "CYGNUS_EVAL_BIG_MATH_DIGITS": "/openbayes/ds/bigmath",
                "CYGNUS_EVAL_GSM8K": "/openbayes/ds/gsm8k",
                "CYGNUS_EVAL_GPQA": "/openbayes/ds/gpqa",
                "CYGNUS_EVAL_COMMONSENSEQA": "/openbayes/ds/csq",
                "CYGNUS_EVAL_HOTPOTQA": "/openbayes/ds/hotpot",
                "CYGNUS_EVAL_SIMPLEQA": "/openbayes/ds/simpleqa",
                "CYGNUS_EVAL_TRIVIAQA": "/openbayes/ds/trivia",
            }
        ).load(ROOT / "configs" / "eval" / "paper-all-external.json")

        assert [(d.name, d.domain, d.correctness) for d in external.datasets] == [
            (d.name, d.domain, d.correctness) for d in local.datasets
        ]
        assert [(m.name, m.prompt_name, m.confidence_source) for m in external.models] == [
            (m.name, m.prompt_name, m.confidence_source) for m in local.models
        ]
        assert external.generation == local.generation
        assert external.judge.temperature == local.judge.temperature == 0.0
        assert external.judge.max_tokens == local.judge.max_tokens == 20

    def test_eval_configs_record_the_minimum_max_model_len_protocol(self):
        config = EvaluationConfigLoader().load(
            ROOT / "configs" / "eval" / "paper-all.json"
        )

        assert config.generation.max_model_len == 12288

    def test_eval_config_rejects_max_model_len_below_the_server_minimum(self):
        tmp_path = self._tmp_path()
        payload = json.loads(
            (ROOT / "configs" / "eval" / "paper-all.json").read_text(encoding="utf-8")
        )
        payload["generation"]["max_model_len"] = 6144
        path = tmp_path / "config.json"
        path.write_text(json.dumps(payload), encoding="utf-8")

        with pytest.raises(ValueError, match="max_model_len"):
            EvaluationConfigLoader().load(path)
