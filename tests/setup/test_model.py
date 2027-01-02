from pathlib import Path

from cygnus.setup.model import (
    DEFAULT_HF_ENDPOINT,
    EVAL_HUB_DATASETS,
    PAPER_EVAL_DATASETS,
    LLAMA_MODEL,
    QWEN_MODEL,
    DatasetCommandBuilder,
    HuggingFaceEndpoint,
    ReadinessProbe,
    SetupLayout,
    SetupPathResolver,
)
from tests.setup.fakes import FakeFileSystem


class TestSetupLayout:
    def _layout(self) -> SetupLayout:
        return SetupLayout.defaults(Path("/repo"))

    def test_default_layout_places_artifacts_under_the_repository(self):
        layout = self._layout()

        assert layout.env_file == Path("/repo/.cygnus-setup.env")
        assert layout.models_dir == Path("/repo/data/models")
        assert layout.data_dir == Path("/repo/data")
        assert layout.model_dir(QWEN_MODEL) == Path(
            "/repo/data/models/Qwen2.5-7B"
        )
        assert layout.model_dir(LLAMA_MODEL) == Path(
            "/repo/data/models/Llama-3.1-8B-Instruct"
        )
        assert layout.big_math_digits_dir == Path(
            "/repo/data/big-math-digits"
        )
        assert layout.big_math_digits_tabc_dir == Path(
            "/repo/data/big-math-digits-tabc"
        )
        assert layout.health_slice_file == Path(
            "/repo/data/health-slice/health-slice-500.jsonl"
        )
        assert layout.hotpotqa_dir == Path("/repo/data/hotpotqa")
        assert layout.paper_eval_dir == Path("/repo/data/paper-eval")
        assert layout.eval_dir == Path("/repo/data/eval")

    def test_evaluation_environment_maps_all_eight_datasets_and_the_judge(
        self,
    ):
        layout = self._layout()

        values = dict(layout.evaluation_environment())

        assert [key for key, _ in layout.evaluation_environment()] == [
            "CYGNUS_EVAL_MATH_500",
            "CYGNUS_EVAL_BIG_MATH_DIGITS",
            "CYGNUS_EVAL_GSM8K",
            "CYGNUS_EVAL_GPQA",
            "CYGNUS_EVAL_COMMONSENSEQA",
            "CYGNUS_EVAL_HOTPOTQA",
            "CYGNUS_EVAL_SIMPLEQA",
            "CYGNUS_EVAL_TRIVIAQA",
            "CYGNUS_LLAMA_JUDGE_MODEL",
        ]
        assert values == {
            "CYGNUS_EVAL_MATH_500": "/repo/data/eval/MATH-500",
            "CYGNUS_EVAL_BIG_MATH_DIGITS": "/repo/data/eval/Big-Math-Digits",
            "CYGNUS_EVAL_GSM8K": "/repo/data/paper-eval/gsm8k",
            "CYGNUS_EVAL_GPQA": "/repo/data/paper-eval/gpqa",
            "CYGNUS_EVAL_COMMONSENSEQA": (
                "/repo/data/paper-eval/commonsenseqa"
            ),
            "CYGNUS_EVAL_HOTPOTQA": (
                "/repo/data/paper-eval/hotpot_qa_vanilla"
            ),
            "CYGNUS_EVAL_SIMPLEQA": "/repo/data/eval/SimpleQA",
            "CYGNUS_EVAL_TRIVIAQA": "/repo/data/paper-eval/trivia",
            "CYGNUS_LLAMA_JUDGE_MODEL": (
                "/repo/data/models/Llama-3.1-8B-Instruct"
            ),
        }


class TestSetupPathResolver:
    def test_resolve_directory_expands_home_and_relative_paths(self):
        resolver = SetupPathResolver(
            Path("/repo"),
            Path("/home/tester"),
        )

        assert resolver.resolve("~/models") == Path("/home/tester/models")
        assert resolver.resolve("data/models") == Path("/repo/data/models")
        assert resolver.resolve("/tmp/models/") == Path("/tmp/models")


class TestHuggingFaceEndpoint:
    def test_normalize_hf_endpoint_defaults_and_strips_one_trailing_slash(
        self,
    ):
        assert HuggingFaceEndpoint(None).value == DEFAULT_HF_ENDPOINT
        assert HuggingFaceEndpoint("").value == DEFAULT_HF_ENDPOINT
        assert (
            HuggingFaceEndpoint("https://hf-mirror.com/").value
            == "https://hf-mirror.com"
        )
        assert HuggingFaceEndpoint("/").value == DEFAULT_HF_ENDPOINT


class TestReadinessProbe:
    def test_model_ready_requires_config_json(self):
        files = FakeFileSystem()
        probe = ReadinessProbe(files)
        target = Path("/models/qwen")

        assert not probe.is_model_ready(target)
        files.add_file(target / "config.json")
        assert probe.is_model_ready(target)

    def test_parquet_ready_requires_both_splits(self):
        files = FakeFileSystem()
        probe = ReadinessProbe(files)
        directory = Path("/data/big-math-digits")

        assert not probe.is_parquet_ready(directory)
        files.add_file(directory / "train.parquet")
        assert not probe.is_parquet_ready(directory)
        files.add_file(directory / "test.parquet")
        assert probe.is_parquet_ready(directory)

    def test_hotpotqa_ready_requires_the_manifest_as_well_as_splits(self):
        files = FakeFileSystem()
        probe = ReadinessProbe(files)
        directory = Path("/data/hotpotqa")

        files.add_file(directory / "train.parquet")
        files.add_file(directory / "test.parquet")
        assert not probe.is_hotpotqa_ready(directory)
        files.add_file(directory / "manifest.json")
        assert probe.is_hotpotqa_ready(directory)

    def test_saved_dataset_ready_requires_dataset_info_and_state(self):
        files = FakeFileSystem()
        probe = ReadinessProbe(files)
        directory = Path("/data/eval/SimpleQA")

        files.add_file(directory / "dataset_info.json")
        assert not probe.is_saved_dataset_ready(directory)
        files.add_file(directory / "state.json")
        assert probe.is_saved_dataset_ready(directory)

    def test_paper_eval_ready_requires_every_split_artifact(self):
        files = FakeFileSystem()
        probe = ReadinessProbe(files)
        root = Path("/data/paper-eval")
        for name in PAPER_EVAL_DATASETS:
            files.add_file(root / name / "dataset_dict.json")
            files.add_file(
                root / name / "test" / "data-00000-of-00001.arrow"
            )

        assert probe.is_paper_eval_ready(root)

        missing = (
            root
            / PAPER_EVAL_DATASETS[-1]
            / "test"
            / "data-00000-of-00001.arrow"
        )
        files.files.remove(missing)
        assert not probe.is_paper_eval_ready(root)

    def test_parquet_ready_ignores_other_files(self):
        files = FakeFileSystem()
        probe = ReadinessProbe(files)
        directory = Path("/data/big-math-digits")
        files.add_file(directory / "train.parquet")
        files.add_file(directory / "test.parquet")
        files.add_file(directory / "extra.parquet")

        assert probe.is_parquet_ready(directory)


class TestDatasetCommandBuilder:
    def test_command_builders_use_uv_with_datasets_and_huggingface_hub(
        self,
    ):
        builder = DatasetCommandBuilder()
        prefix = (
            "uv",
            "run",
            "--with",
            "datasets",
            "--with",
            "huggingface_hub",
            "python",
            "-m",
            "cygnus.cli",
        )

        assert builder.big_math_digits(Path("/data/big"), "tabc") == (
            prefix
            + (
                "data",
                "build",
                "big-math-digits",
                "--output-dir",
                "/data/big",
                "--prompt-name",
                "tabc",
            )
        )
        assert builder.health_slice(
            Path("/data/big/test.parquet"),
            Path("/data/health/slice.jsonl"),
        ) == prefix + (
            "data",
            "build",
            "health-slice",
            "--source-parquet",
            "/data/big/test.parquet",
            "--output",
            "/data/health/slice.jsonl",
            "--size",
            "500",
        )
        assert builder.hotpotqa(Path("/data/hotpotqa")) == prefix + (
            "data",
            "build",
            "hotpotqa",
            "--output-dir",
            "/data/hotpotqa",
            "--validate-full",
        )
        assert builder.paper_eval_fetch(Path("/data/paper-eval")) == (
            prefix
            + (
                "data",
                "fetch",
                "paper-eval",
                "--output-dir",
                "/data/paper-eval",
            )
        )
        assert [dataset.repo_id for dataset in EVAL_HUB_DATASETS] == [
            "HuggingFaceH4/MATH-500",
            "mehuldamani/big-math-digits",
            "basicv8vc/SimpleQA",
        ]
