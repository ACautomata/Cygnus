"""Domain model for the interactive server setup.

The catalog names the external models and datasets the wizard prepares, the
layout places them under the directories the user picks, and the readiness
probe decides which outputs can be skipped on a re-run.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

from cygnus.setup.repository import FileSystem

STAGE_COUNT = 7

QWEN_REPO = "Qwen/Qwen2.5-7B"
LLAMA_REPO = "meta-llama/Llama-3.1-8B-Instruct"
DEFAULT_HF_ENDPOINT = "https://huggingface.co"
HF_MIRROR_ENDPOINT = "https://hf-mirror.com"
DEFAULT_ENV_FILE_NAME = ".cygnus-setup.env"
DEFAULT_MODELS_DIR_NAME = "data/models"
DEFAULT_DATA_DIR_NAME = "data"

PAPER_EVAL_DATASETS = (
    "gsm8k",
    "gpqa",
    "commonsenseqa",
    "trivia",
    "hotpot_qa_vanilla",
)


@dataclass(frozen=True)
class ModelSpec:
    """One external HuggingFace model snapshot the wizard prepares."""

    key: str
    repo_id: str
    directory: str
    gated: bool = False


QWEN_MODEL = ModelSpec("qwen", QWEN_REPO, "Qwen2.5-7B")
LLAMA_MODEL = ModelSpec(
    "llama",
    LLAMA_REPO,
    "Llama-3.1-8B-Instruct",
    gated=True,
)


@dataclass(frozen=True)
class HubEvalDataset:
    """One evaluation dataset downloaded as a ``save_to_disk`` test split."""

    repo_id: str
    directory: str
    env_key: str


EVAL_HUB_DATASETS = (
    HubEvalDataset(
        "HuggingFaceH4/MATH-500",
        "MATH-500",
        "CYGNUS_EVAL_MATH_500",
    ),
    HubEvalDataset(
        "mehuldamani/big-math-digits",
        "Big-Math-Digits",
        "CYGNUS_EVAL_BIG_MATH_DIGITS",
    ),
    HubEvalDataset(
        "basicv8vc/SimpleQA",
        "SimpleQA",
        "CYGNUS_EVAL_SIMPLEQA",
    ),
)


@dataclass(frozen=True)
class SetupLayout:
    """Resolved directories and the env file the wizard writes."""

    repo_root: Path
    env_file: Path
    models_dir: Path
    data_dir: Path

    @classmethod
    def defaults(
        cls,
        repo_root: Path,
        env_file: Path | None = None,
    ) -> "SetupLayout":
        root = Path(repo_root)
        return cls(
            repo_root=root,
            env_file=(
                Path(env_file)
                if env_file is not None
                else root / DEFAULT_ENV_FILE_NAME
            ),
            models_dir=root / DEFAULT_MODELS_DIR_NAME,
            data_dir=root / DEFAULT_DATA_DIR_NAME,
        )

    def with_directories(
        self,
        models_dir: Path,
        data_dir: Path,
    ) -> "SetupLayout":
        return replace(
            self,
            models_dir=Path(models_dir),
            data_dir=Path(data_dir),
        )

    def model_dir(self, model: ModelSpec) -> Path:
        return self.models_dir / model.directory

    @property
    def qwen_dir(self) -> Path:
        return self.model_dir(QWEN_MODEL)

    @property
    def llama_dir(self) -> Path:
        return self.model_dir(LLAMA_MODEL)

    @property
    def big_math_digits_dir(self) -> Path:
        return self.data_dir / "big-math-digits"

    @property
    def big_math_digits_tabc_dir(self) -> Path:
        return self.data_dir / "big-math-digits-tabc"

    @property
    def health_slice_file(self) -> Path:
        return self.data_dir / "health-slice" / "health-slice-500.jsonl"

    @property
    def hotpotqa_dir(self) -> Path:
        return self.data_dir / "hotpotqa"

    @property
    def paper_eval_dir(self) -> Path:
        return self.data_dir / "paper-eval"

    @property
    def eval_dir(self) -> Path:
        return self.data_dir / "eval"

    def eval_dataset_dir(self, dataset: HubEvalDataset) -> Path:
        return self.eval_dir / dataset.directory

    def evaluation_environment(self) -> tuple[tuple[str, str], ...]:
        """The evaluation path variables written after stage 7, in order."""

        return (
            ("CYGNUS_EVAL_MATH_500", str(self.eval_dir / "MATH-500")),
            (
                "CYGNUS_EVAL_BIG_MATH_DIGITS",
                str(self.eval_dir / "Big-Math-Digits"),
            ),
            ("CYGNUS_EVAL_GSM8K", str(self.paper_eval_dir / "gsm8k")),
            ("CYGNUS_EVAL_GPQA", str(self.paper_eval_dir / "gpqa")),
            (
                "CYGNUS_EVAL_COMMONSENSEQA",
                str(self.paper_eval_dir / "commonsenseqa"),
            ),
            (
                "CYGNUS_EVAL_HOTPOTQA",
                str(self.paper_eval_dir / "hotpot_qa_vanilla"),
            ),
            ("CYGNUS_EVAL_SIMPLEQA", str(self.eval_dir / "SimpleQA")),
            ("CYGNUS_EVAL_TRIVIAQA", str(self.paper_eval_dir / "trivia")),
            ("CYGNUS_LLAMA_JUDGE_MODEL", str(self.llama_dir)),
        )


class HuggingFaceEndpoint:
    """Normalized HuggingFace Hub endpoint for child processes."""

    def __init__(self, value: str | None) -> None:
        endpoint = value if value else DEFAULT_HF_ENDPOINT
        if endpoint.endswith("/"):
            endpoint = endpoint[:-1]
        self.value = endpoint or DEFAULT_HF_ENDPOINT


class SetupPathResolver:
    """Expands user directory input against the home and repository roots."""

    def __init__(self, repo_root: Path, home: Path) -> None:
        self.repo_root = Path(repo_root)
        self.home = Path(home)

    def resolve(self, value: str) -> Path:
        text = value
        if not text:
            raise ValueError("directory path must not be empty")
        if text == "~":
            text = str(self.home)
        elif text.startswith("~/"):
            text = str(self.home / text[2:])
        path = Path(text)
        if not path.is_absolute():
            path = self.repo_root / path
        return path


class ReadinessProbe:
    """Checks the completed outputs that let the wizard skip a stage item."""

    def __init__(self, files: FileSystem) -> None:
        self.files = files

    def is_model_ready(self, target: Path) -> bool:
        return self.files.is_file(target / "config.json")

    def is_parquet_ready(self, directory: Path) -> bool:
        return all(
            self.files.is_file(directory / name)
            for name in ("train.parquet", "test.parquet")
        )

    def is_hotpotqa_ready(self, directory: Path) -> bool:
        return all(
            self.files.is_file(directory / name)
            for name in ("train.parquet", "test.parquet", "manifest.json")
        )

    def is_health_slice_ready(self, path: Path) -> bool:
        return self.files.is_file(path)

    def is_saved_dataset_ready(self, directory: Path) -> bool:
        return self.files.is_file(directory / "dataset_info.json") and (
            self.files.is_file(directory / "state.json")
        )

    def is_paper_eval_ready(self, root: Path) -> bool:
        return all(
            self.files.is_file(root / name / "dataset_dict.json")
            and self.files.is_file(
                root / name / "test" / "data-00000-of-00001.arrow"
            )
            for name in PAPER_EVAL_DATASETS
        )


class DatasetCommandBuilder:
    """Builds the existing Cygnus CLI commands that prepare datasets."""

    def big_math_digits(
        self,
        directory: Path,
        prompt_name: str,
    ) -> tuple[str, ...]:
        return (
            "uv",
            "run",
            "--with",
            "datasets",
            "--with",
            "huggingface_hub",
            "python",
            "-m",
            "cygnus.cli",
            "data",
            "build",
            "big-math-digits",
            "--output-dir",
            str(directory),
            "--prompt-name",
            prompt_name,
        )

    def health_slice(
        self,
        source_parquet: Path,
        output: Path,
    ) -> tuple[str, ...]:
        return (
            "uv",
            "run",
            "--with",
            "datasets",
            "--with",
            "huggingface_hub",
            "python",
            "-m",
            "cygnus.cli",
            "data",
            "build",
            "health-slice",
            "--source-parquet",
            str(source_parquet),
            "--output",
            str(output),
            "--size",
            "500",
        )

    def hotpotqa(self, directory: Path) -> tuple[str, ...]:
        return (
            "uv",
            "run",
            "--with",
            "datasets",
            "--with",
            "huggingface_hub",
            "python",
            "-m",
            "cygnus.cli",
            "data",
            "build",
            "hotpotqa",
            "--output-dir",
            str(directory),
            "--validate-full",
        )

    def paper_eval_fetch(self, directory: Path) -> tuple[str, ...]:
        return (
            "uv",
            "run",
            "--with",
            "datasets",
            "--with",
            "huggingface_hub",
            "python",
            "-m",
            "cygnus.cli",
            "data",
            "fetch",
            "paper-eval",
            "--output-dir",
            str(directory),
        )
