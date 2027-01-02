from pathlib import Path
from stat import S_IMODE

import pytest

from cygnus.adapters.setup_server import DotEnvStore
from cygnus.setup.model import (
    EVAL_HUB_DATASETS,
    LLAMA_MODEL,
    QWEN_MODEL,
    DatasetCommandBuilder,
    SetupLayout,
)
from cygnus.setup.repository import CommandResult
from cygnus.setup.use_case import SetupError
from tests.setup.fakes import (
    FakeConsole,
    FakeEnvStore,
    FakeFileSystem,
    FakeRunner,
    SetupHarness,
)

REPO = Path("/repo")
TOKEN = "hf_secret_token_123"


class TestSetupServerUseCase:
    def _layout_after_stage_one(
        self,
        repo_root: Path = REPO,
        models_name: str = "models",
        data_name: str = "data",
    ) -> SetupLayout:
        return SetupLayout.defaults(repo_root).with_directories(
            repo_root / models_name,
            repo_root / data_name,
        )

    def _expected_written_keys(self, layout: SetupLayout) -> list[str]:
        return [
            "CYGNUS_MODELS_DIR",
            "CYGNUS_DATA_DIR",
            "HF_ENDPOINT",
            *[key for key, _ in layout.evaluation_environment()],
        ]

    def _finish_payload(self, console: FakeConsole):
        return [
            payload
            for name, payload in console.events
            if name == "finish"
        ][0]

    def test_all_stages_run_in_order_and_skip_ready_outputs(self):
        layout = SetupLayout.defaults(REPO)
        files = FakeFileSystem.repository(REPO, layout)
        harness = SetupHarness(REPO, files=files)

        assert harness.use_case.run() == 0

        assert harness.console.stages() == [
            "1/7 环境与目录",
            "2/7 HuggingFace 访问",
            "3/7 模型：Qwen/Qwen2.5-7B",
            "4/7 模型：Llama-3.1-8B-Instruct（评测 judge）",
            "5/7 训练数据：Big-Math-Digits 与健康切片",
            "6/7 训练数据：HotPotQA-Modified",
            "7/7 评测数据集",
        ]
        assert harness.console.confirmed_questions() == []
        assert harness.runner.commands == []
        keys = self._expected_written_keys(layout)
        assert [key for key, _ in harness.env_store.writes] == keys
        assert harness.env_store.values["CYGNUS_MODELS_DIR"] == str(
            layout.models_dir
        )
        assert harness.env_store.values["CYGNUS_DATA_DIR"] == str(
            layout.data_dir
        )
        assert harness.env_store.values["HF_ENDPOINT"] == (
            "https://huggingface.co"
        )
        assert self._finish_payload(harness.console) == (
            str(harness.env_file),
            tuple(keys),
            (),
        )

    def test_selected_items_execute_in_order_with_expected_paths_and_env(
        self,
    ):
        layout = self._layout_after_stage_one()
        files = FakeFileSystem.repository(REPO)
        # Only the Big-Math test parquet exists, so health-slice asks too.
        files.add_file(layout.big_math_digits_dir / "test.parquet")
        console = FakeConsole(
            answers=["models", "data", "https://hf-mirror.com"],
            secrets=[TOKEN],
            confirms=[True] * 10,
        )
        runner = FakeRunner()
        harness = SetupHarness(
            REPO,
            files=files,
            console=console,
            runner=runner,
        )
        commands = DatasetCommandBuilder()

        assert harness.use_case.run() == 0

        assert [kind for kind, _, _ in runner.commands] == [
            "whoami",
            "snapshot_download",
            "snapshot_download",
            "run_command",
            "run_command",
            "run_command",
            "run_command",
            "run_command",
            "save_dataset_test_split",
            "save_dataset_test_split",
            "save_dataset_test_split",
        ]
        assert runner.commands[0][1] == ()
        assert runner.commands[1][1] == (
            QWEN_MODEL.repo_id,
            str(layout.qwen_dir),
        )
        assert runner.commands[2][1] == (
            LLAMA_MODEL.repo_id,
            str(layout.llama_dir),
        )
        assert runner.commands[3][1] == commands.big_math_digits(
            layout.big_math_digits_dir,
            "gen",
        )
        assert runner.commands[4][1] == commands.big_math_digits(
            layout.big_math_digits_tabc_dir,
            "tabc",
        )
        assert runner.commands[5][1] == commands.health_slice(
            layout.big_math_digits_dir / "test.parquet",
            layout.health_slice_file,
        )
        assert runner.commands[6][1] == commands.hotpotqa(
            layout.hotpotqa_dir
        )
        assert runner.commands[7][1] == commands.paper_eval_fetch(
            layout.paper_eval_dir
        )
        for index, dataset in enumerate(EVAL_HUB_DATASETS, start=8):
            assert runner.commands[index][1] == (
                dataset.repo_id,
                str(layout.eval_dataset_dir(dataset)),
            )
        expected_env = {
            "HF_ENDPOINT": "https://hf-mirror.com",
            "HF_TOKEN": TOKEN,
        }
        assert all(
            env == expected_env for _, _, env in runner.commands
        )
        assert all(
            TOKEN not in str(argument)
            for _, args, _ in runner.commands
            for argument in args
        )
        assert console.confirmed_questions() == [
            "现在下载 Qwen/Qwen2.5-7B？",
            "现在下载 meta-llama/Llama-3.1-8B-Instruct？",
            "现在构建 Big-Math-Digits (gen)？",
            "现在构建 Big-Math-Digits (tabc)？",
            "现在构建健康切片？",
            "现在构建 HotPotQA-Modified 并校验完整规模"
            "（20,000 train / 500 test）？",
            "现在从 GitHub 下载 paper-eval 的 5 个数据集"
            "（gsm8k, gpqa, commonsenseqa, trivia, hotpot_qa_vanilla）？",
            "现在下载 HuggingFaceH4/MATH-500 的 test split？",
            "现在下载 mehuldamani/big-math-digits 的 test split？",
            "现在下载 basicv8vc/SimpleQA 的 test split？",
        ]
        keys = self._expected_written_keys(layout)
        assert [key for key, _ in harness.env_store.writes] == keys
        values = dict(harness.env_store.writes)
        assert values["CYGNUS_MODELS_DIR"] == "/repo/models"
        assert values["CYGNUS_DATA_DIR"] == "/repo/data"
        assert values["CYGNUS_EVAL_MATH_500"] == "/repo/data/eval/MATH-500"
        assert values["CYGNUS_EVAL_HOTPOTQA"] == (
            "/repo/data/paper-eval/hotpot_qa_vanilla"
        )
        assert values["CYGNUS_LLAMA_JUDGE_MODEL"] == (
            "/repo/models/Llama-3.1-8B-Instruct"
        )
        assert self._finish_payload(console) == (
            str(harness.env_file),
            tuple(keys),
            (),
        )

    def test_rerun_uses_existing_env_values_as_current_defaults(self):
        existing = SetupLayout.defaults(REPO).with_directories(
            Path("/existing/models"),
            Path("/existing/data"),
        )
        files = FakeFileSystem.repository(REPO, existing)
        env_store = FakeEnvStore(
            values={
                "CYGNUS_MODELS_DIR": "/existing/models",
                "CYGNUS_DATA_DIR": "/existing/data",
                "HF_ENDPOINT": "https://hf-mirror.com/",
            }
        )
        harness = SetupHarness(REPO, files=files, env_store=env_store)

        assert harness.use_case.run() == 0

        asks = [
            str(payload)
            for name, payload in harness.console.events
            if name == "ask"
        ]
        assert all("[Enter keeps current]" in prompt for prompt in asks)
        assert harness.console.confirmed_questions() == []
        assert harness.runner.commands == []
        values = dict(env_store.writes)
        assert values["CYGNUS_MODELS_DIR"] == "/existing/models"
        assert values["CYGNUS_DATA_DIR"] == "/existing/data"
        assert values["HF_ENDPOINT"] == "https://hf-mirror.com"

    def test_partial_output_is_not_ready_and_prompts_for_the_build(self):
        layout = SetupLayout.defaults(REPO)
        files = FakeFileSystem.repository(REPO, layout)
        files.files.remove(layout.big_math_digits_dir / "test.parquet")
        console = FakeConsole(confirms=[False])
        harness = SetupHarness(REPO, files=files, console=console)

        assert harness.use_case.run() == 0

        assert console.confirmed_questions() == [
            "现在构建 Big-Math-Digits (gen)？"
        ]
        assert harness.runner.commands == []
        assert self._finish_payload(console)[2] == (
            "构建 Big-Math-Digits (gen)",
        )

    def test_token_is_redacted_and_never_persisted_or_passed_in_argv(self):
        layout = self._layout_after_stage_one()
        files = FakeFileSystem.repository(REPO)
        files.add_file(layout.big_math_digits_dir / "test.parquet")
        console = FakeConsole(
            answers=["models", "data", ""],
            secrets=[TOKEN],
            confirms=[True] * 10,
        )
        results = [CommandResult(0, "") for _ in range(10)]
        results[2] = CommandResult(1, f"build failed with {TOKEN}")
        runner = FakeRunner(
            results=results,
            whoami_results=[CommandResult(0, f"warning {TOKEN}\nsafeuser")],
        )
        harness = SetupHarness(
            REPO,
            files=files,
            console=console,
            runner=runner,
        )

        assert harness.use_case.run() == 0

        assert TOKEN not in console.text
        assert "build failed with [REDACTED]" in console.text
        assert "token 校验通过：safeuser" in console.text
        assert all(
            TOKEN not in key and TOKEN not in value
            for key, value in harness.env_store.writes
        )
        assert "HF_TOKEN" not in harness.env_store.values
        for _, args, _ in runner.commands:
            assert all(TOKEN not in str(argument) for argument in args)
        assert runner.commands[0][2]["HF_TOKEN"] == TOKEN
        assert all(
            env["HF_TOKEN"] == TOKEN for _, _, env in runner.commands
        )
        assert self._finish_payload(console)[2] == (
            "构建 Big-Math-Digits (gen)",
        )

    def test_failed_token_check_is_redacted_and_can_fall_back_to_anonymous(
        self,
    ):
        token = "hf_bad_secret_token"
        files = FakeFileSystem.repository(REPO)
        console = FakeConsole(secrets=[token], confirms=[True, True])
        runner = FakeRunner(
            whoami_results=[CommandResult(1, f"401 for {token}")],
        )
        harness = SetupHarness(
            REPO,
            files=files,
            console=console,
            runner=runner,
        )

        assert harness.use_case.run() == 0

        assert "token 校验失败：401 for [REDACTED]" in console.text
        assert token not in console.text
        assert [kind for kind, _, _ in runner.commands] == [
            "whoami",
            "snapshot_download",
        ]
        assert runner.commands[0][2]["HF_TOKEN"] == token
        assert "HF_TOKEN" not in runner.commands[1][2]
        assert token not in "\n".join(
            str(argument)
            for _, args, _ in runner.commands
            for argument in args
        )
        assert all(
            token not in key and token not in value
            for key, value in harness.env_store.writes
        )

    def test_exception_message_is_redacted_before_leaving_the_use_case(self):
        token = "hf_exception_secret"
        files = FakeFileSystem.repository(REPO)
        console = FakeConsole(secrets=[token], confirms=[True])
        runner = FakeRunner(
            errors={
                "snapshot_download": RuntimeError(
                    f"network failed for {token}"
                )
            }
        )
        harness = SetupHarness(
            REPO,
            files=files,
            console=console,
            runner=runner,
        )

        with pytest.raises(SetupError) as excinfo:
            harness.use_case.run()

        assert str(excinfo.value) == "network failed for [REDACTED]"
        assert token not in str(excinfo.value)
        assert token not in console.text
        assert all(
            token not in key and token not in value
            for key, value in harness.env_store.writes
        )
        assert [
            payload
            for name, payload in console.events
            if name == "finish"
        ] == []

    def test_missing_uv_stops_before_writing_any_env_file(self):
        harness = SetupHarness(REPO, runner=FakeRunner(uv=False))

        assert harness.use_case.run() == 1

        assert harness.env_store.writes == []
        assert [
            payload
            for name, payload in harness.console.events
            if name == "finish"
        ] == []

    def test_env_file_is_written_privately_without_the_token(self, tmp_path):
        layout = SetupLayout.defaults(tmp_path, tmp_path / "custom.env")
        files = FakeFileSystem.repository(tmp_path, layout)
        console = FakeConsole(secrets=["hf_disk_secret"])
        runner = FakeRunner(whoami_results=[CommandResult(0, "alice")])
        env_store = DotEnvStore(tmp_path / "custom.env")
        harness = SetupHarness(
            tmp_path,
            env_file=tmp_path / "custom.env",
            console=console,
            runner=runner,
            files=files,
            env_store=env_store,
        )

        assert harness.use_case.run() == 0

        path = tmp_path / "custom.env"
        text = path.read_text(encoding="utf-8")
        assert "hf_disk_secret" not in text
        assert "HF_TOKEN" not in text
        assert "CYGNUS_EVAL_MATH_500='" in text
        keys = {
            line.split("=", 1)[0]
            for line in text.splitlines()
        }
        assert keys == set(self._expected_written_keys(layout))
        assert S_IMODE(path.stat().st_mode) == 0o600
        assert "hf_disk_secret" not in console.text
        assert [kind for kind, _, _ in runner.commands] == ["whoami"]
        assert runner.commands[0][2]["HF_TOKEN"] == "hf_disk_secret"
