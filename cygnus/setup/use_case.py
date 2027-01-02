"""Interactive orchestration for the Cygnus server setup wizard.

The use case owns the seven stages, their order, the confirmation gates, and
every rule about skipping finished work. It never touches the terminal,
filesystem, or child processes directly; those come in through the ports in
``cygnus.setup.repository``.
"""

from __future__ import annotations

from pathlib import Path

from cygnus.setup.model import (
    DEFAULT_HF_ENDPOINT,
    EVAL_HUB_DATASETS,
    HF_MIRROR_ENDPOINT,
    LLAMA_MODEL,
    QWEN_MODEL,
    STAGE_COUNT,
    DatasetCommandBuilder,
    HuggingFaceEndpoint,
    ReadinessProbe,
    SetupLayout,
    SetupPathResolver,
)
from cygnus.setup.repository import (
    Console,
    EnvStore,
    FileSystem,
    SetupRunner,
)

REDACTED = "[REDACTED]"


class SetupError(RuntimeError):
    """The wizard could not finish; the message is safe to print."""


class HuggingFaceAccess:
    """The endpoint and in-memory token shared with child processes."""

    def __init__(self) -> None:
        self.endpoint = HuggingFaceEndpoint(DEFAULT_HF_ENDPOINT).value
        self._token = ""

    def set_endpoint(self, value: str) -> None:
        self.endpoint = HuggingFaceEndpoint(value).value

    def set_token(self, value: str) -> None:
        self._token = value

    def clear_token(self) -> None:
        self._token = ""

    @property
    def has_token(self) -> bool:
        return bool(self._token)

    def child_environment(self) -> dict[str, str]:
        env = {"HF_ENDPOINT": self.endpoint}
        if self._token:
            env["HF_TOKEN"] = self._token
        return env

    def redact(self, text: str) -> str:
        if self._token:
            return text.replace(self._token, REDACTED)
        return text


class SetupProgress:
    """Tracks the env keys written and the items left for a rerun."""

    def __init__(self) -> None:
        self._written: list[str] = []
        self._skipped: list[str] = []

    def record_written(self, key: str) -> None:
        self._written.append(key)

    def record_skipped(self, item: str) -> None:
        self._skipped.append(item)

    @property
    def written(self) -> tuple[str, ...]:
        return tuple(self._written)

    @property
    def skipped(self) -> tuple[str, ...]:
        return tuple(self._skipped)


class SetupServerUseCase:
    """Walk the human through preparing Cygnus' external models and datasets."""

    def __init__(
        self,
        *,
        console: Console,
        runner: SetupRunner,
        files: FileSystem,
        env_store: EnvStore,
        repo_root: Path,
        env_file: Path | None = None,
        home: Path | None = None,
    ) -> None:
        self.console = console
        self.runner = runner
        self.files = files
        self.env_store = env_store
        self.layout = SetupLayout.defaults(repo_root, env_file)
        self.home = Path(home) if home is not None else Path.home()
        self._access = HuggingFaceAccess()
        self._progress = SetupProgress()

    def run(self) -> int:
        try:
            self._open_banner()
            if not self._stage_environment():
                return 1
            self._stage_huggingface_access()
            self._stage_qwen()
            self._stage_llama()
            self._stage_training_data()
            self._stage_hotpotqa()
            self._stage_evaluation()
            self._finish()
            return 0
        except KeyboardInterrupt:
            self.console.warn("已中断；重新运行本命令可继续未完成的步骤。")
            return 130
        except SetupError as error:
            raise SetupError(self._redact(str(error))) from None
        except Exception as error:
            raise SetupError(self._redact(str(error))) from None
        finally:
            self._access.clear_token()

    # ── shared helpers ────────────────────────────────────────────────────

    def _open_banner(self) -> None:
        self.console.clear()
        self.console.banner("Cygnus 服务器数据与模型配置", STAGE_COUNT)
        self.console.pause("Ready to start?")

    def _open_stage(self, number: int, title: str) -> None:
        self.console.clear()
        self.console.stage(number, STAGE_COUNT, title)

    def _ask_value(self, key: str, prompt: str, default: str) -> str:
        current = self.env_store.read(key)
        suffix = " [Enter keeps current]" if current else ""
        answer = self.console.ask(f"{prompt}{suffix}")
        if answer:
            return answer
        if current:
            return current
        return default

    def _write_env(self, key: str, value: str) -> None:
        self.env_store.write(key, value)
        self._progress.record_written(key)
        self.console.wrote_env(key, self.layout.env_file)

    def _redact(self, text: str) -> str:
        return self._access.redact(text)

    def _child_env(self) -> dict[str, str]:
        return self._access.child_environment()

    def _report_output(self, output: str) -> None:
        sanitized = self._redact(output)
        for line in sanitized.splitlines():
            if line.strip():
                self.console.note(line.rstrip())

    def _execute_command(
        self,
        *,
        argv: tuple[str, ...],
        question: str,
        success: str,
        failure: str,
        skipped: str,
    ) -> None:
        if not self.console.confirm(question):
            self.console.note("已跳过。")
            self._progress.record_skipped(skipped)
            return
        result = self.runner.run_command(argv, self._child_env())
        self._report_output(result.output)
        if result.returncode == 0:
            self.console.note(success)
            return
        self.console.warn(failure)
        self._progress.record_skipped(skipped)

    # ── stage 1: environment and directories ─────────────────────────────

    def _stage_environment(self) -> bool:
        self._open_stage(1, "环境与目录")
        self.console.say("检查 uv 与仓库位置，并确定外部模型和数据集的存放目录。")
        self.console.step("检查 uv...")
        if not self.runner.has_uv():
            self.console.warn(
                "未找到 uv。请先安装 uv（https://docs.astral.sh/uv/），再重新运行本命令。"
            )
            return False
        if not (
            self.files.is_file(self.layout.repo_root / "pyproject.toml")
            and self.files.is_directory(self.layout.repo_root / "cygnus")
        ):
            self.console.warn(
                "请在 Cygnus 仓库根目录运行本命令（当前仓库位置："
                f"{self.layout.repo_root}）。"
            )
            return False
        self.console.note(f"uv 与仓库位置正常：{self.layout.repo_root}")

        self.console.say(
            f"外部模型与数据集目录会写入 {self.layout.env_file}，重跑时沿用。"
        )
        models_value = self._ask_value(
            "CYGNUS_MODELS_DIR",
            f"模型目录（默认：{self.layout.models_dir}）：",
            str(self.layout.models_dir),
        )
        resolver = SetupPathResolver(self.layout.repo_root, self.home)
        models_dir = resolver.resolve(models_value)
        data_value = self._ask_value(
            "CYGNUS_DATA_DIR",
            f"数据目录（默认：{self.layout.data_dir}）：",
            str(self.layout.data_dir),
        )
        data_dir = resolver.resolve(data_value)

        try:
            self.files.ensure_directory(models_dir)
            self.files.ensure_directory(data_dir)
        except OSError:
            self.console.warn(
                f"无法创建目录：{models_dir} 或 {data_dir}。请检查权限后重跑。"
            )
            return False

        self.layout = self.layout.with_directories(models_dir, data_dir)
        self._write_env("CYGNUS_MODELS_DIR", str(models_dir))
        self._write_env("CYGNUS_DATA_DIR", str(data_dir))
        self.console.note(f"模型目录：{models_dir}")
        self.console.note(f"数据目录：{data_dir}")
        return True

    # ── stage 2: HuggingFace access ──────────────────────────────────────

    def _stage_huggingface_access(self) -> None:
        self._open_stage(2, "HuggingFace 访问")
        self.console.say("设置 HuggingFace 端点与访问 token。")
        endpoint_prompt = (
            f"HF 端点（默认：{DEFAULT_HF_ENDPOINT}；中国大陆可用 "
            f"{HF_MIRROR_ENDPOINT}）："
        )
        endpoint_value = self._ask_value(
            "HF_ENDPOINT",
            endpoint_prompt,
            DEFAULT_HF_ENDPOINT,
        )
        self._access.set_endpoint(endpoint_value)
        self._write_env("HF_ENDPOINT", self._access.endpoint)
        self.console.note(f"HF_ENDPOINT={self._access.endpoint}")

        self.console.step(
            "打开 https://huggingface.co/settings/tokens ，创建一个 read token 并复制。"
        )
        self.console.open_url("https://huggingface.co/settings/tokens")
        self.console.step("在下方隐藏输入中粘贴 token；直接回车表示匿名访问。")
        self.console.note(
            "token 只保存在本次运行的进程环境中，"
            f"不写入 {self.layout.env_file} 或任何文件，本命令退出即消失。"
        )

        while True:
            self._access.set_token(
                self.console.ask_secret(
                    "HuggingFace token（留空=匿名）："
                ).strip()
            )
            if not self._access.has_token:
                self.console.note("使用匿名访问。")
                return
            result = self.runner.hf_whoami(self._child_env())
            if result.returncode == 0:
                output = self._redact(result.output).strip()
                lines = [
                    line.strip()
                    for line in output.splitlines()
                    if line.strip()
                ]
                username = lines[-1] if lines else "authenticated"
                self.console.note(f"token 校验通过：{username}")
                return
            self.console.warn(
                f"token 校验失败：{self._redact(result.output).strip()}"
            )
            if self.console.confirm(
                "仍以匿名方式继续？（选择 No 可重新输入 token）"
            ):
                self._access.clear_token()
                self.console.note("使用匿名访问。")
                return

    # ── stage 3: Qwen2.5-7B baseline model ───────────────────────────────

    def _stage_qwen(self) -> None:
        self._open_stage(3, f"模型：{QWEN_MODEL.repo_id}")
        target = self.layout.model_dir(QWEN_MODEL)
        self.console.say(f"训练基座模型 {QWEN_MODEL.repo_id} 将保存到：")
        self.console.note(str(target))
        if ReadinessProbe(self.files).is_model_ready(target):
            self.console.note("已存在 config.json，跳过下载。")
            return
        if not self.console.confirm(f"现在下载 {QWEN_MODEL.repo_id}？"):
            self.console.note("已跳过。")
            self._progress.record_skipped(f"下载 {QWEN_MODEL.repo_id}")
            return
        self.console.say("下载中，请稍候……")
        result = self.runner.snapshot_download(
            QWEN_MODEL.repo_id,
            target,
            self._child_env(),
        )
        if result.returncode == 0:
            self.console.note(f"已下载到 {target}。")
            return
        self._report_output(result.output)
        self.console.warn(
            f"下载 {QWEN_MODEL.repo_id} 失败。请检查网络、HF_ENDPOINT 与 token "
            "权限后重跑；已下载的分片会复用。"
        )
        self._progress.record_skipped(
            f"下载 {QWEN_MODEL.repo_id}（重跑本命令可重试）"
        )

    # ── stage 4: Llama judge model ────────────────────────────────────────

    def _stage_llama(self) -> None:
        self._open_stage(4, "模型：Llama-3.1-8B-Instruct（评测 judge）")
        target = self.layout.model_dir(LLAMA_MODEL)
        self.console.say(f"评测 LLM judge 模型 {LLAMA_MODEL.repo_id} 将保存到：")
        self.console.note(str(target))
        if ReadinessProbe(self.files).is_model_ready(target):
            self.console.note("已存在 config.json，跳过下载。")
            return
        if not self._access.has_token:
            self.console.warn(
                "当前为匿名访问；该模型是 gated，匿名下载通常会失败，"
                "建议接受许可后带 token 重跑。"
            )
        self.console.step("打开模型页并登录，接受 Llama 许可（gated model）。")
        self.console.open_url(f"https://huggingface.co/{LLAMA_MODEL.repo_id}")
        self.console.pause("接受许可后按 Enter 继续")
        if not self.console.confirm(f"现在下载 {LLAMA_MODEL.repo_id}？"):
            self.console.note("已跳过。")
            self._progress.record_skipped(f"下载 {LLAMA_MODEL.repo_id}")
            return
        self.console.say("下载中，请稍候……")
        result = self.runner.snapshot_download(
            LLAMA_MODEL.repo_id,
            target,
            self._child_env(),
        )
        if result.returncode == 0:
            self.console.note(f"已下载到 {target}。")
            return
        self._report_output(result.output)
        self.console.warn(
            f"下载 {LLAMA_MODEL.repo_id} 失败。请在模型页接受许可并确认 token "
            "有访问权限后重跑；已下载的分片会复用。"
        )
        self._progress.record_skipped(
            f"下载 {LLAMA_MODEL.repo_id}（重跑本命令可重试）"
        )

    # ── stage 5: Big-Math-Digits and the health slice ────────────────────

    def _stage_training_data(self) -> None:
        self._open_stage(5, "训练数据：Big-Math-Digits 与健康切片")
        layout = self.layout
        probe = ReadinessProbe(self.files)
        commands = DatasetCommandBuilder()
        self.console.say("生成 verl 所需的 parquet 训练数据与固定健康切片。")

        self.console.say(
            "Big-Math-Digits（prompt=gen，用于 GRPO 等）："
            f"{layout.big_math_digits_dir}"
        )
        if probe.is_parquet_ready(layout.big_math_digits_dir):
            self.console.note("已存在 train.parquet 与 test.parquet，跳过。")
        else:
            self._execute_command(
                argv=commands.big_math_digits(
                    layout.big_math_digits_dir,
                    "gen",
                ),
                question="现在构建 Big-Math-Digits (gen)？",
                success=f"已写入 {layout.big_math_digits_dir}。",
                failure=(
                    "构建 Big-Math-Digits (gen) 失败。请检查网络与 token 后重跑；"
                    "已完成的步骤会跳过。"
                ),
                skipped="构建 Big-Math-Digits (gen)",
            )

        self.console.say(
            "Big-Math-Digits（prompt=tabc，用于 RLCR）："
            f"{layout.big_math_digits_tabc_dir}"
        )
        if probe.is_parquet_ready(layout.big_math_digits_tabc_dir):
            self.console.note("已存在 train.parquet 与 test.parquet，跳过。")
        else:
            self._execute_command(
                argv=commands.big_math_digits(
                    layout.big_math_digits_tabc_dir,
                    "tabc",
                ),
                question="现在构建 Big-Math-Digits (tabc)？",
                success=f"已写入 {layout.big_math_digits_tabc_dir}。",
                failure=(
                    "构建 Big-Math-Digits (tabc) 失败。请检查网络与 token 后重跑；"
                    "已完成的步骤会跳过。"
                ),
                skipped="构建 Big-Math-Digits (tabc)",
            )

        self.console.say(
            f"固定健康切片（gen test 前 500 行）：{layout.health_slice_file}"
        )
        if probe.is_health_slice_ready(layout.health_slice_file):
            self.console.note("已存在，跳过。")
        elif not self.files.is_file(
            layout.big_math_digits_dir / "test.parquet"
        ):
            self.console.warn(
                f"缺少 {layout.big_math_digits_dir}/test.parquet，"
                "无法生成健康切片；完成 Big-Math-Digits (gen) 后重跑本命令。"
            )
            self._progress.record_skipped("构建健康切片")
        else:
            self._execute_command(
                argv=commands.health_slice(
                    layout.big_math_digits_dir / "test.parquet",
                    layout.health_slice_file,
                ),
                question="现在构建健康切片？",
                success=f"已写入 {layout.health_slice_file}。",
                failure="构建健康切片失败；请检查上方输出后重跑。",
                skipped="构建健康切片",
            )

    # ── stage 6: HotPotQA-Modified training data ─────────────────────────

    def _stage_hotpotqa(self) -> None:
        self._open_stage(6, "训练数据：HotPotQA-Modified")
        target = self.layout.hotpotqa_dir
        self.console.say("HotPotQA-Modified（mehuldamani/hotpot_qa）将保存到：")
        self.console.note(str(target))
        if ReadinessProbe(self.files).is_hotpotqa_ready(target):
            self.console.note("已存在 train/test parquet 与 manifest.json，跳过。")
            return
        self._execute_command(
            argv=DatasetCommandBuilder().hotpotqa(target),
            question=(
                "现在构建 HotPotQA-Modified 并校验完整规模"
                "（20,000 train / 500 test）？"
            ),
            success=f"已写入 {target}。",
            failure=(
                "构建 HotPotQA-Modified 失败。--validate-full 要求完整 "
                "20,000/500 行；请检查网络、token 与磁盘空间后重跑。"
            ),
            skipped="构建 HotPotQA-Modified",
        )

    # ── stage 7: evaluation datasets ─────────────────────────────────────

    def _stage_evaluation(self) -> None:
        self._open_stage(7, "评测数据集")
        layout = self.layout
        probe = ReadinessProbe(self.files)
        commands = DatasetCommandBuilder()
        self.console.say(
            f"论文评测数据（来自公开仓库 damanimehul/RLCR）：{layout.paper_eval_dir}"
        )
        if probe.is_paper_eval_ready(layout.paper_eval_dir):
            self.console.note("5 个 paper-eval 数据集已就绪，跳过。")
        else:
            self._execute_command(
                argv=commands.paper_eval_fetch(layout.paper_eval_dir),
                question=(
                    "现在从 GitHub 下载 paper-eval 的 5 个数据集"
                    "（gsm8k, gpqa, commonsenseqa, trivia, hotpot_qa_vanilla）？"
                ),
                success=f"已写入 {layout.paper_eval_dir}。",
                failure=(
                    "下载 paper-eval 失败。请检查能否访问 api.github.com 后重跑。"
                ),
                skipped="下载 paper-eval 评测数据",
            )

        for dataset in EVAL_HUB_DATASETS:
            target = layout.eval_dataset_dir(dataset)
            self.console.say(
                f"评测数据集 {dataset.repo_id}（test split，save_to_disk）→ {target}"
            )
            if probe.is_saved_dataset_ready(target):
                self.console.note("已存在 dataset_info.json 与 state.json，跳过。")
                continue
            if not self.console.confirm(
                f"现在下载 {dataset.repo_id} 的 test split？"
            ):
                self.console.note("已跳过。")
                self._progress.record_skipped(f"下载 {dataset.repo_id}")
                continue
            result = self.runner.save_dataset_test_split(
                dataset.repo_id,
                target,
                self._child_env(),
            )
            if result.returncode == 0:
                self.console.note(f"已保存到 {target}。")
                continue
            self._report_output(result.output)
            self.console.warn(
                f"下载 {dataset.repo_id} 失败。请检查网络、HF_ENDPOINT 与 token 后重跑。"
            )
            self._progress.record_skipped(f"下载 {dataset.repo_id}")

        for key, value in layout.evaluation_environment():
            self._write_env(key, value)

    # ── finish ────────────────────────────────────────────────────────────

    def _finish(self) -> None:
        self.console.finish(
            self.layout.env_file,
            self._progress.written,
            self._progress.skipped,
        )
        self.console.say("提示")
        self.console.say(
            f"配置已写入 {self.layout.env_file}。使用前在仓库根目录执行："
        )
        self.console.say(
            f'    set -a; source "{self.layout.env_file}"; set +a'
        )
        self.console.note(
            "评测/训练命令也可以直接传这些环境变量；"
            "paper-all-external.json 还需要自行设置"
        )
        self.console.note(
            "CYGNUS_EVAL_OUTPUT_ROOT 与三个 Cygnus checkpoint 变量（不在本向导范围）。"
        )
        self.console.note(
            f"HF_TOKEN 不会写入 {self.layout.env_file}；"
            "访问 gated 模型时请在当前 shell 中自行 export HF_TOKEN。"
        )
