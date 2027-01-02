"""In-memory ports and test fixtures for the server setup wizard."""

from __future__ import annotations

from pathlib import Path

from cygnus.setup.model import (
    EVAL_HUB_DATASETS,
    PAPER_EVAL_DATASETS,
    SetupLayout,
)
from cygnus.setup.repository import CommandResult
from cygnus.setup.use_case import SetupServerUseCase


class FakeConsole:
    """Records every prompt/output event and replays queued answers."""

    def __init__(self, *, answers=(), secrets=(), confirms=()):
        self.answers = list(answers)
        self.secrets = list(secrets)
        self._confirms = list(confirms)
        self.events: list[tuple[str, object]] = []
        self.transcript: list[str] = []

    def _record(self, name: str, payload: object = None) -> None:
        self.events.append((name, payload))
        self.transcript.append(f"{name}: {payload}")

    def _emit(self, name: str, message: str) -> None:
        self._record(name, message)

    def clear(self) -> None:
        self._record("clear")

    def banner(self, title: str, stage_count: int) -> None:
        self._emit("banner", f"{title}|{stage_count}")

    def stage(self, number: int, total: int, title: str) -> None:
        self._emit("stage", f"{number}/{total} {title}")

    def say(self, message: str) -> None:
        self._emit("say", message)

    def step(self, message: str) -> None:
        self._emit("step", message)

    def note(self, message: str) -> None:
        self._emit("note", message)

    def warn(self, message: str) -> None:
        self._emit("warn", message)

    def open_url(self, url: str) -> None:
        self._emit("open_url", url)

    def ask(self, prompt: str) -> str:
        self._emit("ask", prompt)
        return self.answers.pop(0) if self.answers else ""

    def ask_secret(self, prompt: str) -> str:
        self._emit("ask_secret", prompt)
        return self.secrets.pop(0) if self.secrets else ""

    def pause(self, prompt: str) -> None:
        self._emit("pause", prompt)

    def confirm(self, question: str) -> bool:
        self._emit("confirm", question)
        return self._confirms.pop(0) if self._confirms else False

    def wrote_env(self, key: str, env_file: Path) -> None:
        self._record("wrote_env", f"{key} -> {env_file}")

    def finish(self, env_file: Path, written_env, skipped) -> None:
        self._record(
            "finish",
            (str(env_file), tuple(written_env), tuple(skipped)),
        )

    @property
    def text(self) -> str:
        return "\n".join(self.transcript)

    def stages(self) -> list[str]:
        return [
            str(payload)
            for name, payload in self.events
            if name == "stage"
        ]

    def confirmed_questions(self) -> list[str]:
        return [
            str(payload)
            for name, payload in self.events
            if name == "confirm"
        ]


class FakeFileSystem:
    """Filesystem double backed by explicit path sets."""

    def __init__(self, *, files=(), directories=()):
        self.files = {Path(path) for path in files}
        self.directories = {Path(path) for path in directories}
        self.created: list[Path] = []
        self.fail_directories: set[Path] = set()

    @classmethod
    def repository(
        cls,
        repo_root: Path,
        ready_layout: SetupLayout | None = None,
    ) -> "FakeFileSystem":
        """A fake repo with markers, optionally all wizard outputs ready."""

        root = Path(repo_root)
        files = cls(
            files=[root / "pyproject.toml"],
            directories=[root / "cygnus"],
        )
        if ready_layout is not None:
            files.add_ready_outputs(ready_layout)
        return files

    def add_ready_outputs(self, layout: SetupLayout) -> None:
        """Add every readiness marker the wizard checks."""

        self.add_file(layout.qwen_dir / "config.json")
        self.add_file(layout.llama_dir / "config.json")
        for directory in (
            layout.big_math_digits_dir,
            layout.big_math_digits_tabc_dir,
        ):
            self.add_file(directory / "train.parquet")
            self.add_file(directory / "test.parquet")
        self.add_file(layout.health_slice_file)
        for name in ("train.parquet", "test.parquet", "manifest.json"):
            self.add_file(layout.hotpotqa_dir / name)
        for name in PAPER_EVAL_DATASETS:
            self.add_file(layout.paper_eval_dir / name / "dataset_dict.json")
            self.add_file(
                layout.paper_eval_dir
                / name
                / "test"
                / "data-00000-of-00001.arrow"
            )
        for dataset in EVAL_HUB_DATASETS:
            target = layout.eval_dataset_dir(dataset)
            self.add_file(target / "dataset_info.json")
            self.add_file(target / "state.json")

    def add_file(self, path: Path) -> None:
        self.files.add(Path(path))

    def add_directory(self, path: Path) -> None:
        self.directories.add(Path(path))

    def is_file(self, path: Path) -> bool:
        return Path(path) in self.files

    def is_directory(self, path: Path) -> bool:
        return Path(path) in self.directories

    def ensure_directory(self, path: Path) -> None:
        if Path(path) in self.fail_directories:
            raise OSError("permission denied")
        self.directories.add(Path(path))
        self.created.append(Path(path))


class FakeEnvStore:
    """In-memory env store that records every write."""

    def __init__(self, values=None):
        self.values = dict(values or {})
        self.writes: list[tuple[str, str]] = []

    def read(self, key: str) -> str | None:
        return self.values.get(key)

    def write(self, key: str, value: str) -> None:
        self.values[key] = value
        self.writes.append((key, value))


class FakeRunner:
    """Records child-process calls and returns queued results."""

    def __init__(
        self,
        *,
        uv: bool = True,
        results=(),
        whoami_results=(),
        errors=None,
    ):
        self.uv_available = uv
        self.results = list(results)
        self.whoami_results = list(whoami_results)
        self.errors = dict(errors or {})
        self.commands: list[tuple[str, tuple, dict[str, str]]] = []

    def _record(self, kind: str, args: tuple, env) -> None:
        self.commands.append((kind, tuple(args), dict(env)))

    def _next_result(self, default):
        if self.results:
            return self.results.pop(0)
        return default

    def has_uv(self) -> bool:
        return self.uv_available

    def hf_whoami(self, env) -> CommandResult:
        self._record("whoami", (), env)
        if "whoami" in self.errors:
            raise self.errors["whoami"]
        if self.whoami_results:
            return self.whoami_results.pop(0)
        return CommandResult(0, "fakeuser\n")

    def snapshot_download(
        self,
        repo_id: str,
        target: Path,
        env,
    ) -> CommandResult:
        self._record("snapshot_download", (repo_id, str(target)), env)
        if "snapshot_download" in self.errors:
            raise self.errors["snapshot_download"]
        return self._next_result(CommandResult(0, ""))

    def save_dataset_test_split(
        self,
        repo_id: str,
        target: Path,
        env,
    ) -> CommandResult:
        self._record("save_dataset_test_split", (repo_id, str(target)), env)
        if "save_dataset_test_split" in self.errors:
            raise self.errors["save_dataset_test_split"]
        return self._next_result(CommandResult(0, ""))

    def run_command(self, argv, env) -> CommandResult:
        self._record("run_command", tuple(argv), env)
        if "run_command" in self.errors:
            raise self.errors["run_command"]
        return self._next_result(CommandResult(0, ""))


class SetupHarness:
    """Assembles a use case with the in-memory ports."""

    def __init__(
        self,
        repo_root: Path,
        *,
        env_file: Path | None = None,
        console: FakeConsole | None = None,
        runner: FakeRunner | None = None,
        files: FakeFileSystem | None = None,
        env_store: FakeEnvStore | None = None,
        home: Path | None = None,
    ) -> None:
        root = Path(repo_root)
        resolved_env_file = (
            Path(env_file)
            if env_file is not None
            else root / ".cygnus-setup.env"
        )
        self.console = console if console is not None else FakeConsole()
        self.runner = runner if runner is not None else FakeRunner()
        self.files = (
            files if files is not None else FakeFileSystem.repository(root)
        )
        self.env_store = (
            env_store if env_store is not None else FakeEnvStore()
        )
        self.repo_root = root
        self.env_file = resolved_env_file
        self.use_case = SetupServerUseCase(
            console=self.console,
            runner=self.runner,
            files=self.files,
            env_store=self.env_store,
            repo_root=root,
            env_file=resolved_env_file,
            home=home if home is not None else Path("/home/tester"),
        )
