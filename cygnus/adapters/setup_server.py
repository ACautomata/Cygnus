"""Concrete terminal, subprocess, and dotenv adapters for the setup wizard."""

from __future__ import annotations

import getpass
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Mapping, Sequence, TextIO

from cygnus.setup.repository import CommandResult

BOLD = "\033[1m"
DIM = "\033[2m"
RESET = "\033[0m"
BLUE = "\033[34m"
GREEN = "\033[32m"
YELLOW = "\033[33m"

WHOAMI_SCRIPT = """\
from huggingface_hub import HfApi

user = HfApi().whoami()
print(user.get("name") or "authenticated")
"""

SNAPSHOT_DOWNLOAD_SCRIPT = """\
import os
import sys
from pathlib import Path

from huggingface_hub import snapshot_download

repo_id = sys.argv[1]
target = Path(sys.argv[2])
target.mkdir(parents=True, exist_ok=True)
token = os.environ.get("HF_TOKEN") or False
snapshot_download(repo_id=repo_id, local_dir=str(target), token=token)
print(f"downloaded {repo_id} -> {target}")
"""

SAVE_DATASET_SCRIPT = """\
import os
import shutil
import sys
from pathlib import Path

from datasets import load_dataset

repo_id = sys.argv[1]
target = Path(sys.argv[2])
if target.exists():
    shutil.rmtree(target)
token = os.environ.get("HF_TOKEN") or False
dataset = load_dataset(repo_id, split="test", token=token)
dataset.save_to_disk(str(target))
print(f"saved {repo_id} test -> {target}")
"""


class ConsoleSetupPrompter:
    """Print wizard progress and read visible or hidden input from a terminal."""

    def __init__(
        self,
        stream: TextIO | None = None,
        error_stream: TextIO | None = None,
    ) -> None:
        self.stream = stream if stream is not None else sys.stdout
        self.error_stream = error_stream if error_stream is not None else sys.stderr
        self._color = self._supports_color()

    def _supports_color(self) -> bool:
        if os.environ.get("NO_COLOR"):
            return False
        if not getattr(self.stream, "isatty", lambda: False)():
            return False
        return os.environ.get("TERM", "") != "dumb"

    def _style(self, code: str, text: str) -> str:
        if not self._color:
            return text
        return f"{code}{text}{RESET}"

    def _line(self, text: str = "") -> None:
        print(text, file=self.stream, flush=True)

    def clear(self) -> None:
        if getattr(self.stream, "isatty", lambda: False)() and os.environ.get(
            "TERM", ""
        ) != "dumb":
            self.stream.write("\033[2J\033[3J\033[H")
            self.stream.flush()

    def banner(self, title: str, stage_count: int) -> None:
        self._line()
        self._line(self._style(f"{BOLD}{BLUE}", f"  {title}"))
        self._line(self._style(DIM, f"  {stage_count} stages"))
        self._line()
        self._line(
            self._style(
                DIM,
                "  You drive the browser; this wizard tells you exactly what to do and\n"
                "  captures the values you copy back. Stop any time with Ctrl-C and re-run\n"
                "  later, since it remembers values already saved.",
            )
        )

    def stage(self, number: int, total: int, title: str) -> None:
        self._line()
        self._line(
            self._style(
                f"{BOLD}{BLUE}",
                f"▸ Stage {number}/{total} · {title}",
            )
        )

    def say(self, message: str) -> None:
        self._line(f"  {message}")

    def step(self, message: str) -> None:
        self._line(f"  {self._style(BLUE, '•')} {message}")

    def note(self, message: str) -> None:
        self._line(f"  {self._style(DIM, message)}")

    def warn(self, message: str) -> None:
        self._line(f"  {self._style(YELLOW, f'⚠ {message}')}")

    def open_url(self, url: str) -> None:
        self._line(f"  {self._style(GREEN, '↗ opening')} {url}")
        for command in ("wslview", "explorer.exe", "xdg-open", "open"):
            if shutil.which(command) is None:
                continue
            try:
                completed = subprocess.run(
                    [command, url],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    check=False,
                )
                if completed.returncode != 0:
                    self.warn(
                        f"couldn't open a browser, so visit it manually: {url}"
                    )
            except OSError:
                self.warn(f"couldn't open a browser, so visit it manually: {url}")
            return
        self.warn(f"couldn't open a browser, so visit it manually: {url}")

    def ask(self, prompt: str) -> str:
        try:
            return input(f"  {self._style(BOLD, prompt)} ")
        except EOFError:
            return ""

    def ask_secret(self, prompt: str) -> str:
        try:
            return getpass.getpass(f"  {self._style(BOLD, prompt)} ")
        except EOFError:
            return ""

    def pause(self, prompt: str) -> None:
        try:
            input(f"  {self._style(DIM, prompt)} ")
        except EOFError:
            pass

    def confirm(self, question: str) -> bool:
        try:
            reply = input(
                f"  {self._style(YELLOW, f'? {question} [y/N]')} "
            )
        except EOFError:
            return False
        return reply.startswith(("y", "Y"))

    def wrote_env(self, key: str, env_file: Path) -> None:
        self._line(
            f"  {self._style(GREEN, '✓ wrote')} {key} → {env_file}"
        )

    def finish(
        self,
        env_file: Path,
        written_env: Sequence[str],
        skipped: Sequence[str],
    ) -> None:
        self.clear()
        self._line()
        self._line(self._style(f"{BOLD}{GREEN}", "  ✓ Setup complete"))
        if written_env:
            self.note(
                f"wrote {len(written_env)} value(s) to {env_file}: "
                f"{' '.join(written_env)}"
            )
        if skipped:
            self._line()
            self.warn("still to do by hand:")
            for item in skipped:
                self.note(f"  - {item}")
        self._line()


class PathFileSystem:
    """Filesystem checks backed by ``pathlib``."""

    def is_file(self, path: Path) -> bool:
        return Path(path).is_file()

    def is_directory(self, path: Path) -> bool:
        return Path(path).is_dir()

    def ensure_directory(self, path: Path) -> None:
        Path(path).mkdir(parents=True, exist_ok=True)


class DotEnvStore:
    """Idempotent ``KEY='VALUE'`` upserts for the setup env file.

    New files are created at mode 0600; existing files keep their mode and
    symlinks are written through.
    """

    def __init__(self, path: Path) -> None:
        self.path = Path(path)

    def read(self, key: str) -> str | None:
        if not self.path.is_file():
            return None
        try:
            lines = self.path.read_text(encoding="utf-8").splitlines()
        except OSError:
            return None
        prefix = f"{key}="
        value: str | None = None
        for line in lines:
            if line.startswith(prefix):
                value = line[len(prefix):]
        if value is None:
            return None
        if len(value) >= 2 and value[0] == "'" and value[-1] == "'":
            return value[1:-1].replace("'\\''", "'")
        if len(value) >= 2 and value[0] == '"' and value[-1] == '"':
            inner = value[1:-1]
            if any(character in inner for character in ("\\", "$", '"')):
                return None
            return inner
        return value

    def write(self, key: str, value: str) -> None:
        escaped = value.replace("'", "'\\''")
        new_line = f"{key}='{escaped}'"
        lines: list[str] = []
        if self.path.exists():
            lines = self.path.read_text(encoding="utf-8").splitlines()
        kept = [line for line in lines if not line.startswith(f"{key}=")]
        kept.append(new_line)
        content = "\n".join(kept) + "\n"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        descriptor = os.open(
            self.path,
            os.O_WRONLY | os.O_CREAT | os.O_TRUNC,
            0o600,
        )
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(content)


class UvSetupRunner:
    """Run the existing uv commands and HuggingFace snippets via subprocess.

    The HuggingFace token only travels in the child environment; it never
    appears in argv. Child output is redacted before it is returned, and the
    parent process' own environment is never mutated.
    """

    def has_uv(self) -> bool:
        return shutil.which("uv") is not None

    def hf_whoami(self, env: Mapping[str, str]) -> CommandResult:
        return self._run(
            ["uv", "run", "--with", "huggingface_hub", "python", "-"],
            env,
            script=WHOAMI_SCRIPT,
        )

    def snapshot_download(
        self,
        repo_id: str,
        target: Path,
        env: Mapping[str, str],
    ) -> CommandResult:
        return self._run(
            [
                "uv",
                "run",
                "--with",
                "huggingface_hub",
                "python",
                "-",
                repo_id,
                str(target),
            ],
            env,
            script=SNAPSHOT_DOWNLOAD_SCRIPT,
        )

    def save_dataset_test_split(
        self,
        repo_id: str,
        target: Path,
        env: Mapping[str, str],
    ) -> CommandResult:
        return self._run(
            [
                "uv",
                "run",
                "--with",
                "datasets",
                "--with",
                "huggingface_hub",
                "python",
                "-",
                repo_id,
                str(target),
            ],
            env,
            script=SAVE_DATASET_SCRIPT,
        )

    def run_command(
        self,
        argv: Sequence[str],
        env: Mapping[str, str],
    ) -> CommandResult:
        return self._run(argv, env)

    @staticmethod
    def _environment(overrides: Mapping[str, str]) -> dict[str, str]:
        child = os.environ.copy()
        child.pop("HF_TOKEN", None)
        child.pop("HF_ENDPOINT", None)
        child.update(overrides)
        return child

    @staticmethod
    def _redact(text: str, env: Mapping[str, str]) -> str:
        token = env.get("HF_TOKEN")
        if token:
            return text.replace(token, "[REDACTED]")
        return text

    def _run(
        self,
        argv: Sequence[str],
        env: Mapping[str, str],
        script: str | None = None,
    ) -> CommandResult:
        try:
            completed = subprocess.run(
                list(argv),
                input=script,
                env=self._environment(env),
                capture_output=True,
                text=True,
                errors="replace",
                check=False,
            )
        except OSError as error:
            return CommandResult(127, self._redact(str(error), env))
        output = (completed.stdout or "") + (completed.stderr or "")
        return CommandResult(
            completed.returncode,
            self._redact(output, env),
        )
