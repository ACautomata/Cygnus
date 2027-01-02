"""Ports the setup use case depends on.

Concrete terminal, subprocess, filesystem, and dotenv implementations live in
``cygnus.adapters.setup_server``. The inner use case only talks to these
protocols, so tests drive the whole wizard through fakes without a terminal,
network, or child process.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Protocol, Sequence


@dataclass(frozen=True)
class CommandResult:
    """Result of one child process invocation."""

    returncode: int
    output: str = ""


class Console(Protocol):
    """Terminal prompts and progress output for the wizard."""

    def clear(self) -> None: ...

    def banner(self, title: str, stage_count: int) -> None: ...

    def stage(self, number: int, total: int, title: str) -> None: ...

    def say(self, message: str) -> None: ...

    def step(self, message: str) -> None: ...

    def note(self, message: str) -> None: ...

    def warn(self, message: str) -> None: ...

    def open_url(self, url: str) -> None: ...

    def ask(self, prompt: str) -> str: ...

    def ask_secret(self, prompt: str) -> str: ...

    def pause(self, prompt: str) -> None: ...

    def confirm(self, question: str) -> bool: ...

    def wrote_env(self, key: str, env_file: Path) -> None: ...

    def finish(
        self,
        env_file: Path,
        written_env: Sequence[str],
        skipped: Sequence[str],
    ) -> None: ...


class FileSystem(Protocol):
    """Filesystem checks and directory creation used by readiness rules."""

    def is_file(self, path: Path) -> bool: ...

    def is_directory(self, path: Path) -> bool: ...

    def ensure_directory(self, path: Path) -> None: ...


class EnvStore(Protocol):
    """Read/write access to the persisted setup environment file."""

    def read(self, key: str) -> str | None: ...

    def write(self, key: str, value: str) -> None: ...


class SetupRunner(Protocol):
    """Child processes and HuggingFace operations; the token only travels in env."""

    def has_uv(self) -> bool: ...

    def hf_whoami(self, env: Mapping[str, str]) -> CommandResult: ...

    def snapshot_download(
        self,
        repo_id: str,
        target: Path,
        env: Mapping[str, str],
    ) -> CommandResult: ...

    def save_dataset_test_split(
        self,
        repo_id: str,
        target: Path,
        env: Mapping[str, str],
    ) -> CommandResult: ...

    def run_command(
        self,
        argv: Sequence[str],
        env: Mapping[str, str],
    ) -> CommandResult: ...
