"""Interactive server setup wizard (``cygnus setup server``)."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Mapping, Sequence

from cygnus.adapters.setup_server import (
    ConsoleSetupPrompter,
    DotEnvStore,
    PathFileSystem,
    UvSetupRunner,
)
from cygnus.setup.model import DEFAULT_ENV_FILE_NAME
from cygnus.setup.repository import Console, EnvStore, FileSystem, SetupRunner
from cygnus.setup.use_case import SetupError, SetupServerUseCase

REPO_ROOT = Path(__file__).resolve().parents[2]


class SetupServerCommand:
    """Thin CLI shell wiring concrete adapters into the setup use case."""

    def __init__(
        self,
        *,
        console: Console | None = None,
        runner: SetupRunner | None = None,
        files: FileSystem | None = None,
        env_store: EnvStore | None = None,
        repo_root: Path | None = None,
        environ: Mapping[str, str] | None = None,
        home: Path | None = None,
    ) -> None:
        self.console = console
        self.runner = runner
        self.files = files
        self.env_store = env_store
        self.repo_root = Path(repo_root) if repo_root is not None else REPO_ROOT
        self.environ = environ
        self.home = home

    def resolve_env_file(self) -> Path:
        """Return ``ENV_FILE`` when set, otherwise the repo-root dotenv path."""

        values = os.environ if self.environ is None else self.environ
        override = values.get("ENV_FILE")
        if override:
            return Path(override)
        return self.repo_root / DEFAULT_ENV_FILE_NAME

    def run(self, argv: Sequence[str] | None = None) -> int:
        self.build_parser().parse_args(argv)
        env_file = self.resolve_env_file()
        console = self.console or ConsoleSetupPrompter()
        runner = self.runner or UvSetupRunner()
        files = self.files or PathFileSystem()
        env_store = self.env_store or DotEnvStore(env_file)
        use_case = SetupServerUseCase(
            console=console,
            runner=runner,
            files=files,
            env_store=env_store,
            repo_root=self.repo_root,
            env_file=env_file,
            home=self.home,
        )
        try:
            return use_case.run()
        except SetupError as error:
            print(f"ERROR: {error}", file=sys.stderr)
            return 1

    def build_parser(self) -> argparse.ArgumentParser:
        return argparse.ArgumentParser(
            prog="cygnus setup server",
            description=(
                "Interactively download and build the external models and "
                "datasets needed to run Cygnus on a server."
            ),
            epilog=(
                "Set ENV_FILE to choose where the wizard writes paths "
                f"(default: {DEFAULT_ENV_FILE_NAME} at the repository root); "
                "the HuggingFace token is never written to disk or logged."
            ),
        )


def main(argv: Sequence[str] | None = None) -> int:
    return SetupServerCommand().run(argv)


if __name__ == "__main__":
    raise SystemExit(main())
