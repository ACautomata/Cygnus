import tomllib
from pathlib import Path

import pytest

from cygnus.cli import main
from cygnus.cli import setup_server as setup_cli
from cygnus.cli.setup_server import SetupServerCommand
from cygnus.setup.model import SetupLayout
from cygnus.setup.repository import CommandResult
from tests.setup.fakes import FakeConsole, FakeFileSystem, FakeRunner

ROOT = Path(__file__).resolve().parents[2]


class RecordingSetupRun:
    """Records routed argv while standing in for the command's run method."""

    def __init__(self) -> None:
        self.calls: list[list[str] | None] = []

    def run(self, argv=None) -> int:
        self.calls.append(list(argv) if argv is not None else None)
        return 0


class TestSetupServerRouting:
    def test_setup_group_help_lists_server(self, capsys):
        with pytest.raises(SystemExit) as result:
            main(["setup", "--help"])

        assert result.value.code == 0
        assert "server" in capsys.readouterr().out

    def test_setup_server_help_documents_env_file(self, capsys):
        with pytest.raises(SystemExit) as result:
            main(["setup", "server", "--help"])

        assert result.value.code == 0
        out = capsys.readouterr().out
        assert "cygnus setup server" in out
        assert "ENV_FILE" in out

    def test_setup_server_route_invokes_command(self, monkeypatch):
        recorder = RecordingSetupRun()
        monkeypatch.setattr(
            setup_cli.SetupServerCommand,
            "run",
            recorder.run,
        )

        assert main(["setup", "server"]) == 0
        assert recorder.calls == [[]]

    def test_poe_task_dispatches_to_cli(self):
        tasks = tomllib.loads(
            (ROOT / "pyproject.toml").read_text(encoding="utf-8")
        )["tool"]["poe"]["tasks"]

        assert tasks["setup-server"] == "python -m cygnus.cli setup server"


class TestSetupServerCommand:
    def test_env_file_path_prefers_override(self, tmp_path):
        default_command = SetupServerCommand(
            repo_root=tmp_path,
            environ={},
        )
        override_command = SetupServerCommand(
            repo_root=tmp_path,
            environ={"ENV_FILE": "/tmp/custom.env"},
        )

        assert default_command.resolve_env_file() == (
            tmp_path / ".cygnus-setup.env"
        )
        assert override_command.resolve_env_file() == Path(
            "/tmp/custom.env"
        )

    def test_command_wires_env_file_override_and_keeps_token_off_disk(
        self,
        tmp_path,
    ):
        layout = SetupLayout.defaults(tmp_path, tmp_path / "from-env.env")
        files = FakeFileSystem.repository(tmp_path, layout)
        token = "hf_cli_secret"
        console = FakeConsole(secrets=[token])
        runner = FakeRunner(whoami_results=[CommandResult(0, "alice")])
        command = SetupServerCommand(
            console=console,
            runner=runner,
            files=files,
            repo_root=tmp_path,
            environ={"ENV_FILE": str(tmp_path / "from-env.env")},
        )

        assert command.run([]) == 0

        path = tmp_path / "from-env.env"
        text = path.read_text(encoding="utf-8")
        assert "CYGNUS_EVAL_MATH_500='" in text
        assert token not in text
        assert "HF_TOKEN" not in text
        assert token not in console.text
        assert [kind for kind, _, _ in runner.commands] == ["whoami"]
        assert runner.commands[0][2]["HF_TOKEN"] == token

    def test_command_prints_redacted_setup_error_and_returns_one(
        self,
        tmp_path,
        capsys,
    ):
        token = "hf_cli_error_secret"
        files = FakeFileSystem.repository(tmp_path)
        console = FakeConsole(secrets=[token], confirms=[True])
        runner = FakeRunner(
            errors={
                "snapshot_download": RuntimeError(
                    f"download failed for {token}"
                )
            }
        )
        command = SetupServerCommand(
            console=console,
            runner=runner,
            files=files,
            repo_root=tmp_path,
            environ={"ENV_FILE": str(tmp_path / "custom.env")},
        )

        assert command.run([]) == 1

        captured = capsys.readouterr()
        assert "download failed for [REDACTED]" in captured.err
        assert token not in captured.err
        assert token not in captured.out
        assert token not in console.text
        assert token not in (tmp_path / "custom.env").read_text(
            encoding="utf-8"
        )
