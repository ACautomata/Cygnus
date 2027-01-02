import subprocess
from pathlib import Path

from cygnus.adapters import setup_server as setup_adapters
from cygnus.adapters.setup_server import UvSetupRunner

TOKEN = "hf_adapter_secret_token"


class RecordingRun:
    """Records subprocess.run calls and either returns or raises."""

    def __init__(self, result=None, error=None):
        self.result = result
        self.error = error
        self.calls: list[tuple[list[str], dict]] = []

    def __call__(self, argv, **kwargs):
        self.calls.append((list(argv), kwargs))
        if self.error is not None:
            raise self.error
        return self.result


class TestUvSetupRunner:
    def test_token_stays_out_of_argv_and_is_redacted_in_output(
        self,
        monkeypatch,
    ):
        token = "hf_argv_secret_token"
        recorder = RecordingRun(
            result=subprocess.CompletedProcess(
                ["uv"],
                0,
                stdout=f"stdout {token}",
                stderr=f"stderr {token}",
            )
        )
        monkeypatch.setattr(
            setup_adapters.subprocess,
            "run",
            recorder,
        )
        monkeypatch.setenv("HF_TOKEN", "parent-token")
        monkeypatch.setenv("HF_ENDPOINT", "https://parent-endpoint")

        result = UvSetupRunner().snapshot_download(
            "Qwen/Qwen2.5-7B",
            Path("/models/qwen"),
            {
                "HF_ENDPOINT": "https://hf-mirror.com",
                "HF_TOKEN": token,
            },
        )

        assert result.returncode == 0
        assert result.output == "stdout [REDACTED]stderr [REDACTED]"
        argv, kwargs = recorder.calls[0]
        assert token not in " ".join(argv)
        assert argv == [
            "uv",
            "run",
            "--with",
            "huggingface_hub",
            "python",
            "-",
            "Qwen/Qwen2.5-7B",
            "/models/qwen",
        ]
        assert kwargs["env"]["HF_TOKEN"] == token
        assert kwargs["env"]["HF_ENDPOINT"] == "https://hf-mirror.com"
        assert kwargs["input"] == setup_adapters.SNAPSHOT_DOWNLOAD_SCRIPT

    def test_anonymous_child_drops_inherited_hf_token(self, monkeypatch):
        recorder = RecordingRun(
            result=subprocess.CompletedProcess(
                ["echo"],
                0,
                stdout="ok\n",
                stderr="",
            )
        )
        monkeypatch.setattr(
            setup_adapters.subprocess,
            "run",
            recorder,
        )
        monkeypatch.setenv("HF_TOKEN", "parent-token")
        monkeypatch.setenv("HF_ENDPOINT", "https://parent-endpoint")

        result = UvSetupRunner().run_command(
            ["echo", "hi"],
            {"HF_ENDPOINT": "https://hf-mirror.com"},
        )

        assert result.returncode == 0
        assert result.output == "ok\n"
        argv, kwargs = recorder.calls[0]
        assert argv == ["echo", "hi"]
        assert kwargs["input"] is None
        assert "HF_TOKEN" not in kwargs["env"]
        assert kwargs["env"]["HF_ENDPOINT"] == "https://hf-mirror.com"

    def test_oserror_message_is_redacted(self, monkeypatch):
        token = "hf_oserror_secret_token"
        recorder = RecordingRun(
            error=OSError(f"spawn failed for {token}")
        )
        monkeypatch.setattr(
            setup_adapters.subprocess,
            "run",
            recorder,
        )

        result = UvSetupRunner().save_dataset_test_split(
            "HuggingFaceH4/MATH-500",
            Path("/data/eval/MATH-500"),
            {
                "HF_ENDPOINT": "https://hf-mirror.com",
                "HF_TOKEN": token,
            },
        )

        assert result.returncode == 127
        assert result.output == "spawn failed for [REDACTED]"
        assert token not in result.output
