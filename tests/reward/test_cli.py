from pathlib import Path

from cygnus.cli import main
import unittest
import contextlib
import io
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]


class StreamCapture:
    """Capture Python-level stdout and stderr for TestCase assertions."""

    def __init__(self):
        self.out_buffer = io.StringIO()
        self.err_buffer = io.StringIO()
        self._stack = contextlib.ExitStack()
        self._stack.enter_context(contextlib.redirect_stdout(self.out_buffer))
        self._stack.enter_context(contextlib.redirect_stderr(self.err_buffer))

    def close(self):
        self._stack.close()

    def readouterr(self):
        out = self.out_buffer.getvalue()
        err = self.err_buffer.getvalue()
        self.out_buffer.seek(0)
        self.out_buffer.truncate(0)
        self.err_buffer.seek(0)
        self.err_buffer.truncate(0)
        return SimpleNamespace(out=out, err=err)


class TestRewardCli(unittest.TestCase):

    def _capsys(self):
        cap = StreamCapture()
        self.addCleanup(cap.close)
        return cap

    def test_cli_scores_the_sample_rollouts(self):
        capsys = self._capsys()
        exit_code = main(
            [
                "--rollouts",
                str(ROOT / "examples" / "rubric-rlcr-rollouts.jsonl"),
                "--scorer",
                str(ROOT / "examples" / "scripted-scorer.json"),
            ]
        )

        assert exit_code == 0
        output = capsys.readouterr().out
        assert "rollout r1 reward=" in output
        assert "format=1" in output
        assert "outcome=1" in output
        assert "parse_status=reasked_success" in output
        assert "calibration n=" in output
        assert "AUROC=" in output
