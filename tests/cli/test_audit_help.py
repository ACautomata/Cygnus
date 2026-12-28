import unittest
import contextlib
import io
from types import SimpleNamespace
import pytest

from cygnus.cli import main


class StreamCapture:
    """Capture Python-level sys.stdout and sys.stderr for TestCase assertions."""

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


class TestAuditHelp(unittest.TestCase):
    def _capsys(self):
        cap = StreamCapture()
        self.addCleanup(cap.close)
        return cap

    def test_audit_health_help(self):
        capsys = self._capsys()
        with pytest.raises(SystemExit) as result:
            main(["audit", "health", "--help"])
        assert result.value.code == 0
        assert "--strict-evidence" in capsys.readouterr().out

    def test_audit_information_state_help(self):
        capsys = self._capsys()
        with pytest.raises(SystemExit) as result:
            main(["audit", "information", "--help"])
        assert result.value.code == 0
        assert "--reward-comparison" in capsys.readouterr().out

    def test_compare_health_protocols_help(self):
        capsys = self._capsys()
        with pytest.raises(SystemExit) as result:
            main(["audit", "health-protocols", "--help"])
        assert result.value.code == 0
        assert "--train-questions" in capsys.readouterr().out

    def test_report_health_evidence_help(self):
        capsys = self._capsys()
        with pytest.raises(SystemExit) as result:
            main(["report", "health-evidence", "--help"])
        assert result.value.code == 0
        assert "--history-aggregate" in capsys.readouterr().out
