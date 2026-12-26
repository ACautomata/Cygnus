import pytest

from cygnus.cli import main


def test_audit_health_help(capsys):
    with pytest.raises(SystemExit) as result:
        main(["audit", "health", "--help"])
    assert result.value.code == 0
    assert "--strict-evidence" in capsys.readouterr().out


def test_audit_information_state_help(capsys):
    with pytest.raises(SystemExit) as result:
        main(["audit", "information", "--help"])
    assert result.value.code == 0
    assert "--reward-comparison" in capsys.readouterr().out


def test_compare_health_protocols_help(capsys):
    with pytest.raises(SystemExit) as result:
        main(["audit", "health-protocols", "--help"])
    assert result.value.code == 0
    assert "--train-questions" in capsys.readouterr().out


def test_report_health_evidence_help(capsys):
    with pytest.raises(SystemExit) as result:
        main(["report", "health-evidence", "--help"])
    assert result.value.code == 0
    assert "--history-aggregate" in capsys.readouterr().out
