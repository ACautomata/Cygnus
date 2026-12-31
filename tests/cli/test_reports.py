import pytest

from cygnus.cli import main


class TestReportCommands:
    @pytest.mark.parametrize(("command", "option"), [
        ("report rubric-rlcr", "--protocol-evidence"),
        ("report hotpotqa", "--publish-location"),
        ("report paired-confidence", "--json-output"),
        ("report prompt-comparison", "--summary"),
        ("summarize reward-diagnostics", "directory"),
        ("summarize scoring-costs", "metrics"),
        ("summarize deferred-scoring", "directory"),
    ])
    def test_command_options(self, command, option, capsys):
        with pytest.raises(SystemExit) as result:
            main([*command.split(), "--help"])
        assert result.value.code == 0
        assert option in capsys.readouterr().out
