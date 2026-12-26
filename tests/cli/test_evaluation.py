import pytest

from cygnus.cli import main


class TestEvaluation:
    @pytest.mark.parametrize(
        ("command", "option"),
        [
            ("math", "--datasets"),
            ("hotpotqa", "--run-dir"),
            ("paired-confidence", "--saved-training-solve"),
            ("prompt-comparison", "--judge-base-url"),
            ("compare-paper", "--result"),
        ],
    )
    def test_help(self, command, option, capsys):
        with pytest.raises(SystemExit) as result:
            main(["eval", command, "--help"])
        assert result.value.code == 0
        assert option in capsys.readouterr().out

    def test_reusing_a_training_solve_requires_a_key(self, capsys):
        with pytest.raises(SystemExit) as result:
            main(
                [
                    "eval",
                    "paired-confidence",
                    "--model",
                    "base",
                    "--saved-training-solve",
                    "rollouts.jsonl",
                ]
            )
        assert result.value.code == 2
        assert "--saved-solve-key" in capsys.readouterr().err
