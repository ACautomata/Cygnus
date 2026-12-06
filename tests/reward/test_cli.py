from pathlib import Path

from cygnus.cli import main

ROOT = Path(__file__).resolve().parents[2]


def test_cli_scores_the_sample_rollouts(capsys):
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
