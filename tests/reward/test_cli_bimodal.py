"""The command-line demo with the bimodal shape and its configuration."""

from pathlib import Path

import pytest

from cygnus.cli import main

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = [
    "--rollouts",
    str(ROOT / "examples" / "rubric-rlcr-rollouts.jsonl"),
    "--scorer",
    str(ROOT / "examples" / "scripted-scorer.json"),
]


def test_cli_scores_the_sample_rollouts_with_the_bimodal_shape(capsys):
    exit_code = main(EXAMPLES + ["--reward-shape", "bimodal"])

    assert exit_code == 0
    output = capsys.readouterr().out
    assert "rollout r1 reward=" in output
    assert "format=1" in output
    assert "outcome=1" in output
    assert "parse_status=reasked_success" in output
    assert "calibration n=" in output
    assert "AUROC=" in output
    assert "shape=bimodal" in output
    assert "reward_shape=bimodal" in output
    assert "tau=0.200" in output


def test_cli_shows_the_four_corner_rewards_and_the_gate(capsys):
    main(EXAMPLES + ["--reward-shape", "bimodal"])

    output = capsys.readouterr().out
    assert "rollout r1 reward=1.459" in output
    assert "gate=0.949" in output
    assert "rollout r2 reward=0.207" in output
    assert "gate=0.874" in output
    assert "rollout r4 reward=1.482" in output
    assert "rollout r5 reward=1.143" in output


def test_cli_tau_from_the_command_line_reaches_the_gate(capsys):
    main(EXAMPLES + ["--reward-shape", "bimodal", "--reward-tau", "0.3"])

    output = capsys.readouterr().out
    assert "tau=0.300" in output
    assert "rollout r1 reward=1.442" in output
    assert "gate=0.927" in output


def test_cli_defaults_to_the_paper_shape(capsys):
    main(EXAMPLES)

    output = capsys.readouterr().out
    assert "shape=paper" in output
    assert "gate=n/a" in output
    assert "shape_term=n/a" in output
    assert "reward_shape=paper" in output
    assert "tau=0.200" in output
    assert "rollout r1 reward=1.459" not in output


def test_cli_rejects_bimodal_without_a_confidence_source():
    with pytest.raises(ValueError):
        main(
            EXAMPLES + ["--confidence-source", "none", "--reward-shape", "bimodal"]
        )
