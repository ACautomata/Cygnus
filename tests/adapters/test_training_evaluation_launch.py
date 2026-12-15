import json

import pytest

from cygnus.adapters.training_evaluation import (
    TrainingEvaluationBinding,
    TrainingEvaluationLaunch,
)
from tests.adapters.test_training_evaluation import TrainingRunFixture


class RecordingReportRunner:
    """Records report-command invocations for the launch composite tests."""

    def __init__(self):
        self.invocations = []

    def run(self, argv=None) -> int:
        self.invocations.append(list(argv or []))
        return 0


def test_training_evaluation_launch_owns_options_journal_and_report(tmp_path):
    run_dir = tmp_path / "rubric-rlcr-20261208-abcdef1" / "runs"
    TrainingRunFixture().write(run_dir)
    binding = TrainingEvaluationBinding.load(run_dir)
    runner = RecordingReportRunner()
    launch = TrainingEvaluationLaunch(binding, runner)

    with pytest.raises(SystemExit, match="rubric-rlcr model"):
        launch.validate_model("RLCR-math", "response")
    with pytest.raises(SystemExit, match="--output"):
        launch.validate_output_options(str(tmp_path / "other"), None, None)
    with pytest.raises(SystemExit, match="--limit"):
        launch.validate_output_options(None, 2, None)

    launch.validate_model("rubric-rlcr", "rubric")
    launch.validate_output_options(None, None, None)
    launch.write_journal(["--model", "rubric-rlcr"], 12288)

    journal = json.loads((binding.output_dir / "launch.json").read_text())
    assert journal["max_model_len"] == 12288
    assert journal["argv"] == ["--model", "rubric-rlcr"]
    assert journal["training_run_name"] == "rubric-rlcr-20261208-abcdef1"
    assert launch.run_report() == 0
    assert runner.invocations == [[str(run_dir.resolve())]]
