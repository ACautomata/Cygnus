"""Print the rubric-rlcr-st arm's run provenance as key=value lines.

The launcher calls this before writing ``launch_env.txt`` so the run records
the arm name, rubric version, prompt template hash, scoring sampling
parameters, and scoring loss weight. Unsupported combinations (bimodal reward,
no confidence source, asynchronous or deferred scoring) fail with exit code 2.
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Sequence

from cygnus.reward.scoring_arm import ScoringTrainingConfig


class ScoringArmProvenanceCommand:
    """The command behind the launcher's st-arm provenance record."""

    def run(self, argv: Sequence[str] | None = None) -> int:
        argparse.ArgumentParser(description=__doc__).parse_args(argv)
        try:
            config = ScoringTrainingConfig.from_environment(os.environ)
        except ValueError as error:
            print(str(error), file=sys.stderr)
            return 2
        for key, value in config.provenance().items():
            print(f"{key}={value}")
        print("segment_loss_integration=pilot_validation_required")
        return 0


def main(argv: Sequence[str] | None = None) -> int:
    return ScoringArmProvenanceCommand().run(argv)
