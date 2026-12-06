import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_entry_point_explains_the_server_options_without_touching_a_server():
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "eval_math.py"), "--help"],
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": str(ROOT)},
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0
    assert "--model" in result.stdout
    assert "--base-url" in result.stdout
    assert "--datasets" in result.stdout
    assert "--output" in result.stdout
