"""Two-rank FSDP2 regression test for direct segment gradient evidence.

The probe worker runs in two spawned torchrun subprocesses rather than being
imported here so CPU-only test runs never import verl or touch a GPU runtime.
"""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
PROBE_SCRIPT = Path(__file__).resolve().with_name("fsdp2_segment_gradients_probe.py")
PROBE_MARKER = "FSDP2_SEGMENT_PROBE "
PROBE_TIMEOUT_SECONDS = 300


class TestFSDPSegmentGradients(unittest.TestCase):
    """Validate real two-rank FSDP2 observer execution and its emitted evidence."""

    def test_two_rank_fsdp2_segment_gradients(self):
        device_count = torch.cuda.device_count() if torch.cuda.is_available() else 0
        if device_count < 2:
            self.skipTest(
                "FSDP2 segment gradient regression requires at least two CUDA "
                f"devices (available: {device_count})"
            )
        with tempfile.TemporaryDirectory(prefix="cygnus-fsdp2-probe-") as directory:
            output_dir = Path(directory) / "telemetry"
            command = [
                sys.executable,
                "-m",
                "torch.distributed.run",
                "--standalone",
                "--nproc_per_node=2",
                str(PROBE_SCRIPT),
                "--output",
                str(output_dir),
            ]
            pythonpath = os.environ.get("PYTHONPATH", "")
            env = {
                **os.environ,
                "PYTHONPATH": os.pathsep.join(
                    part for part in (str(ROOT), pythonpath) if part
                ),
            }
            try:
                completed = subprocess.run(
                    command,
                    cwd=str(ROOT),
                    env=env,
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=PROBE_TIMEOUT_SECONDS,
                )
            except subprocess.TimeoutExpired as error:
                self.fail(
                    f"FSDP2 probe timed out after {PROBE_TIMEOUT_SECONDS}s: {command}\n"
                    f"stdout:\n{self._text(error.stdout)}\n"
                    f"stderr:\n{self._text(error.stderr)}"
                )
            self.assertEqual(
                completed.returncode,
                0,
                f"FSDP2 probe failed with returncode={completed.returncode}\n"
                f"command: {command}\n"
                f"stdout:\n{completed.stdout}\n"
                f"stderr:\n{completed.stderr}",
            )
            payloads = [
                json.loads(line[len(PROBE_MARKER):])
                for line in completed.stdout.splitlines()
                if line.startswith(PROBE_MARKER)
            ]
            self.assertEqual(
                len(payloads),
                2,
                f"expected one probe record per rank, got {len(payloads)}\n"
                f"stdout:\n{completed.stdout}\nstderr:\n{completed.stderr}",
            )
            by_rank = {payload["rank"]: payload for payload in payloads}
            self.assertEqual(
                set(by_rank),
                {0, 1},
                f"expected probe evidence from ranks 0 and 1, got {sorted(by_rank)}\n"
                f"stdout:\n{completed.stdout}\nstderr:\n{completed.stderr}",
            )
            for rank in (0, 1):
                evidence = by_rank[rank]
                self.assertEqual(evidence["event"], "segment_gradient")
                self.assertEqual(evidence["rank"], rank)
                self.assertEqual(evidence["dp_size"], 2)
                metrics = evidence["metrics"]
                joint = metrics["segment/joint/gradient_norm"]
                solve = metrics["segment/solve/gradient_norm"]
                scoring = metrics["segment/scoring/gradient_norm"]
                self.assertGreater(joint, 0.0)
                self.assertGreater(solve, 0.0)
                self.assertGreater(scoring, 0.0)
                self.assertAlmostEqual((solve**2 + scoring**2) ** 0.5, joint, delta=1e-3)

            telemetry_path = output_dir / "segment_update_telemetry.jsonl"
            self.assertTrue(telemetry_path.is_file(), telemetry_path)
            telemetry_ranks = {
                json.loads(line)["rank"]
                for line in telemetry_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            }
            self.assertEqual(telemetry_ranks, {0, 1})

    @staticmethod
    def _text(value) -> str:
        if isinstance(value, bytes):
            return value.decode("utf-8", errors="replace")
        return value or ""
