"""Persistent per-card device utilization sampling for HotPotQA runs."""


from __future__ import annotations


import os
import stat
import subprocess
import sys
from pathlib import Path
import pytest
from cygnus.adapters.hotpotqa_device_evidence import (
    DeviceCommandResult,
    HotpotQaDeviceSampler,
)
import unittest
import tempfile


ROOT = Path(__file__).resolve().parents[2]


class RecordingDeviceRunner:
    def __init__(self, results=None, error: Exception | None = None):
        self.results = results or {}
        self.error = error
        self.calls: list[list[str]] = []
        self.timeouts: list[float] = []

    def run(self, argv, timeout_seconds):
        self.calls.append(list(argv))
        self.timeouts.append(timeout_seconds)
        if self.error:
            raise self.error
        key = argv[-1]
        return self.results.get(
            key,
            DeviceCommandResult(
                returncode=0, output="HCU[0] : HCU util in last second : 12%\n"
            ),
        )


class DeviceSamplerCliFixture:
    """Creates device sampler commands and a fake hy-smi executable."""

    def fake_hy_smi(self, tmp_path: Path, body: str) -> Path:
        path = tmp_path / "fake-hy-smi"
        path.write_text(f"#!/usr/bin/env bash\n{body}\n", encoding="utf-8")
        path.chmod(path.stat().st_mode | stat.S_IXUSR)
        return path

    def run_sampler_cli(self, *args: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            [
                sys.executable,
                "-m", "cygnus.cli", "train", "sample-devices",
                *args,
            ],
            cwd=ROOT,
            env={**os.environ, "PYTHONPATH": str(ROOT)},
            capture_output=True,
            text=True,
            check=False,
        )


class TestHotpotQaDeviceEvidence(unittest.TestCase):
    def _tmp_path(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        return Path(tmp.name).resolve()

    def test_sampler_records_timestamped_per_card_output_in_the_run_log(self):
        tmp_path = self._tmp_path()
        runner = RecordingDeviceRunner(
            results={
                "vram": DeviceCommandResult(
                    returncode=0,
                    output=(
                        "HCU[0] : vram Total Used Memory (MiB): 32100\n"
                        "HCU[7] : vram Total Used Memory (MiB): 31900\n"
                    ),
                )
            }
        )
        log = tmp_path / "hy_smi.log"
        sampler = HotpotQaDeviceSampler(
            log_path=log,
            runner=runner,
            timestamp=lambda: "2026-12-16T12:00:00Z",
        )

        result = sampler.sample_once()

        assert result.ok is True
        assert result.returncode == 0
        text = log.read_text(encoding="utf-8")
        assert "=== 2026-12-16T12:00:00Z title=device_sample" in text
        assert "exit_code=0 ===" in text
        assert "HCU[0] : vram Total Used Memory (MiB): 32100" in text
        assert "HCU[7] : vram Total Used Memory (MiB): 31900" in text
        assert text.rstrip().endswith("=== 2026-12-16T12:00:00Z end_device_sample ===")
        assert runner.calls[0][0] == "hy-smi"
        assert "--showhcuutil" in runner.calls[0]
        assert "--showmemuse" in runner.calls[0]
        assert "--showmeminfo" in runner.calls[0]
        assert "vram" in runner.calls[0]

    def test_sampler_records_command_failure_without_raising(self):
        tmp_path = self._tmp_path()
        runner = RecordingDeviceRunner(
            results={
                "vram": DeviceCommandResult(
                    returncode=1, output="driver error: HCU unavailable\n"
                )
            }
        )
        log = tmp_path / "hy_smi.log"
        sampler = HotpotQaDeviceSampler(
            log_path=log,
            runner=runner,
            timestamp=lambda: "2026-12-16T12:00:10Z",
        )

        result = sampler.sample_once()

        assert result.ok is False
        assert result.returncode == 1
        text = log.read_text(encoding="utf-8")
        assert "title=device_sample_failure" in text
        assert "driver error" in text
        assert "HCU unavailable" in text

    def test_sampler_records_missing_binary_as_failure_evidence(self):
        tmp_path = self._tmp_path()
        log = tmp_path / "hy_smi.log"
        sampler = HotpotQaDeviceSampler(
            log_path=log,
            runner=RecordingDeviceRunner(error=FileNotFoundError("hy-smi")),
            timestamp=lambda: "2026-12-16T12:00:20Z",
        )

        result = sampler.sample_once()

        assert result.ok is False
        text = log.read_text(encoding="utf-8")
        assert "device_sample_failure" in text
        assert "command not found" in text

    def test_sampler_run_sleeps_the_controllable_interval_between_samples(self):
        tmp_path = self._tmp_path()
        sleeps: list[float] = []
        runner = RecordingDeviceRunner()
        sampler = HotpotQaDeviceSampler(
            log_path=tmp_path / "hy_smi.log",
            interval_seconds=10.0,
            runner=runner,
            sleeper=sleeps.append,
            timestamp=lambda: "2026-12-16T12:00:30Z",
        )

        results = sampler.run(max_samples=3)

        assert len(results) == 3
        assert sleeps == [10.0, 10.0]
        text = (tmp_path / "hy_smi.log").read_text(encoding="utf-8")
        assert text.count("title=device_sample") == 3

    def test_sampler_rejects_non_positive_interval(self):
        tmp_path = self._tmp_path()
        with pytest.raises(ValueError, match="interval"):
            HotpotQaDeviceSampler(log_path=tmp_path / "x.log", interval_seconds=0)
        with pytest.raises(ValueError, match="interval"):
            HotpotQaDeviceSampler(log_path=tmp_path / "x.log", interval_seconds=-1)

    def test_sampler_cli_writes_bounded_samples_from_hy_smi(self):
        tmp_path = self._tmp_path()
        fake = DeviceSamplerCliFixture().fake_hy_smi(
            tmp_path,
            'echo "HCU[0] : HCU util in last second : 42%"',
        )
        log = tmp_path / "hy_smi.log"

        result = DeviceSamplerCliFixture().run_sampler_cli(
            "--log",
            str(log),
            "--interval",
            "0.01",
            "--hy-smi",
            str(fake),
            "--max-samples",
            "2",
        )

        assert result.returncode == 0, result.stderr
        text = log.read_text(encoding="utf-8")
        assert text.count("title=device_sample") == 2
        assert "HCU util in last second : 42%" in text

    def test_sampler_cli_records_missing_hy_smi_in_the_log(self):
        tmp_path = self._tmp_path()
        log = tmp_path / "hy_smi.log"

        result = DeviceSamplerCliFixture().run_sampler_cli(
            "--log",
            str(log),
            "--hy-smi",
            str(tmp_path / "missing-hy-smi"),
            "--max-samples",
            "1",
        )

        assert result.returncode == 0
        text = log.read_text(encoding="utf-8")
        assert "device_sample_failure" in text
        assert "command not found" in text

    def test_sampler_cli_rejects_invalid_interval(self):
        tmp_path = self._tmp_path()
        log = tmp_path / "hy_smi.log"

        result = DeviceSamplerCliFixture().run_sampler_cli(
            "--log", str(log), "--interval", "0", "--max-samples", "1"
        )

        assert result.returncode == 2
        assert "interval" in result.stderr
