"""Read-only HotPotQA precheck behaviour with injected host probes."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import pytest

from cygnus.adapters.hotpotqa_launch import (
    HotpotQaLaunchContract,
    HotpotQaLaunchSettingsReader,
    HotpotQaPrecheck,
    HotpotQaPrecheckProbes,
)
from cygnus.adapters.hotpot_qa_data import HotpotQaInputContract
from tests.adapters.test_hotpotqa_report import PersistentTestRoot


ROOT = Path(__file__).resolve().parents[2]
HOTPOTQA_RECIPE = ROOT / "configs" / "verl" / "hotpotqa-async.yaml"


class StaticRowReader:
    def __init__(self, train, test):
        self.rows = {"train": train, "test": test}

    def read(self, path: Path):
        return self.rows[path.stem]


class RecordingMountProbe:
    def __init__(self):
        self.paths = []

    def validate(self, path: Path, role: str) -> None:
        self.paths.append((Path(path), role))


class RecordingGpuProbe:
    def __init__(self, count: int = 8):
        self.count = count
        self.calls = 0

    def device_count(self) -> int:
        self.calls += 1
        return self.count


class RecordingRevisionProbe:
    def __init__(self, head: str, description: str):
        self.head = head
        self.description = description

    def current(self, repo_root: Path) -> tuple[str, str]:
        return self.head, self.description


class RecordingVerlProbe:
    def __init__(self, error: str | None = None):
        self.error = error
        self.calls = 0

    def validate(self, verl_das_root: Path) -> None:
        self.calls += 1
        if self.error:
            raise ValueError(self.error)


class RecordingEnvironmentProbe:
    def __init__(self, error: str | None = None):
        self.error = error
        self.calls = 0

    def validate(self, settings) -> None:
        self.calls += 1
        if self.error:
            raise ValueError(self.error)


class RecordingPluginProbe:
    def __init__(self, error: str | None = None):
        self.error = error
        self.calls = 0

    def validate(self, settings) -> None:
        self.calls += 1
        if self.error:
            raise ValueError(self.error)


class RowFactory:
    def __init__(self):
        self.identity = 0

    def make(self, split: str, index: int) -> dict:
        source_id = f"{split}-{index}"
        return {
            "data_source": HotpotQaInputContract.DATA_SOURCE,
            "prompt": [{"role": "user", "content": "q"}],
            "ability": "qa",
            "reward_model": {"style": "rule", "ground_truth": "answer"},
            "extra_info": {
                "split": split,
                "index": index,
                "question": f"question {index}",
                "answer": "answer",
                "source": "hotpot",
                "source_id": source_id,
                "task": "qa",
                "correctness": "exact",
                "judge": "normalized_exact_match",
            },
        }

    def split(self, name: str, count: int):
        return [self.make(name, index) for index in range(count)]


class PrecheckFixture:
    def __init__(self, tmp_path: Path):
        self.tmp_path = tmp_path
        self.persistent_root = PersistentTestRoot("precheck")
        for directory in (
            self.model,
            self.data,
            self.persistent,
            self.verl_das / "third_party" / "verl" / "verl",
            self.python_packages,
        ):
            directory.mkdir(parents=True, exist_ok=True)
        for name in ("train", "test"):
            (self.data / f"{name}.parquet").write_bytes(b"placeholder")
        self.launcher.write_text("#!/usr/bin/env bash\n", encoding="utf-8")
        self.rows = RowFactory()
        self.mounts = RecordingMountProbe()
        self.gpus = RecordingGpuProbe()
        self.revision = RecordingRevisionProbe("abcdef1", "abcdef1")
        self.verl_checkout = RecordingVerlProbe()
        self.environment = RecordingEnvironmentProbe()
        self.plugins = RecordingPluginProbe()
        self.reader = StaticRowReader(
            self.rows.split("train", 20_000),
            self.rows.split("test", 500),
        )

    @property
    def model(self) -> Path:
        return self.tmp_path / "model"

    @property
    def data(self) -> Path:
        return self.tmp_path / "data"

    @property
    def persistent(self) -> Path:
        return self.persistent_root.path

    @property
    def verl_das(self) -> Path:
        return self.tmp_path / "verl-das"

    @property
    def python_packages(self) -> Path:
        return self.tmp_path / "python-packages"

    @property
    def launcher(self) -> Path:
        return self.tmp_path / "launch.sh"

    def env(self, **overrides: str) -> dict[str, str]:
        values = {
            "EXPERIMENT_MODE": "full",
            "RUN_NAME": "hotpotqa-full-20261216-abcdef1",
            "RUN_SHA": "abcdef1",
            "CYGNUS_SOURCE_REVISION": "abcdef1",
            "REPO_ROOT": str(ROOT),
            "PROJECT_ROOT": str(ROOT.parent),
            "VERL_DAS_ROOT": str(self.verl_das),
            "CYGNUS_PYTHON_PACKAGES": str(self.python_packages),
            "MODEL_PATH": str(self.model),
            "DATA_DIR": str(self.data),
            "PERSISTENT_ROOT": str(self.persistent),
            "RECIPE_PATH": str(HOTPOTQA_RECIPE),
            "LAUNCHER_SCRIPT": str(self.launcher),
            "INSTANCE_NAME": "instance-1",
        }
        values.update(overrides)
        return values

    def settings(self, **overrides: str):
        return HotpotQaLaunchSettingsReader().read(self.env(**overrides))

    def probes(self) -> HotpotQaPrecheckProbes:
        return HotpotQaPrecheckProbes(
            mounts=self.mounts,
            gpus=self.gpus,
            revision=self.revision,
            verl_checkout=self.verl_checkout,
            environment=self.environment,
            plugins=self.plugins,
            row_reader=self.reader,
        )


class TestHotpotqaPrecheck(unittest.TestCase):
    def _tmp_path(self) -> Path:
        folder = tempfile.TemporaryDirectory(prefix="cygnus-test-")
        self.addCleanup(folder.cleanup)
        return Path(folder.name)

    def test_precheck_passes_read_only_and_touches_no_run_directory(self):
        tmp_path = self._tmp_path()
        fixture = PrecheckFixture(tmp_path)
        settings = fixture.settings()
        contract = HotpotQaLaunchContract(settings)
        contract.validate()

        report = HotpotQaPrecheck(settings, fixture.probes()).run()

        assert report.status == "OK"
        assert "recipe" in report.checks
        assert "volumes" in report.checks
        assert "gpus" in report.checks
        assert "source_revision" in report.checks
        assert "verl_checkout" in report.checks
        assert "python_environment" in report.checks
        assert "vllm_plugins" in report.checks
        assert "input_rows" in report.checks
        assert fixture.gpus.calls == 1
        assert fixture.verl_checkout.calls == 1
        assert fixture.environment.calls == 1
        assert fixture.plugins.calls == 1
        mounted_roles = [role for _, role in fixture.mounts.paths]
        assert {"model", "data", "persistent_root"} <= set(mounted_roles)
        assert not (fixture.persistent / "cygnus").exists()
        assert list(fixture.persistent.iterdir()) == []
        assert not (tmp_path / "runs").exists()

    def test_precheck_reports_the_injected_probe_failures_without_creating_files(self):
        tmp_path = self._tmp_path()
        fixture = PrecheckFixture(tmp_path)
        fixture.gpus.count = 4
        fixture.verl_checkout.error = "unreviewed changes in verl-das"
        fixture.plugins.error = "selected plugins ['vllm_hcu']"
        settings = fixture.settings()

        with pytest.raises(ValueError) as caught:
            HotpotQaPrecheck(settings, fixture.probes()).run()

        message = str(caught.value)
        assert "8" in message
        assert "unreviewed changes" in message
        assert "vllm_hcu" in message
        assert not (fixture.persistent / "cygnus").exists()

    def test_precheck_rejects_row_counts_other_than_the_full_input(self):
        for field, value, expected in [
            ("train", 19_999, "20,000"),
            ("test", 499, "500"),
        ]:
            with self.subTest(field=field, value=value, expected=expected):
                tmp_path = self._tmp_path()
                fixture = PrecheckFixture(tmp_path)
                fixture.reader = StaticRowReader(
                    fixture.rows.split("train", value if field == "train" else 20_000),
                    fixture.rows.split("test", value if field == "test" else 500),
                )
                settings = fixture.settings()

                with pytest.raises(ValueError) as caught:
                    HotpotQaPrecheck(settings, fixture.probes()).run()

                assert expected in str(caught.value)

    def test_precheck_rejects_a_math_or_wrong_judge_dataset_row(self):
        tmp_path = self._tmp_path()
        fixture = PrecheckFixture(tmp_path)
        bad_rows = fixture.rows.split("test", 500)
        bad_rows[0]["extra_info"]["judge"] = "math_verify"
        fixture.reader = StaticRowReader(
            fixture.rows.split("train", 20_000), bad_rows
        )

        with pytest.raises(ValueError, match="normalized_exact_match"):
            HotpotQaPrecheck(fixture.settings(), fixture.probes()).run()

    def test_precheck_rejects_a_mismatched_source_revision(self):
        tmp_path = self._tmp_path()
        fixture = PrecheckFixture(tmp_path)
        fixture.revision = RecordingRevisionProbe("abcdef1", "abcdef1-dirty")

        with pytest.raises(ValueError, match="source"):
            HotpotQaPrecheck(fixture.settings(), fixture.probes()).run()

    def test_precheck_rejects_a_drifted_recipe(self):
        tmp_path = self._tmp_path()
        fixture = PrecheckFixture(tmp_path)
        drifted = tmp_path / "drifted.yaml"
        text = HOTPOTQA_RECIPE.read_text(encoding="utf-8")
        drifted.write_text(
            text.replace("lr_warmup_steps_ratio: 0.05", "lr_warmup_steps_ratio: 0.2"),
            encoding="utf-8",
        )

        with pytest.raises(ValueError, match="HotPotQA"):
            HotpotQaPrecheck(
                fixture.settings(RECIPE_PATH=str(drifted)), fixture.probes()
            ).run()

    def test_precheck_handles_smoke_mode_without_creating_a_run_site(self):
        tmp_path = self._tmp_path()
        fixture = PrecheckFixture(tmp_path)
        settings = fixture.settings(
            EXPERIMENT_MODE="smoke",
            RUN_NAME="hotpotqa-smoke-20261216-abcdef1",
        )

        report = HotpotQaPrecheck(settings, fixture.probes()).run()

        assert report.status == "OK"
        assert not (fixture.persistent / "cygnus").exists()

    def test_precheck_rejects_missing_python_package_or_verl_deployment(self):
        tmp_path = self._tmp_path()
        fixture = PrecheckFixture(tmp_path)
        fixture.python_packages.rmdir()
        with pytest.raises(ValueError, match="Python"):
            HotpotQaPrecheck(fixture.settings(), fixture.probes()).run()
