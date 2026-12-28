"""HotPotQA resume checkpoint recovery and history contract."""

from __future__ import annotations

import json
from pathlib import Path

from cygnus.adapters.hotpotqa_launch import (
    HotpotQaLaunchSettingsReader,
    HotpotQaRunPreparer,
)
from cygnus.adapters.hotpotqa_resume import HotpotQaCheckpointRecovery
from cygnus.adapters.verl_config import GrpoRecipe
from tests.adapters.test_hotpotqa_report import PersistentTestRoot
import unittest
import tempfile

ROOT = Path(__file__).resolve().parents[2]
HOTPOTQA_RECIPE = ROOT / "configs" / "verl" / "hotpotqa-async.yaml"
LATEST = "latest_checkpointed_iteration.txt"


class ResumeFixture:
    """Prepares a temporary full or smoke HotPotQA run."""

    def __init__(self, tmp_path: Path) -> None:
        self.tmp_path = tmp_path
        self.model = tmp_path / "model"
        self.data = tmp_path / "data"
        self.persistent_root = PersistentTestRoot("resume")
        self.persistent = self.persistent_root.path
        for directory in (self.model, self.data, self.persistent):
            directory.mkdir(parents=True, exist_ok=True)
        self.data.joinpath("train.parquet").write_bytes(b"train")
        self.data.joinpath("test.parquet").write_bytes(b"test")
        self.launcher_source = tmp_path / "source-launcher.sh"
        self.launcher_source.write_text(
            "#!/usr/bin/env bash\nEXPERIMENT_MODE=${EXPERIMENT_MODE:-}\n",
            encoding="utf-8",
        )
        self.run_name = "hotpotqa-full-20261216-abcdef1"

    def settings(self, mode: str = "full", **overrides: str):
        values = {
            "EXPERIMENT_MODE": mode,
            "RUN_NAME": (
                self.run_name if mode == "full" else "hotpotqa-smoke-20261216-abcdef1"
            ),
            "RUN_SHA": "abcdef1",
            "CYGNUS_SOURCE_REVISION": "abcdef1",
            "REPO_ROOT": str(ROOT),
            "PROJECT_ROOT": str(ROOT.parent),
            "VERL_DAS_ROOT": str(self.tmp_path / "verl-das"),
            "CYGNUS_PYTHON_PACKAGES": str(self.tmp_path / "python-packages"),
            "MODEL_PATH": str(self.model),
            "DATA_DIR": str(self.data),
            "PERSISTENT_ROOT": str(self.persistent),
            "RECIPE_PATH": str(HOTPOTQA_RECIPE),
            "LAUNCHER_SCRIPT": str(self.launcher_source),
            "INSTANCE_NAME": "instance-1",
        }
        values.update(overrides)
        return HotpotQaLaunchSettingsReader().read(values)

    def write_complete_checkpoint(self, ckpt_dir: Path, step: int) -> Path:
        step_dir = ckpt_dir / f"global_step_{step}"
        actor = step_dir / "actor"
        actor.mkdir(parents=True, exist_ok=True)
        (step_dir / "data.pt").write_bytes(b"dataloader")
        for rank in range(8):
            for prefix in ("model", "optim", "extra_state"):
                (actor / f"{prefix}_world_size_8_rank_{rank}.pt").write_bytes(b"state")
        (actor / "fsdp_config.json").write_text("{}", encoding="utf-8")
        huggingface = actor / "huggingface"
        huggingface.mkdir(parents=True, exist_ok=True)
        (huggingface / "config.json").write_text("{}", encoding="utf-8")
        return step_dir

    def write_incomplete_checkpoint(self, ckpt_dir: Path, step: int) -> Path:
        step_dir = self.write_complete_checkpoint(ckpt_dir, step)
        (step_dir / "actor" / "optim_world_size_8_rank_7.pt").unlink()
        return step_dir

    def prepare_resumed(self, mode: str = "full"):
        settings = self.settings(mode)
        first = HotpotQaRunPreparer(settings).prepare(GrpoRecipe.load(HOTPOTQA_RECIPE))
        return settings, first

    def last_history_event(self, run_dir: Path) -> dict:
        lines = [
            line
            for line in (run_dir / "launch_history.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if line.strip()
        ]
        return json.loads(lines[-1])


class TestHotpotqaResume(unittest.TestCase):
    def _make_tmp_path(self):
        tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(tmp_dir.cleanup)
        return Path(tmp_dir.name)

    def test_fresh_prepare_writes_no_checkpoint_marker(self):
        tmp_path = self._make_tmp_path()
        fixture = ResumeFixture(tmp_path)
        _, prepared = fixture.prepare_resumed()

        assert not (prepared.layout.ckpt_dir / LATEST).exists()
        events = [
            json.loads(line)
            for line in (prepared.layout.run_dir / "launch_history.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if line.strip()
        ]
        assert len(events) == 1
        assert events[0]["resume_from_step"] is None
        assert events[0]["checkpoint_action"] == "no_checkpoint"

    def test_resume_repairs_a_missing_marker_from_the_latest_complete_checkpoint(self):
        tmp_path = self._make_tmp_path()
        fixture = ResumeFixture(tmp_path)
        settings, prepared = fixture.prepare_resumed()
        ckpt_dir = prepared.layout.ckpt_dir
        fixture.write_complete_checkpoint(ckpt_dir, 60)
        fixture.write_complete_checkpoint(ckpt_dir, 120)
        fixture.write_complete_checkpoint(ckpt_dir, 180)
        record_before = prepared.layout.launch_record.read_bytes()

        resumed = HotpotQaRunPreparer(settings).prepare(GrpoRecipe.load(HOTPOTQA_RECIPE))

        assert resumed.resumed is True
        assert (ckpt_dir / LATEST).read_text(encoding="utf-8").strip() == "180"
        event = fixture.last_history_event(prepared.layout.run_dir)
        assert event["event"] == "resumed"
        assert event["resume_from_step"] == 180
        assert event["checkpoint_action"] == "repaired_marker"
        assert prepared.layout.launch_record.read_bytes() == record_before

    def test_resume_ignores_an_incomplete_latest_checkpoint_and_uses_previous_complete(self):
        tmp_path = self._make_tmp_path()
        fixture = ResumeFixture(tmp_path)
        settings, prepared = fixture.prepare_resumed()
        ckpt_dir = prepared.layout.ckpt_dir
        fixture.write_complete_checkpoint(ckpt_dir, 60)
        incomplete = fixture.write_incomplete_checkpoint(ckpt_dir, 120)
        (ckpt_dir / LATEST).write_text("120\n", encoding="utf-8")

        HotpotQaRunPreparer(settings).prepare(GrpoRecipe.load(HOTPOTQA_RECIPE))

        assert (ckpt_dir / LATEST).read_text(encoding="utf-8").strip() == "60"
        assert (incomplete / "data.pt").is_file()
        event = fixture.last_history_event(prepared.layout.run_dir)
        assert event["resume_from_step"] == 60
        assert event["checkpoint_action"] == "repaired_marker"

    def test_resume_keeps_an_already_consistent_marker(self):
        tmp_path = self._make_tmp_path()
        fixture = ResumeFixture(tmp_path)
        settings, prepared = fixture.prepare_resumed()
        ckpt_dir = prepared.layout.ckpt_dir
        fixture.write_complete_checkpoint(ckpt_dir, 60)
        fixture.write_complete_checkpoint(ckpt_dir, 120)
        (ckpt_dir / LATEST).write_text("120\n", encoding="utf-8")

        HotpotQaRunPreparer(settings).prepare(GrpoRecipe.load(HOTPOTQA_RECIPE))

        assert (ckpt_dir / LATEST).read_text(encoding="utf-8").strip() == "120"
        event = fixture.last_history_event(prepared.layout.run_dir)
        assert event["resume_from_step"] == 120
        assert event["checkpoint_action"] == "unchanged"

    def test_resume_removes_a_stale_marker_when_no_complete_checkpoint_exists(self):
        tmp_path = self._make_tmp_path()
        fixture = ResumeFixture(tmp_path)
        settings, prepared = fixture.prepare_resumed()
        ckpt_dir = prepared.layout.ckpt_dir
        fixture.write_incomplete_checkpoint(ckpt_dir, 60)
        (ckpt_dir / LATEST).write_text("60\n", encoding="utf-8")

        HotpotQaRunPreparer(settings).prepare(GrpoRecipe.load(HOTPOTQA_RECIPE))

        assert not (ckpt_dir / LATEST).exists()
        event = fixture.last_history_event(prepared.layout.run_dir)
        assert event["resume_from_step"] is None
        assert event["checkpoint_action"] == "removed_invalid_marker"

    def test_smoke_disable_resume_never_rewrites_the_checkpoint_marker(self):
        tmp_path = self._make_tmp_path()
        fixture = ResumeFixture(tmp_path)
        settings, prepared = ResumeFixture.prepare_resumed(fixture, mode="smoke")
        ckpt_dir = prepared.layout.ckpt_dir
        fixture.write_complete_checkpoint(ckpt_dir, 4)
        (ckpt_dir / LATEST).write_text("3\n", encoding="utf-8")

        HotpotQaRunPreparer(settings).prepare(GrpoRecipe.load(HOTPOTQA_RECIPE))

        assert (ckpt_dir / LATEST).read_text(encoding="utf-8").strip() == "3"
        event = fixture.last_history_event(prepared.layout.run_dir)
        assert event["checkpoint_action"] == "resume_disabled"

    def test_checkpoint_recovery_reports_complete_steps_without_mutating_dirs(self):
        tmp_path = self._make_tmp_path()
        ckpt_dir = tmp_path / "checkpoints"
        ckpt_dir.mkdir()
        fixture = ResumeFixture(tmp_path)
        fixture.write_complete_checkpoint(ckpt_dir, 60)
        fixture.write_incomplete_checkpoint(ckpt_dir, 120)

        resolution = HotpotQaCheckpointRecovery().resolve(ckpt_dir, total_steps=312)

        assert resolution.complete_steps == (60,)
        assert resolution.resume_from_step == 60
        assert resolution.marker_rewritten is True
        assert (ckpt_dir / f"global_step_120" / "data.pt").is_file()
        assert (ckpt_dir / LATEST).read_text(encoding="utf-8").strip() == "60"
