"""HotPotQA-Modified five-section report contract and CLI behavior."""

from __future__ import annotations

import atexit
import json
import shutil
import weakref
from pathlib import Path
import tempfile
import unittest

import pytest

from cygnus.adapters.hotpotqa_launch import (
    HotpotQaLaunchSettingsReader,
    HotpotQaRunPreparer,
)
from cygnus.adapters.hotpotqa_report import (
    HotpotQaReportBuilder,
    HotpotQaReportWriter,
)
from cygnus.adapters.metrics import ScoringCostReport
from cygnus.adapters.verl_config import GrpoRecipe
from cygnus.reward.calibration import Calibrator
from cygnus.cli.precheck_hotpotqa_smoke import HotpotQaSmokeAdmission
from cygnus.cli.report_hotpotqa_run import HotpotQaReportCommand


TRACED_SMOKE_GATE = "cygnus/cli/precheck_hotpotqa_smoke.py"
TRACED_REPORT = "cygnus/adapters/hotpotqa_report.py"
TRACED_REPORT_CLI = "cygnus/cli/report_hotpotqa_run.py"

ROOT = Path(__file__).resolve().parents[2]
HOTPOTQA_RECIPE = ROOT / "configs" / "verl" / "hotpotqa-async.yaml"
SECTION_IDS = [
    "local_contract",
    "smoke_channel",
    "full_training",
    "checkpoint_integrity",
    "held_out_evaluation",
]


class PersistentTestRoot:
    """Owns one isolated persistent-volume stand-in outside ``/tmp`` until exit."""

    _directories: set[Path] = set()

    @classmethod
    def cleanup_all(cls) -> None:
        for directory in list(cls._directories):
            shutil.rmtree(directory, ignore_errors=True)
        cls._directories.clear()

    @classmethod
    def _release(cls, path: Path) -> None:
        shutil.rmtree(path, ignore_errors=True)
        cls._directories.discard(path)

    def __init__(self, label: str) -> None:
        self.path = Path(
            tempfile.mkdtemp(prefix=f"cygnus-test-{label}-", dir="/var/tmp")
        )
        type(self)._directories.add(self.path)
        weakref.finalize(self, type(self)._release, self.path)


atexit.register(PersistentTestRoot.cleanup_all)


class ReportRunFixture:
    """Prepares one genuine frozen HotPotQA layout and fake run artifacts."""

    def __init__(self, tmp_path: Path, mode: str = "full") -> None:
        self.tmp_path = tmp_path
        self.mode = mode
        self.persistent_root = PersistentTestRoot("report")
        for directory in (self.model, self.data, self.persistent):
            directory.mkdir(parents=True, exist_ok=True)
        self.data.joinpath("train.parquet").write_bytes(b"train")
        self.data.joinpath("test.parquet").write_bytes(b"test")
        self.launcher_source.write_text(
            "\n".join(
                [
                    "#!/usr/bin/env bash",
                    "EXPERIMENT_MODE=${EXPERIMENT_MODE:-}",
                    "RUN_NAME=${RUN_NAME:-default}",
                    "TOTAL_STEPS=${TOTAL_STEPS:-312}",
                    "MODEL_PATH=${MODEL_PATH:-}",
                    "",
                ]
            ),
            encoding="utf-8",
        )
        self.verl_das.mkdir(parents=True, exist_ok=True)
        self.python_packages.mkdir(parents=True, exist_ok=True)
        self.run_name = f"hotpotqa-{mode}-20261216-abcdef1"
        self.expected_steps = 312 if mode == "full" else 4
        self.save_freq = 60 if mode == "full" else 4
        self.settings = HotpotQaLaunchSettingsReader().read(self._env())
        prepared = HotpotQaRunPreparer(self.settings).prepare(
            GrpoRecipe.load(HOTPOTQA_RECIPE)
        )
        self.layout = prepared.layout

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
    def launcher_source(self) -> Path:
        return self.tmp_path / "source-launcher.sh"

    @property
    def verl_das(self) -> Path:
        return self.tmp_path / "verl-das"

    @property
    def python_packages(self) -> Path:
        return self.tmp_path / "python-packages"

    @property
    def run_dir(self) -> Path:
        return self.layout.run_dir

    @property
    def ckpt_dir(self) -> Path:
        return self.layout.ckpt_dir

    def _env(self) -> dict[str, str]:
        return {
            "EXPERIMENT_MODE": self.mode,
            "RUN_NAME": self.run_name,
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
            "LAUNCHER_SCRIPT": str(self.launcher_source),
            "INSTANCE_NAME": "instance-1",
        }

    def write_metrics(self) -> list[dict[str, object]]:
        records = []
        for step in range(1, self.expected_steps + 1):
            records.append(
                {
                    "step": step,
                    "data": {
                        "training/global_step": step,
                        "critic/rewards/mean": 0.2 + step / 1000,
                        "critic/score/mean": 0.5,
                        "actor/loss": 0.01,
                        "actor/grad_norm": 1.0 + step / 10000,
                        "rollout_corr/rollout_is_mean": 1.0,
                        "rollout_corr/rollout_is_eff_sample_size": 0.9,
                        "rollout_corr/rollout_is_max": 1.8,
                        "rollout_corr/rollout_is_min": 0.4,
                        "rollout_corr/kl": 0.001,
                        "timing_s/step": 10.0,
                        "timing_s/gen": 4.0,
                    },
                }
            )
        self._write_jsonl(self.run_dir / "metrics.jsonl", records)
        return records

    def write_reward_and_deferred(self) -> None:
        reward_summary = {
            "n": self.expected_steps * 2048,
            "groups": self.expected_steps * 64,
            "reward_shape": "paper",
            "reward_tau": None,
            "accuracy": 0.42,
            "by_step": {
                str(step): {
                    "n": 2048,
                    "scoring_generate_sum_s": 1.0,
                    "solve_generate_sum_s": 2.0,
                }
                for step in range(1, self.expected_steps + 1)
            },
        }
        self._write_json(self.run_dir / "reward_summary.json", reward_summary)
        metrics = [
            json.loads(line)
            for line in (self.run_dir / "metrics.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if line.strip()
        ]
        self._write_json(
            self.run_dir / "scoring_costs.json",
            ScoringCostReport().compute(reward_summary, metrics),
        )
        deferred = {
            "n": self.expected_steps * 2048,
            "groups": self.expected_steps * 64,
            "trainer_steps": list(range(1, self.expected_steps + 1)),
            "solve_weight_steps": {"0": self.expected_steps * 2048},
            "scoring_weight_steps": {
                str(step): 2048 for step in range(self.expected_steps)
            },
            "weight_step_pairs": {
                f"0->{step}": 2048 for step in range(self.expected_steps)
            },
            "rollouts_scored_after_generation_version": 1,
            "solve_staleness_versions": {"mean": 0.0, "max": 0.0, "min": 0.0},
            "version_gap_generation_to_scoring": {
                "mean": 1.0,
                "max": 1.0,
                "min": 1.0,
            },
            "kernel_parse_status_counts": {"success": self.expected_steps * 2048},
            "scoring_parse_status_counts": {"success": self.expected_steps * 2048},
            "scoring_elapsed_sum_s": 1.0,
            "scoring_elapsed_mean_s": 1.0,
            "by_step": {
                str(step): {
                    "n": 2048,
                    "scoring_weight_steps": {str(step - 1): 2048},
                }
                for step in range(1, self.expected_steps + 1)
            },
        }
        self._write_json(self.run_dir / "deferred_scoring_summary.json", deferred)

    def write_exit_code(self, code: int = 0) -> None:
        (self.run_dir / "exit_code").write_text(f"{code}\n", encoding="utf-8")

    def write_device_evidence(self) -> None:
        cards = "".join(
            f"HCU[{card}] : HCU util in last second : {card + 10}%\n"
            f"HCU[{card}] : vram Total Used Memory (MiB): {32_000 + card}\n"
            for card in range(8)
        )
        (self.run_dir / "hy_smi.log").write_text(
            "=== 2026-12-16T12:00:00Z title=device_sample "
            "command=hy-smi exit_code=0 ===\n"
            + cards
            + "=== 2026-12-16T12:00:00Z end_device_sample ===\n",
            encoding="utf-8",
        )

    def write_checkpoints(self, skip_step: int | None = None) -> None:
        steps = sorted(
            set(range(self.save_freq, self.expected_steps + 1, self.save_freq))
            | {self.expected_steps}
        )
        for step in steps:
            if step == skip_step:
                continue
            step_dir = self.ckpt_dir / f"global_step_{step}"
            actor = step_dir / "actor"
            actor.mkdir(parents=True, exist_ok=True)
            (step_dir / "data.pt").write_bytes(b"dataloader-state")
            for rank in range(8):
                for prefix in ("model", "optim", "extra_state"):
                    (actor / f"{prefix}_world_size_8_rank_{rank}.pt").write_bytes(
                        b"state"
                    )
            (actor / "fsdp_config.json").write_text("{}", encoding="utf-8")
            huggingface = actor / "huggingface"
            huggingface.mkdir(parents=True, exist_ok=True)
            (huggingface / "config.json").write_text("{}", encoding="utf-8")
        (self.ckpt_dir / "latest_checkpointed_iteration.txt").write_text(
            f"{self.expected_steps}\n", encoding="utf-8"
        )

    def write_held_out_evaluation(
        self,
        count: int = 500,
        duplicate_last: bool = False,
        checkpoint_step: int = 312,
    ) -> dict[str, object]:
        records = []
        for index in range(count):
            if duplicate_last and index == count - 1:
                example_id = "HotPotQA-Modified:0"
            else:
                example_id = f"HotPotQA-Modified:{index}"
            outcome = 1 if index % 2 == 0 else 0
            confidence = 0.8 if outcome else 0.3
            parse_status = "failed" if index in (0, 1) else "success"
            reask_response = "reask" if index in (0, 1, 2) else None
            if index == 2:
                parse_status = "reasked_success"
            judge_status = "failed" if index in (3, 4, 5, 6) else "success"
            record: dict[str, object] = {
                "model": "rubric-rlcr",
                "dataset": "HotPotQA-Modified",
                "example_id": example_id,
                "question": f"question-{index}",
                "response": (
                    f"<answer>answer-{index}</answer>"
                    if outcome else "<answer>wrong-answer</answer>"
                ),
                "gold_answer": f"answer-{index}",
                "outcome": outcome,
                "confidence": confidence,
                "parse_status": parse_status,
                "reask_response": reask_response,
                "judge_status": judge_status,
                "candidate_answer": f"answer-{index}" if outcome else "wrong-answer",
                "answer_fallback": None,
            }
            if index == 7:
                record["truncated"] = True
            records.append(record)
        output = self.run_dir / "evaluation" / f"global_step_{checkpoint_step}"
        output.mkdir(parents=True, exist_ok=True)
        self._write_jsonl(output / "generations.jsonl", records)
        confidences = [record["confidence"] for record in records]
        outcomes = [int(record["outcome"]) for record in records]
        calibration = Calibrator().report(confidences, outcomes)
        present_confidences = [
            float(confidence) for confidence in confidences if confidence is not None
        ]
        payload = {
            "metadata": {
                "training_run_name": self.run_name,
                "checkpoint_dir": str(
                    self.ckpt_dir / "global_step_312" / "actor" / "huggingface"
                ),
                "checkpoint_step": checkpoint_step,
                "models": [
                    {
                        "name": "rubric-rlcr",
                        "model_id": str(
                            self.ckpt_dir / "global_step_312" / "actor" / "huggingface"
                        ),
                        "prompt_name": "gen",
                        "confidence_source": "rubric",
                    }
                ],
                "datasets": [
                    {
                        "name": "HotPotQA-Modified",
                        "dataset_id": "mehuldamani/hotpot_qa",
                        "split": "test",
                        "question_field": "problem",
                        "answer_field": "answer",
                        "config_name": None,
                        "mapper": "plain",
                        "correctness": "exact",
                        "domain": "ood",
                        "shuffle_seed": None,
                        "local_path": None,
                        "limit": None,
                    }
                ],
                "generation": {
                    "temperature": 0.0,
                    "max_tokens": 4096,
                    "confidence_max_tokens": 20,
                    "rubric_max_tokens": 512,
                    "rubric_reask_max_tokens": 20,
                    "answer_max_tokens": 50,
                    "seed": 42,
                    "max_model_len": 12288,
                },
                "concurrency": 32,
                "resume": True,
            },
            "results": [
                {
                    "model": "rubric-rlcr",
                    "dataset": "HotPotQA-Modified",
                    "n": count,
                    "accuracy": sum(outcomes) / len(outcomes) if outcomes else None,
                    "auroc": calibration.auroc,
                    "brier_score": calibration.brier_score,
                    "ece": calibration.ece,
                    "mean_confidence": (
                        sum(present_confidences) / len(present_confidences)
                        if present_confidences
                        else None
                    ),
                    "parse_failures": sum(
                        1 for record in records if record["parse_status"] == "failed"
                    ),
                    "reask_count": sum(
                        1 for record in records if record["reask_response"] is not None
                    ),
                    "judge_parse_failures": sum(
                        1 for record in records if record["judge_status"] == "failed"
                    ),
                }
            ],
        }
        self._write_json(output / "summary.json", payload)
        return payload

    def complete(self, include_evaluation: bool = True) -> None:
        (self.run_dir / "train.log").write_text("training complete\n", encoding="utf-8")
        self.write_metrics()
        self.write_reward_and_deferred()
        self.write_exit_code(0)
        self.write_device_evidence()
        self.write_checkpoints()
        if include_evaluation and self.mode == "full":
            self.write_held_out_evaluation()

    def _write_json(self, path: Path, payload: object) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    def _write_jsonl(self, path: Path, records: list[dict[str, object]]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            "".join(json.dumps(record) + "\n" for record in records),
            encoding="utf-8",
        )


class ReportSectionReader:
    """Reads report statuses by criterion id."""

    def statuses(self, report: dict[str, object]) -> dict[str, str]:
        return {
            str(section["criterion_id"]): str(section["status"])
            for section in report["sections"]
        }


class TestHotpotqaReport(unittest.TestCase):
    def _tmp_path(self) -> Path:
        folder = tempfile.TemporaryDirectory(prefix="cygnus-test-")
        self.addCleanup(folder.cleanup)
        return Path(folder.name)

    def test_empty_run_dir_marks_all_five_sections_incomplete(self):
        tmp_path = self._tmp_path()
        run_dir = tmp_path / "cygnus" / "hotpotqa-full-empty" / "runs"
        run_dir.mkdir(parents=True)

        report = HotpotQaReportBuilder().build(run_dir)

        payload = report.as_dict()
        assert [section["criterion_id"] for section in payload["sections"]] == SECTION_IDS
        assert set(ReportSectionReader().statuses(payload).values()) == {"INCOMPLETE"}
        assert payload["overall_status"] == "INCOMPLETE"
        assert payload["persistent_paths"]["run_dir"] == str(run_dir)
        assert payload["persistent_paths"]["ckpt_dir"] == str(
            run_dir.parent / "checkpoints"
        )
        assert not (run_dir.parent / "checkpoints").exists()

    def test_complete_smoke_run_judges_only_its_channel_and_not_quality(self):
        tmp_path = self._tmp_path()
        fixture = ReportRunFixture(tmp_path, mode="smoke")
        fixture.complete(include_evaluation=False)

        report = HotpotQaReportBuilder().build(fixture.run_dir)
        payload = report.as_dict()
        statuses = ReportSectionReader().statuses(payload)

        assert statuses == {
            "local_contract": "PASS",
            "smoke_channel": "PASS",
            "full_training": "INCOMPLETE",
            "checkpoint_integrity": "PASS",
            "held_out_evaluation": "INCOMPLETE",
        }
        assert payload["overall_status"] == "INCOMPLETE"
        smoke_details = next(
            section["details"]
            for section in payload["sections"]
            if section["criterion_id"] == "smoke_channel"
        )
        assert "accuracy" not in smoke_details
        assert "auroc" not in smoke_details
        assert "brier_score" not in smoke_details
        assert payload["held_out"] == {}
        markdown = HotpotQaReportWriter().render(payload)
        assert "smoke 只判通道" in markdown

    def test_complete_full_run_with_smoke_channel_passes_all_five_sections(self):
        tmp_path = self._tmp_path()
        smoke = ReportRunFixture(tmp_path / "smoke", mode="smoke")
        smoke.complete(include_evaluation=False)
        full = ReportRunFixture(tmp_path / "full", mode="full")
        full.complete()

        report = HotpotQaReportBuilder().build(
            full.run_dir,
            smoke_run_dir=smoke.run_dir,
            publish_location="https://github.com/org/repo/releases/tag/run-1",
        )
        payload = report.as_dict()

        assert ReportSectionReader().statuses(payload) == {
            section_id: "PASS" for section_id in SECTION_IDS
        }
        assert payload["overall_status"] == "PASS"
        assert payload["run_name"] == full.run_name
        assert payload["experiment_mode"] == "full"
        assert payload["instance"] == "instance-1"
        assert payload["resources"]["n_gpus_per_node"] == 8
        assert payload["start_state"] == "prepared"
        assert payload["end_state"] == "succeeded"
        assert payload["publish_location"] == (
            "https://github.com/org/repo/releases/tag/run-1"
        )
        assert payload["persistent_paths"]["ckpt_dir"] == str(full.ckpt_dir)
        assert payload["persistent_paths"]["evidence_dir"] == str(full.layout.evidence_dir)
        held_out = payload["held_out"]
        assert held_out["recomputed"]["n"] == 500
        assert held_out["counts"]["missing_examples"] == 0
        assert held_out["counts"]["parse_failures"] == 2
        assert held_out["counts"]["reask_count"] == 3
        assert held_out["counts"]["judge_parse_failures"] == 4
        assert held_out["counts"]["truncated_examples"] == 1
        assert held_out["metrics"]["accuracy"] == held_out["recomputed"]["accuracy"]
        assert "Big-Math" in " ".join(payload["scope_notes"])
        assert "不代表" in payload["sections"][2]["evidence"]

    def test_nonzero_exit_code_fails_the_run_sections(self):
        tmp_path = self._tmp_path()
        fixture = ReportRunFixture(tmp_path, mode="full")
        fixture.complete()
        fixture.write_exit_code(1)

        payload = HotpotQaReportBuilder().build(fixture.run_dir).as_dict()
        statuses = ReportSectionReader().statuses(payload)

        assert statuses["full_training"] == "FAIL"
        assert statuses["checkpoint_integrity"] == "FAIL"
        assert statuses["held_out_evaluation"] == "FAIL"
        assert payload["overall_status"] == "FAIL"
        assert payload["end_state"] == "failed_exit_1"

    def test_missing_exit_code_keeps_the_run_incomplete(self):
        tmp_path = self._tmp_path()
        fixture = ReportRunFixture(tmp_path, mode="full")
        fixture.complete()
        (fixture.run_dir / "exit_code").unlink()

        payload = HotpotQaReportBuilder().build(fixture.run_dir).as_dict()
        statuses = ReportSectionReader().statuses(payload)

        assert statuses["local_contract"] == "PASS"
        assert statuses["full_training"] == "INCOMPLETE"
        assert statuses["checkpoint_integrity"] == "INCOMPLETE"
        assert payload["overall_status"] == "INCOMPLETE"
        assert payload["end_state"] == "not_finished"

    def test_missing_final_checkpoint_keeps_checkpoint_section_incomplete(self):
        tmp_path = self._tmp_path()
        fixture = ReportRunFixture(tmp_path, mode="full")
        fixture.complete()
        fixture.write_checkpoints(skip_step=312)
        shutil.rmtree(fixture.ckpt_dir / "global_step_312", ignore_errors=True)

        payload = HotpotQaReportBuilder().build(fixture.run_dir).as_dict()

        assert (
            ReportSectionReader().statuses(payload)["checkpoint_integrity"] == "INCOMPLETE"
        )
        checkpoint = next(
            section
            for section in payload["sections"]
            if section["criterion_id"] == "checkpoint_integrity"
        )
        assert "312" in checkpoint["evidence"]

    def test_local_contract_rejects_tampered_frozen_record(self):
        tmp_path = self._tmp_path()
        fixture = ReportRunFixture(tmp_path, mode="full")
        fixture.complete()
        record_path = fixture.layout.launch_record
        record = json.loads(record_path.read_text(encoding="utf-8"))
        record["reward"]["shape"] = "bimodal"
        record_path.write_text(json.dumps(record), encoding="utf-8")

        payload = HotpotQaReportBuilder().build(fixture.run_dir).as_dict()

        assert ReportSectionReader().statuses(payload)["local_contract"] == "FAIL"
        assert payload["overall_status"] == "FAIL"

    def test_held_out_evaluation_requires_500_unique_bound_examples(self):
        tmp_path = self._tmp_path()
        fixture = ReportRunFixture(tmp_path, mode="full")
        fixture.complete()
        evaluation_dir = fixture.run_dir / "evaluation" / "global_step_312"
        generations_path = evaluation_dir / "generations.jsonl"
        lines = generations_path.read_text(encoding="utf-8").splitlines()
        generations_path.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")

        payload = HotpotQaReportBuilder().build(fixture.run_dir).as_dict()
        assert (
            ReportSectionReader().statuses(payload)["held_out_evaluation"] == "INCOMPLETE"
        )
        assert payload["held_out"]["counts"]["missing_examples"] == 1

    def test_held_out_evaluation_rejects_duplicate_examples(self):
        tmp_path = self._tmp_path()
        fixture = ReportRunFixture(tmp_path, mode="full")
        fixture.write_metrics()
        fixture.write_reward_and_deferred()
        fixture.write_exit_code(0)
        fixture.write_checkpoints()
        fixture.write_held_out_evaluation(duplicate_last=True)

        payload = HotpotQaReportBuilder().build(fixture.run_dir).as_dict()
        assert ReportSectionReader().statuses(payload)["held_out_evaluation"] == "FAIL"
        assert payload["overall_status"] == "FAIL"

    def test_held_out_evaluation_rejects_wrong_checkpoint_binding(self):
        tmp_path = self._tmp_path()
        fixture = ReportRunFixture(tmp_path, mode="full")
        fixture.write_metrics()
        fixture.write_reward_and_deferred()
        fixture.write_exit_code(0)
        fixture.write_checkpoints()
        fixture.write_held_out_evaluation(checkpoint_step=312)
        summary_path = fixture.run_dir / "evaluation" / "global_step_312" / "summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        summary["metadata"]["checkpoint_step"] = 234
        summary_path.write_text(json.dumps(summary), encoding="utf-8")

        payload = HotpotQaReportBuilder().build(fixture.run_dir).as_dict()
        assert ReportSectionReader().statuses(payload)["held_out_evaluation"] == "FAIL"
        assert "234" in str(payload["sections"][4]["evidence"])

    def test_held_out_evaluation_rejects_mismatched_recomputed_metrics(self):
        tmp_path = self._tmp_path()
        fixture = ReportRunFixture(tmp_path, mode="full")
        fixture.write_metrics()
        fixture.write_reward_and_deferred()
        fixture.write_exit_code(0)
        fixture.write_checkpoints()
        fixture.write_held_out_evaluation()
        summary_path = fixture.run_dir / "evaluation" / "global_step_312" / "summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        summary["results"][0]["accuracy"] = 0.99
        summary_path.write_text(json.dumps(summary), encoding="utf-8")

        payload = HotpotQaReportBuilder().build(fixture.run_dir).as_dict()
        assert ReportSectionReader().statuses(payload)["held_out_evaluation"] == "FAIL"

    def test_held_out_evaluation_rejects_incomplete_generation_protocol(self):
        tmp_path = self._tmp_path()
        fixture = ReportRunFixture(tmp_path, mode="full")
        fixture.write_metrics()
        fixture.write_reward_and_deferred()
        fixture.write_exit_code(0)
        fixture.write_checkpoints()
        fixture.write_held_out_evaluation()
        summary_path = fixture.run_dir / "evaluation" / "global_step_312" / "summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        summary["metadata"]["generation"]["temperature"] = 0.7
        summary_path.write_text(json.dumps(summary), encoding="utf-8")

        payload = HotpotQaReportBuilder().build(fixture.run_dir).as_dict()
        assert ReportSectionReader().statuses(payload)["held_out_evaluation"] == "FAIL"

    def test_report_cli_writes_json_and_markdown_reports(self):
        tmp_path = self._tmp_path()
        fixture = ReportRunFixture(tmp_path, mode="full")
        fixture.complete()

        exit_code = HotpotQaReportCommand().run(
            [
                str(fixture.run_dir),
                "--publish-location",
                "https://github.com/org/repo/releases/tag/run-2",
            ]
        )

        assert exit_code == 0
        report_path = fixture.run_dir / "report.json"
        markdown_path = fixture.run_dir / "report.md"
        assert report_path.is_file()
        assert markdown_path.is_file()
        payload = json.loads(report_path.read_text(encoding="utf-8"))
        assert payload["publish_location"] == (
            "https://github.com/org/repo/releases/tag/run-2"
        )
        assert [section["criterion_id"] for section in payload["sections"]] == SECTION_IDS
        markdown = markdown_path.read_text(encoding="utf-8")
        assert "本地合同" in markdown
        assert "smoke 通道" in markdown
        assert "full 训练" in markdown
        assert "checkpoint 完整性" in markdown
        assert "held-out 评测" in markdown

    def test_smoke_rejects_scoring_weights_from_a_future_trainer_step(self):
        tmp_path = self._tmp_path()
        fixture = ReportRunFixture(tmp_path, mode="smoke")
        fixture.complete(include_evaluation=False)
        path = fixture.run_dir / "deferred_scoring_summary.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["by_step"] = {
            str(step): {"n": 2048, "scoring_weight_steps": {str(step - 1): 2048}}
            for step in range(1, 5)
        }
        payload["by_step"]["3"]["scoring_weight_steps"] = {"7": 2048}
        path.write_text(json.dumps(payload), encoding="utf-8")

        report = HotpotQaReportBuilder().build(fixture.run_dir).as_dict()

        assert ReportSectionReader().statuses(report)["smoke_channel"] == "FAIL"
        assert "7" in report["sections"][1]["evidence"]

    def test_held_out_rejects_synchronized_forged_outcome_and_accuracy(self):
        tmp_path = self._tmp_path()
        fixture = ReportRunFixture(tmp_path, mode="full")
        fixture.complete()
        evaluation = fixture.run_dir / "evaluation" / "global_step_312"
        path = evaluation / "generations.jsonl"
        records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        for record in records:
            record["outcome"] = 1
        path.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")
        summary_path = evaluation / "summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        summary["results"][0]["accuracy"] = 1.0
        summary_path.write_text(json.dumps(summary), encoding="utf-8")

        report = HotpotQaReportBuilder().build(fixture.run_dir).as_dict()

        assert ReportSectionReader().statuses(report)["held_out_evaluation"] == "FAIL"
        assert report["held_out"]["recomputed"]["accuracy"] == 0.5

    def test_full_training_cannot_pass_without_recoverable_final_checkpoint(self):
        tmp_path = self._tmp_path()
        fixture = ReportRunFixture(tmp_path, mode="full")
        fixture.complete()
        shutil.rmtree(fixture.ckpt_dir / "global_step_312")

        report = HotpotQaReportBuilder().build(fixture.run_dir).as_dict()
        statuses = ReportSectionReader().statuses(report)

        assert statuses["checkpoint_integrity"] == "INCOMPLETE"
        assert statuses["full_training"] == "INCOMPLETE"
        assert "checkpoint" in report["sections"][2]["evidence"]

    def test_smoke_requires_actual_samples_covering_all_eight_cards(self):
        tmp_path = self._tmp_path()
        fixture = ReportRunFixture(tmp_path, mode="smoke")
        fixture.complete(include_evaluation=False)
        fixture.run_dir.joinpath("hy_smi.log").write_text(
            "=== 2026-12-16T12:00:00Z title=device_sample_failure "
            "command=hy-smi exit_code=None error=command not found ===\n",
            encoding="utf-8",
        )

        report = HotpotQaReportBuilder().build(fixture.run_dir).as_dict()
        statuses = ReportSectionReader().statuses(report)

        assert statuses["smoke_channel"] == "INCOMPLETE"
        assert report["sections"][1]["details"]["device_evidence"]["failure_count"] == 1

    def test_smoke_accepts_a_real_complete_eight_card_sample(self):
        tmp_path = self._tmp_path()
        fixture = ReportRunFixture(tmp_path, mode="smoke")
        fixture.complete(include_evaluation=False)
        cards = "".join(
            f"HCU[{card}] : HCU util in last second : {card + 10}%\n"
            f"HCU[{card}] : vram Total Used Memory (MiB): {32_000 + card}\n"
            for card in range(8)
        )
        fixture.run_dir.joinpath("hy_smi.log").write_text(
            "=== 2026-12-16T12:00:00Z title=device_sample "
            "command=hy-smi exit_code=0 ===\n"
            + cards
            + "=== 2026-12-16T12:00:00Z end_device_sample ===\n",
            encoding="utf-8",
        )

        report = HotpotQaReportBuilder().build(fixture.run_dir).as_dict()

        assert ReportSectionReader().statuses(report)["smoke_channel"] == "PASS"
        assert report["sections"][1]["details"]["device_evidence"]["observed_cards"] == list(range(8))

    def test_full_admission_selects_only_an_independent_current_revision_smoke(self):
        tmp_path = self._tmp_path()
        smoke = ReportRunFixture(tmp_path / "smoke", mode="smoke")
        smoke.complete(include_evaluation=False)
        admission = HotpotQaSmokeAdmission()

        selected = admission.select(
            smoke.persistent / "cygnus", "abcdef1", "hotpotqa-full-new"
        )
        assert selected == smoke.run_dir
        with pytest.raises(ValueError, match="revision"):
            admission.select(
                smoke.persistent / "cygnus", "different", "hotpotqa-full-new"
            )
        with pytest.raises(ValueError):
            admission.select(
                smoke.persistent / "cygnus", "abcdef1", smoke.run_name
            )

    def test_smoke_primary_with_full_run_audits_the_full_checkpoint(self):
        tmp_path = self._tmp_path()
        smoke = ReportRunFixture(tmp_path / "smoke", mode="smoke")
        smoke.complete(include_evaluation=False)
        full = ReportRunFixture(tmp_path / "full", mode="full")
        full.complete()
        shutil.rmtree(full.ckpt_dir / "global_step_312")

        report = HotpotQaReportBuilder().build(
            smoke.run_dir, full_run_dir=full.run_dir
        ).as_dict()
        statuses = ReportSectionReader().statuses(report)

        assert statuses["smoke_channel"] == "PASS"
        assert statuses["full_training"] == "INCOMPLETE"
        assert statuses["checkpoint_integrity"] == "INCOMPLETE"
