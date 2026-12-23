"""Generate report.json and report.md for a rubric-rlcr training run.

The old rubric-rlcr arm keeps its three acceptance criteria. A run frozen with
``SCORING_ARM=rubric-rlcr-st`` gets the scoring-gradient arm report instead:
arm provenance (rubric version, prompt hash, scoring sampling, loss weight),
the segment telemetry path, and the evidence gaps that remain until the
training pilot validates the joint segment loss integration.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from cygnus.adapters.run_report import RunReportGenerator
from cygnus.evaluation.protocol import ProtocolEvidence


@dataclass(frozen=True)
class ScoringArmReport:
    """The machine-readable report of one rubric-rlcr-st run."""

    run_name: str
    scoring_arm: str
    rubric_version: str
    prompt_hash: str
    scoring_temperature: str
    scoring_top_p: str
    scoring_loss_weight: str
    segment_loss_mode: str
    segment_loss_integration: str
    segment_telemetry: dict[str, Any]
    reward_diagnostics: dict[str, Any]
    reward_summary: dict[str, Any]
    evidence_gaps: tuple[str, ...]
    overall_status: str
    environment: dict[str, str]

    def as_dict(self) -> dict[str, object]:
        return {
            "run_name": self.run_name,
            "scoring_arm": self.scoring_arm,
            "rubric_version": self.rubric_version,
            "prompt_hash": self.prompt_hash,
            "scoring_temperature": self.scoring_temperature,
            "scoring_top_p": self.scoring_top_p,
            "scoring_loss_weight": self.scoring_loss_weight,
            "segment_loss_mode": self.segment_loss_mode,
            "segment_loss_integration": self.segment_loss_integration,
            "segment_telemetry": dict(self.segment_telemetry),
            "reward_diagnostics": dict(self.reward_diagnostics),
            "reward_summary": dict(self.reward_summary),
            "evidence_gaps": list(self.evidence_gaps),
            "overall_status": self.overall_status,
            "environment": dict(self.environment),
        }


class ScoringArmRunReport:
    """Builds and writes the report of a rubric-rlcr-st run directory."""

    ARM_NAME = "rubric-rlcr-st"
    TELEMETRY_FILE = "segment_update_telemetry.jsonl"
    PILOT_INTEGRATION = "pilot_validation_required"
    REWARD_DIAGNOSTICS_GLOB = "segment-reward-diagnostics-*.jsonl"

    def __init__(self, run_dir: Path) -> None:
        self.run_dir = Path(run_dir)
        self.environment = self.read_environment(self.run_dir)

    @classmethod
    def applies(cls, run_dir: Path) -> bool:
        """Whether the run directory belongs to the scoring-gradient arm."""
        environment = cls.read_environment(Path(run_dir))
        arm = environment.get("SCORING_ARM") or os.environ.get(
            "SCORING_ARM", ""
        )
        return arm == cls.ARM_NAME

    @staticmethod
    def read_environment(run_dir: Path) -> dict[str, str]:
        path = Path(run_dir) / "launch_env.txt"
        if not path.is_file():
            return {}
        values: dict[str, str] = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line or "=" not in line:
                continue
            key, value = line.split("=", 1)
            values[key] = value
        return values

    def generate(self) -> ScoringArmReport:
        report = self.build()
        (self.run_dir / "report.json").write_text(
            json.dumps(report.as_dict(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        (self.run_dir / "report.md").write_text(
            self.markdown(report), encoding="utf-8"
        )
        return report

    def build(self) -> ScoringArmReport:
        environment = self.environment
        diagnostics_dir = Path(
            environment.get("DIAG_DIR")
            or (self.run_dir / "reward_diagnostics")
        )
        telemetry = self.segment_telemetry(diagnostics_dir)
        diagnostics = self.reward_diagnostics(diagnostics_dir)
        reward_summary = self.reward_summary()
        gaps = self.evidence_gaps(environment, telemetry, diagnostics, reward_summary)
        return ScoringArmReport(
            run_name=environment.get("RUN_NAME", self.run_dir.name),
            scoring_arm=environment.get("SCORING_ARM", self.ARM_NAME),
            rubric_version=environment.get("RUBRIC_VERSION", ""),
            prompt_hash=environment.get("SCORING_PROMPT_HASH", ""),
            scoring_temperature=environment.get("SCORING_TEMPERATURE", ""),
            scoring_top_p=environment.get("SCORING_TOP_P", ""),
            scoring_loss_weight=environment.get("SCORING_LOSS_WEIGHT", ""),
            segment_loss_mode=environment.get("SEGMENT_LOSS_MODE", ""),
            segment_loss_integration=environment.get(
                "SEGMENT_LOSS_INTEGRATION", ""
            ),
            segment_telemetry=telemetry,
            reward_diagnostics=diagnostics,
            reward_summary=reward_summary,
            evidence_gaps=tuple(gaps),
            overall_status="INCOMPLETE" if gaps else "PASS",
            environment=dict(environment),
        )

    def segment_telemetry(self, diagnostics_dir: Path) -> dict[str, Any]:
        path = diagnostics_dir / self.TELEMETRY_FILE
        records = self.jsonl(path)
        events = [str(record.get("event", "")) for record in records]
        gradient_norms = [
            value
            for record in records
            for key, value in (record.get("metrics") or {}).items()
            if key.endswith("/gradient_norm") and value is not None
        ]
        direct_records = [
            record
            for record in records
            if record.get("event") == "segment_gradient"
        ]
        direct_valid = [
            record
            for record in direct_records
            if int(record.get("global_step", 0)) == 1
            and record.get("scope")
            == "pre_clip_full_parameter_microbatch_accumulated"
            and all(
                record.get("metrics", {}).get(
                    f"segment/{segment}/gradient_norm"
                )
                is not None
                and record.get("metrics", {}).get(
                    f"segment/{segment}/gradient_norm_status"
                )
                == "available"
                for segment in ("solve", "scoring")
            )
        ]
        actor_records = []
        actor_path = self.run_dir / "metrics.jsonl"
        for record in self.jsonl(actor_path):
            metrics = record.get("metrics") if isinstance(record.get("metrics"), dict) else record
            names = {
                str(key).removeprefix("actor/")
                for key in metrics
            }
            if "segment/solve/loss" in names or "segment/scoring/loss" in names:
                actor_records.append(record)
        return {
            "path": str(path),
            "exists": path.is_file(),
            "records": len(records),
            "expanded_batches": events.count("expanded_batch"),
            "update_plans": events.count("update_plan"),
            "gradient_norm_available": bool(gradient_norms),
            "direct_gradient_available": bool(direct_valid),
            "direct_gradient_records": len(direct_records),
            "direct_gradient_steps": sorted(
                {int(record["global_step"]) for record in direct_valid}
            ),
            "actor_loss_records": len(actor_records),
            "actor_metrics_path": str(actor_path),
        }

    def reward_diagnostics(self, diagnostics_dir: Path) -> dict[str, Any]:
        files = (
            sorted(diagnostics_dir.glob(self.REWARD_DIAGNOSTICS_GLOB))
            if diagnostics_dir.is_dir()
            else []
        )
        rows = sum(len(self.jsonl(path)) for path in files)
        return {
            "directory": str(diagnostics_dir),
            "files": len(files),
            "rows": rows,
        }

    def reward_summary(self) -> dict[str, Any]:
        path = self.run_dir / "reward_summary.json"
        payload = self.json(path)
        return {
            "path": str(path),
            "exists": path.is_file(),
            "n": payload.get("n"),
        }

    def evidence_gaps(
        self,
        environment: Mapping[str, str],
        telemetry: Mapping[str, Any],
        diagnostics: Mapping[str, Any],
        reward_summary: Mapping[str, Any],
    ) -> list[str]:
        gaps: list[str] = []
        if not environment.get("RUBRIC_VERSION") or not environment.get(
            "SCORING_PROMPT_HASH"
        ):
            gaps.append(
                "launch_env.txt is missing the rubric version or prompt hash"
            )
        if (
            environment.get("SEGMENT_LOSS_INTEGRATION", "")
            == self.PILOT_INTEGRATION
        ):
            gaps.append(
                "segment loss integration is pilot_validation_required: the "
                "joint L_solve + lambda*L_scoring actor update must be "
                "confirmed by the training pilot"
            )
        if not telemetry["exists"] or not telemetry["records"]:
            gaps.append(
                f"no segment update telemetry records at {telemetry['path']}"
            )
        elif not telemetry["actor_loss_records"]:
            gaps.append(
                "metrics.jsonl has no segment/solve/loss or "
                "segment/scoring/loss actor records"
            )
        if telemetry["records"] and not telemetry["gradient_norm_available"]:
            gaps.append(
                "per-segment gradient norms are unavailable (evidence gap)"
            )
        if environment.get("ST_PILOT") == "1" and not telemetry[
            "direct_gradient_available"
        ]:
            gaps.append(
                "st-pilot has no direct segment_gradient event from the "
                "patched actor; framework-free update_plan norms are not "
                "FSDP direct gradient evidence"
            )
        if not diagnostics["rows"]:
            gaps.append(
                "no reward diagnostics rows under "
                f"{diagnostics['directory']}"
            )
        if not reward_summary["exists"] or not reward_summary["n"]:
            gaps.append("reward_summary.json is missing or empty")
        exit_code = self.exit_code()
        if exit_code is None:
            gaps.append("run has no exit_code (training did not finish)")
        elif exit_code != 0:
            gaps.append(f"training exited with code {exit_code}")
        return gaps

    def exit_code(self) -> int | None:
        path = self.run_dir / "exit_code"
        if not path.is_file():
            return None
        text = path.read_text(encoding="utf-8").strip()
        return int(text) if text else None

    def markdown(self, report: ScoringArmReport) -> str:
        telemetry = report.segment_telemetry
        diagnostics = report.reward_diagnostics
        diagnostics_dir = Path(diagnostics["directory"])
        lines = [
            "# rubric-rlcr-st 运行报告",
            "",
            f"- 运行名：`{report.run_name}`",
            f"- 臂：`{report.scoring_arm}`",
            f"- 总体状态：**{report.overall_status}**",
            f"- rubric 版本：`{report.rubric_version or '未记录'}`",
            f"- prompt 哈希：`{report.prompt_hash or '未记录'}`",
            f"- 打分段采样：temperature={report.scoring_temperature or '未记录'}，"
            f"top_p={report.scoring_top_p or '未记录'}",
            f"- 打分段 loss 权重：{report.scoring_loss_weight or '未记录'}",
            f"- segment loss 模式：`{report.segment_loss_mode or '未记录'}`",
            f"- segment loss 集成状态：`{report.segment_loss_integration or '未记录'}`",
            "",
            "本报告不套用旧 rubric-rlcr 臂的判据；同预算对照与模式 1/2 判据由八集评测与配对置信度报告给出。",
            "",
            "## 运行产物",
            "",
            "- [冻结配置](launch_env.txt)",
            "- [启动脚本](launch.sh)",
            "- [完整配方覆盖](recipe_overrides.txt)",
            "- [训练日志](train.log)",
            "- [训练指标](metrics.jsonl)",
            f"- [segment 遥测]({self.relative(telemetry['path'])})",
            f"- [奖励诊断目录]({self.relative(str(diagnostics_dir))}/)",
            "- [奖励诊断汇总](reward_summary.json)",
            "",
            "## segment 遥测",
            "",
            f"- 路径：`{telemetry['path']}`",
            f"- 记录数：{telemetry['records']}"
            f"（expanded_batch {telemetry['expanded_batches']}，"
            f"update_plan {telemetry['update_plans']}）",
            f"- 每段梯度范数证据：{'有' if telemetry['gradient_norm_available'] else '缺失'}",
            f"- patched actor 首步直接梯度：{'有' if telemetry['direct_gradient_available'] else '缺失'}"
            f"（事件 {telemetry['direct_gradient_records']}，steps={telemetry['direct_gradient_steps']}）",
            f"- reward diagnostics：{diagnostics['files']} 个文件，{diagnostics['rows']} 行",
            f"- reward_summary：n={report.reward_summary.get('n')}",
            "",
            "## 证据缺口",
            "",
        ]
        if report.evidence_gaps:
            lines.extend(f"- {gap}" for gap in report.evidence_gaps)
        else:
            lines.append("- 无")
        lines.append("")
        return "\n".join(lines)

    def relative(self, path: str) -> str:
        try:
            return str(Path(path).relative_to(self.run_dir))
        except ValueError:
            return path

    @staticmethod
    def jsonl(path: Path) -> list[dict[str, Any]]:
        if not path.is_file():
            return []
        records: list[dict[str, Any]] = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(payload, dict):
                records.append(payload)
        return records

    @staticmethod
    def json(path: Path) -> dict[str, Any]:
        if not path.is_file():
            return {}
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            return {}
        return payload if isinstance(payload, dict) else {}


class RunReportCommand:
    """Command-line entry point for the run report generator."""

    def run(self, argv: Sequence[str] | None = None) -> int:
        args = self.build_parser().parse_args(argv)
        run_dir = Path(args.run_dir)
        if ScoringArmRunReport.applies(run_dir):
            report = ScoringArmRunReport(run_dir).generate()
            print(f"REPORT {run_dir / 'report.md'}")
            print(f"STATUS {report.overall_status}")
            return 0
        try:
            protocol_evidence = tuple(
                ProtocolEvidence.load(Path(path))
                for path in args.protocol_evidence
            )
        except ValueError as error:
            print(f"error: {error}", file=sys.stderr)
            return 2
        report = RunReportGenerator(
            protocol_evidence=protocol_evidence
        ).generate(run_dir)
        print(f"REPORT {run_dir / 'report.md'}")
        print(f"STATUS {report.overall_status}")
        return 0

    def build_parser(self) -> argparse.ArgumentParser:
        parser = argparse.ArgumentParser(
            description=(
                "Evaluate the three rubric-rlcr acceptance criteria from "
                "frozen run artifacts; smoke runs remain INCOMPLETE. A run "
                "frozen with SCORING_ARM=rubric-rlcr-st gets the scoring-arm "
                "report instead."
            )
        )
        parser.add_argument("run_dir", help="run directory on the checkpoint volume")
        parser.add_argument(
            "--protocol-evidence",
            action="append",
            default=[],
            metavar="EVIDENCE_JSON",
            help=(
                "legacy evaluation protocol evidence bound by summary/source "
                "SHA-256; required when the frozen summary predates "
                "max_model_len metadata"
            ),
        )
        return parser


def main(argv: Sequence[str] | None = None) -> int:
    return RunReportCommand().run(argv)


if __name__ == "__main__":
    raise SystemExit(main())
