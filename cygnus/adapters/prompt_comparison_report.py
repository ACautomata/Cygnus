"""Markdown rendering for one saved old/new rubric comparison summary."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping, Sequence


class RubricPromptComparisonReport:
    """Renders measured values without turning missing metrics into zeroes."""

    def __init__(self, payload: Mapping[str, object]) -> None:
        self.payload = dict(payload)
        if "metadata" not in payload or "report" not in payload:
            raise ValueError("prompt comparison summary lacks metadata or report")

    @classmethod
    def load(cls, path: str | Path) -> "RubricPromptComparisonReport":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("prompt comparison summary must be a JSON object")
        return cls(payload)

    def render(self) -> str:
        metadata = self.payload["metadata"]
        report = self.payload["report"]
        models = metadata["models"]
        checkpoint = models[0]["model_id"] if models else "unknown"
        generation = metadata["generation"]
        decision = report["decision"]
        lines = [
            "# Fixed-checkpoint rubric prompt comparison",
            "",
            f"Checkpoint: `{checkpoint}`",
            f"Decoding: greedy (temperature={generation['temperature']}), seed={generation['seed']}",
            f"Evidence status: **{metadata['evidence_status']}**",
            "",
            "Each solve segment and correctness outcome is generated and saved once. "
            "The legacy single-user and reflective requests each receive one generation.",
            "",
            "## Prompt metrics",
            "",
            "| Prompt version | n | valid n | parse rate | AUROC | Brier | evidence proxy | re-solving proxy | length chars p50 / p90 / max |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for version, row in report["versions"].items():
            lengths = row["length_characters"]
            lines.append(
                f"| {version} | {row['n']} | {row['valid_calibration_n']} | "
                f"{self.number(row['parse_rate'])} | {self.number(row['auroc'])} | "
                f"{self.number(row['brier_score'])} | "
                f"{self.number(row['concrete_evidence_rate'])} | "
                f"{self.number(row['re_solving_rate'])} "
                f"(defined n={row['re_solving_defined_n']}, undefined n={row['re_solving_undefined_n']}) | "
                f"{self.number(lengths['p50'])} / {self.number(lengths['p90'])} / {self.number(lengths['max'])} |"
            )
        lines.extend([
            "",
            "Only protocol-valid, non-truncated responses enter AUROC/Brier. "
            "Missing values are `n/a`; no confidence is imputed.",
            "",
            f"Quality diagnostic: `{report['quality_proxy_version']}`. "
            f"{report['quality_proxy_boundary']}",
            "",
            "## Decision",
            "",
            f"Status: **{decision['status']}**",
            f"Reasons: {', '.join(decision['reasons']) if decision['reasons'] else 'none'}",
            "",
            "The reflective rubric remains the planned main-arm prompt unless "
            "the predeclared format/calibration thresholds request human review. "
            "No unreported prompt search is performed. This comparison does not "
            "replace the real scoring-gradient pilot or same-budget training acceptance.",
            "",
        ])
        return "\n".join(lines)

    @staticmethod
    def number(value: object) -> str:
        return "n/a" if value is None else str(value)
