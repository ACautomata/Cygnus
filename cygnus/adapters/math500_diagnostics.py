"""Loads frozen T8 MATH-500 audit artifacts for difference diagnosis."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

from cygnus.evaluation.diagnosis import Math500Diagnostics


class Math500DiagnosticsLoader:
    """Reads and validates the three frozen T8 MATH-500 audit JSON files."""

    REJUDGE_FILES = (
        "math500-RLCR-cygnus-rejudge.json",
        "math500-RLVR-cygnus-rejudge.json",
    )
    DEGENERACY_FILE = "math500-generation-degeneracy-audit.json"

    def load(self, directory: Path) -> Math500Diagnostics:
        root = Path(directory)
        if not root.is_dir():
            raise ValueError(f"{root}: MATH-500 diagnostics directory is missing")
        sources: list[Mapping[str, str]] = []
        rejudge = []
        for name in self.REJUDGE_FILES:
            path = root / name
            payload, digest = self._read(path)
            summary = payload.get("summary")
            if not isinstance(summary, Mapping):
                raise ValueError(f"{path}: rejudge summary is missing")
            records = {
                "model": summary.get("model"),
                "n": summary.get("n"),
                "stored_accuracy": summary.get("stored_accuracy"),
                "recomputed_accuracy": summary.get("recomputed_accuracy"),
                "label_differences": summary.get("label_differences"),
                "verification_errors": summary.get("verification_errors"),
            }
            self._validate_rejudge(records, path)
            rejudge.append(records)
            sources.append(
                {"path": str(path), "sha256": digest}
            )
        path = root / self.DEGENERACY_FILE
        payload, digest = self._read(path)
        raw_results = payload.get("results")
        if not isinstance(raw_results, list):
            raise ValueError(f"{path}: degeneracy results must be a list")
        degeneracy = []
        for raw in raw_results:
            if not isinstance(raw, Mapping):
                raise ValueError(f"{path}: degeneracy result must be an object")
            record = {
                "model": raw.get("model"),
                "n": raw.get("n"),
                "consecutive_word_run_ge_8": raw.get(
                    "consecutive_word_run_ge_8"
                ),
                "consecutive_word_run_ge_20": raw.get(
                    "consecutive_word_run_ge_20"
                ),
                "max_consecutive_word_run": raw.get("max_consecutive_word_run"),
            }
            self._validate_degeneracy(record, path)
            degeneracy.append(record)
        sources.append({"path": str(path), "sha256": digest})
        return Math500Diagnostics(
            rejudge=tuple(rejudge),
            degeneracy=tuple(degeneracy),
            sources=tuple(sources),
        )

    def _read(self, path: Path) -> tuple[dict[str, Any], str]:
        try:
            raw = path.read_bytes()
            payload = json.loads(raw.decode("utf-8"))
        except OSError as error:
            raise ValueError(
                f"{path}: cannot read diagnostic artifact: "
                f"{error.strerror or error}"
            ) from error
        except json.JSONDecodeError as error:
            raise ValueError(
                f"{path}: invalid JSON at line {error.lineno} "
                f"column {error.colno}"
            ) from error
        if not isinstance(payload, dict):
            raise ValueError(f"{path}: diagnostic artifact must be an object")
        return payload, hashlib.sha256(raw).hexdigest()

    def _validate_rejudge(self, record: Mapping[str, Any], path: Path) -> None:
        if not isinstance(record["model"], str) or not record["model"]:
            raise ValueError(f"{path}: rejudge model is missing")
        for key in (
            "n",
            "label_differences",
            "verification_errors",
        ):
            if isinstance(record[key], bool) or not isinstance(record[key], int):
                raise ValueError(f"{path}: rejudge {key} must be an integer")
        for key in ("stored_accuracy", "recomputed_accuracy"):
            value = record[key]
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{path}: rejudge {key} must be a number")

    def _validate_degeneracy(
        self, record: Mapping[str, Any], path: Path
    ) -> None:
        if not isinstance(record["model"], str) or not record["model"]:
            raise ValueError(f"{path}: degeneracy model is missing")
        for key in (
            "n",
            "consecutive_word_run_ge_8",
            "consecutive_word_run_ge_20",
            "max_consecutive_word_run",
        ):
            if isinstance(record[key], bool) or not isinstance(record[key], int):
                raise ValueError(f"{path}: degeneracy {key} must be an integer")
