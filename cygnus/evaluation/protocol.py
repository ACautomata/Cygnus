"""Evaluation model protocol rules and legacy protocol evidence."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence


@dataclass(frozen=True)
class ProtocolEvidence:
    """Operator-supplied launch evidence bound to one summary artifact.

    Old frozen summaries predate the ``max_model_len`` metadata field. This
    record makes their launch parameter explicit while binding it to the exact
    summary bytes and a raw launch artifact by SHA-256.
    """

    summary_sha256: str
    max_model_len: int
    source: Path
    source_sha256: str

    MAX_MODEL_LEN_PATTERN = re.compile(
        r"(?i)max[_ -]?model[_ -]?len[^\d]{0,16}(\d+)"
    )
    SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")

    @classmethod
    def load(cls, path: Path) -> ProtocolEvidence:
        source_path = Path(path)
        try:
            payload = json.loads(source_path.read_text(encoding="utf-8"))
        except OSError as error:
            raise ValueError(
                f"{source_path}: cannot read protocol evidence: "
                f"{error.strerror or error}"
            ) from error
        except json.JSONDecodeError as error:
            raise ValueError(
                f"{source_path}: invalid protocol evidence JSON at line "
                f"{error.lineno} column {error.colno}"
            ) from error
        if not isinstance(payload, Mapping):
            raise ValueError(f"{source_path}: protocol evidence must be an object")
        if payload.get("schema_version") != 1:
            raise ValueError(
                f"{source_path}: protocol evidence schema_version must be 1"
            )
        summary_sha256 = payload.get("summary_sha256")
        if (
            not isinstance(summary_sha256, str)
            or not cls.SHA256_PATTERN.match(summary_sha256)
        ):
            raise ValueError(
                f"{source_path}: protocol evidence summary_sha256 must be "
                "64 lowercase hex characters"
            )
        max_model_len = payload.get("max_model_len")
        if (
            isinstance(max_model_len, bool)
            or not isinstance(max_model_len, int)
            or max_model_len < EvaluationProtocol.MIN_MAX_MODEL_LEN
        ):
            raise ValueError(
                f"{source_path}: protocol evidence max_model_len must be an "
                f"integer of at least {EvaluationProtocol.MIN_MAX_MODEL_LEN}"
            )
        raw_source = payload.get("source")
        if not isinstance(raw_source, str) or not raw_source.strip():
            raise ValueError(
                f"{source_path}: protocol evidence source must be a non-empty path"
            )
        raw_source_sha256 = payload.get("source_sha256")
        if (
            not isinstance(raw_source_sha256, str)
            or not cls.SHA256_PATTERN.match(raw_source_sha256)
        ):
            raise ValueError(
                f"{source_path}: protocol evidence source_sha256 must be "
                "64 lowercase hex characters"
            )
        resolved_source = Path(raw_source)
        if not resolved_source.is_absolute():
            resolved_source = source_path.resolve().parent / resolved_source
        try:
            content = resolved_source.read_bytes()
        except OSError as error:
            raise ValueError(
                f"{source_path}: cannot read protocol evidence source "
                f"{resolved_source}: {error.strerror or error}"
            ) from error
        actual_source_sha256 = hashlib.sha256(content).hexdigest()
        if actual_source_sha256 != raw_source_sha256:
            raise ValueError(
                f"{source_path}: protocol evidence source_sha256 mismatch for "
                f"{resolved_source} (expected {raw_source_sha256}, got "
                f"{actual_source_sha256})"
            )
        text = content.decode("utf-8", errors="replace")
        observed = {
            int(value) for value in cls.MAX_MODEL_LEN_PATTERN.findall(text)
        }
        if max_model_len not in observed:
            raise ValueError(
                f"{source_path}: protocol evidence source {resolved_source} "
                f"does not record max_model_len {max_model_len}"
            )
        return cls(
            summary_sha256=summary_sha256,
            max_model_len=max_model_len,
            source=resolved_source,
            source_sha256=raw_source_sha256,
        )


    def as_dict(self) -> dict[str, object]:
        return {
            "max_model_len": self.max_model_len,
            "summary_sha256": self.summary_sha256,
            "source": str(self.source),
            "source_sha256": self.source_sha256,
        }


class ProtocolEvidenceCatalog:
    """Protocol evidence records available for legacy summary validation."""

    def __init__(self, records: Sequence[ProtocolEvidence] = ()) -> None:
        self.records = tuple(records)

    def for_summary(self, summary_sha256: str | None) -> ProtocolEvidence | None:
        matches = [
            record
            for record in self.records
            if record.summary_sha256 == summary_sha256
        ]
        if len(matches) > 1:
            values = {record.max_model_len for record in matches}
            if len(values) > 1:
                raise ValueError(
                    "protocol evidence records disagree on max_model_len for "
                    f"summary {summary_sha256}"
                )
        return matches[0] if matches else None

    def describe(self, records: Sequence[ProtocolEvidence]) -> list[dict[str, object]]:
        return [
            record.as_dict()
            for record in records
        ]


class EvaluationProtocol:
    """Business rules binding evaluation summaries to the paper protocol."""

    MIN_MAX_MODEL_LEN = 12288
    REQUIRED_MAX_TOKENS = 4096
    REQUIRED_TEMPERATURE = 0.0
    JUDGE_MODEL_NAME = "Llama-3.1-8B-Instruct"
    JUDGE_TEMPERATURE = 0.0

    def validate_model_entry(
        self,
        model_name: str,
        metadata: Mapping[str, object],
        expected_prompt: str,
        expected_confidence_source: str,
    ) -> None:
        models = metadata.get("models")
        if not isinstance(models, list) or not models or not isinstance(models[0], Mapping):
            raise ValueError(f"{model_name} model metadata is missing")
        model_entry = models[0]
        if model_entry.get("prompt_name") != expected_prompt:
            raise ValueError(
                f"{model_name} prompt_name must be {expected_prompt!r}, got "
                f"{model_entry.get('prompt_name')!r}"
            )
        if model_entry.get("confidence_source") != expected_confidence_source:
            raise ValueError(
                f"{model_name} confidence_source must be "
                f"{expected_confidence_source!r}, got "
                f"{model_entry.get('confidence_source')!r}"
            )
        if not str(model_entry.get("model_id") or "").strip():
            raise ValueError(f"{model_name} checkpoint path (model_id) is missing")

    def validate_decoding(
        self, model_name: str, metadata: Mapping[str, object]
    ) -> Mapping[str, object]:
        generation = metadata.get("generation")
        if not isinstance(generation, Mapping):
            raise ValueError(f"{model_name} generation metadata must be an object")
        if (
            generation.get("temperature") != self.REQUIRED_TEMPERATURE
            or generation.get("max_tokens") != self.REQUIRED_MAX_TOKENS
        ):
            raise ValueError(
                f"{model_name} evaluation requires greedy decoding "
                "(temperature=0.0) and max_tokens=4096"
            )
        return generation

    def resolve_max_model_len(
        self,
        model_name: str,
        metadata: Mapping[str, object],
        summary_sha256: str | None,
        evidence: ProtocolEvidenceCatalog,
    ) -> ProtocolEvidence | None:
        generation = self.validate_decoding(model_name, metadata)
        declared = generation.get("max_model_len")
        matched = evidence.for_summary(summary_sha256)
        if declared is None:
            if matched is not None:
                return matched
            if evidence.records:
                raise ValueError(
                    f"{model_name} protocol evidence summary_sha256 mismatch: "
                    f"no evidence is bound to summary digest {summary_sha256}"
                )
            raise ValueError(
                f"{model_name} max_model_len is missing from generation "
                "metadata and no protocol evidence matches this summary"
            )
        if isinstance(declared, bool) or not isinstance(declared, int):
            raise ValueError(
                f"{model_name} max_model_len must be an integer, got {declared!r}"
            )
        if declared < self.MIN_MAX_MODEL_LEN:
            raise ValueError(
                f"{model_name} max_model_len {declared} is below "
                f"{self.MIN_MAX_MODEL_LEN}"
            )
        if matched is not None and matched.max_model_len != declared:
            raise ValueError(
                f"{model_name} max_model_len {declared} conflicts with protocol "
                f"evidence {matched.max_model_len}"
            )
        return None

    def validate_judge(
        self, model_name: str, metadata: Mapping[str, object]
    ) -> None:
        judge = metadata.get("judge")
        if not isinstance(judge, Mapping):
            raise ValueError(f"{model_name} judge metadata is missing")
        model_id = judge.get("model_id")
        if not isinstance(model_id, str) or not model_id.strip():
            raise ValueError(
                f"{model_name} judge model_id is missing; expected "
                f"{self.JUDGE_MODEL_NAME}"
            )
        normalized = model_id.rstrip("/\\").replace("\\", "/").split("/")[-1]
        if normalized != self.JUDGE_MODEL_NAME:
            raise ValueError(
                f"{model_name} judge model_id must identify "
                f"{self.JUDGE_MODEL_NAME}, got {model_id!r}"
            )
        temperature = judge.get("temperature")
        if (
            isinstance(temperature, bool)
            or not isinstance(temperature, (int, float))
            or float(temperature) != self.JUDGE_TEMPERATURE
        ):
            raise ValueError(
                f"{model_name} judge temperature must be 0.0, got {temperature!r}"
            )

    def validate_model_protocol(
        self,
        model_name: str,
        metadata: Mapping[str, object],
        expected_prompt: str,
        expected_confidence_source: str,
        summary_sha256: str | None,
        evidence: ProtocolEvidenceCatalog,
    ) -> ProtocolEvidence | None:
        self.validate_model_entry(
            model_name,
            metadata,
            expected_prompt,
            expected_confidence_source,
        )
        legacy_evidence = self.resolve_max_model_len(
            model_name, metadata, summary_sha256, evidence
        )
        self.validate_judge(model_name, metadata)
        return legacy_evidence
