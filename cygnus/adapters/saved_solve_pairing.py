"""Import exact saved training solves for the two confidence request paths."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

from cygnus.adapters.datasets import DatasetLoader, DatasetSpec
from cygnus.adapters.eval import ModelSpec
from cygnus.adapters.judge import JudgeStatus
from cygnus.adapters.paired_records import (
    JsonlRecordLog,
    QuestionIdentity,
    SolveSegmentRecord,
)


class SavedTrainingSolveImporter:
    """Bind a saved rollout solve to the dataset identity used by pairing."""

    def __init__(
        self,
        path: Path,
        provenance_path: Path,
        rollout_key: str | None = None,
    ) -> None:
        self.path = Path(path)
        self.provenance_path = Path(provenance_path)
        self.rollout_key = rollout_key

    def validate_model(self, model: ModelSpec) -> None:
        """Reject a different evaluation checkpoint before any HTTP call."""
        launch = self._launch_environment()
        if launch["MODEL_PATH"] != model.model_id:
            raise ValueError(
                "saved training solve source model does not match the paired "
                f"evaluation model: {launch['MODEL_PATH']!r} "
                f"!= {model.model_id!r}"
            )

    def import_solves(
        self,
        model: ModelSpec,
        datasets: Sequence[DatasetSpec],
        loader: DatasetLoader,
        output_dir: Path,
    ) -> dict[str, object]:
        rows = JsonlRecordLog(self.path).load()
        if not rows:
            raise ValueError("saved training solve material is empty")
        if not self.provenance_path.is_file():
            raise ValueError("saved training provenance file is missing")
        launch_environment = self._launch_environment()
        self.validate_model(model)
        self._validate_recipe()
        solve_rows = [row for row in rows if row.get("segment_type") == "solve"]
        if self.rollout_key is None:
            if len(solve_rows) != 1:
                raise ValueError(
                    "saved training solve import requires --saved-solve-key "
                    "when the actor batch contains multiple solves"
                )
        else:
            solve_rows = [
                row for row in solve_rows if row.get("key") == self.rollout_key
            ]
        if len(solve_rows) != 1:
            raise ValueError(
                "saved training solve key must select exactly one solve row: "
                f"{self.rollout_key!r}"
            )
        examples = [
            example
            for dataset in datasets
            for example in loader.load(dataset, limit=dataset.limit)
        ]
        records = []
        used = set()
        for row in solve_rows:
            question = str(row.get("question", ""))
            gold = str(row.get("gold_answer", ""))
            matches = [
                (dataset, example)
                for dataset in datasets
                for example in loader.load(dataset, limit=dataset.limit)
                if example.question == question
                and example.gold_answer == gold
            ]
            if len(matches) != 1:
                raise ValueError(
                    "saved training solve must match exactly one selected "
                    f"dataset question and gold answer: {row.get('key')!r}"
                )
            dataset, example = matches[0]
            identity = (dataset.name, example.example_id)
            if identity in used:
                raise ValueError("duplicate saved training solve identity")
            used.add(identity)
            provenance = dict(row.get("training_provenance") or {})
            required = (
                "temperature",
                "top_p",
                "seed",
                "max_response_tokens",
                "source_model_path",
                "source_revision",
            )
            missing = [key for key in required if key not in provenance]
            if missing:
                raise ValueError(
                    f"saved training solve provenance is missing {missing!r}"
                )
            if (
                float(provenance["temperature"]) != 0.7
                or float(provenance["top_p"]) != 1.0
                or int(provenance["seed"]) != 43
                or int(provenance["max_response_tokens"]) != 4096
            ):
                raise ValueError("saved training rollout decoding is not the pinned pilot")
            if (
                str(provenance["source_model_path"]) != model.model_id
                or str(provenance["source_revision"])
                != launch_environment["RUN_SHA"]
            ):
                raise ValueError(
                    "saved training row provenance does not match the frozen "
                    "launch model and source revision"
                )
            provenance.update(
                {
                    "rollout_key": str(row["key"]),
                    "generation_steps": dict(row["generation_steps"]),
                    "source_material": str(self.path),
                    "source_launch_environment": str(self.provenance_path),
                    "source_run_name": launch_environment["RUN_NAME"],
                }
            )
            record = SolveSegmentRecord(
                model=model.name,
                model_id=model.model_id,
                dataset=dataset.name,
                example_id=example.example_id,
                question=example.question,
                question_hash=QuestionIdentity(example.question).digest,
                gold_answer=example.gold_answer,
                solve_segment=str(row["response_text"]),
                outcome=int(row["outcome"]),
                judge_status=JudgeStatus.SUCCESS,
                candidate_answer=None,
                truncated=bool(row["truncated"]),
                finish_reason=(
                    "length" if bool(row["truncated"]) else None
                ),
                temperature=float(provenance["temperature"]),
                max_tokens=int(provenance["max_response_tokens"]),
                seed=int(provenance["seed"]),
                saved_training_provenance=provenance,
            )
            records.append(record)
        if not records:
            raise ValueError("saved training material has no solve rows")
        journal = JsonlRecordLog(Path(output_dir) / "solve_segments.jsonl")
        if journal.path.exists() and journal.load():
            raise ValueError("saved training solve import requires a new output directory")
        for record in records:
            journal.append(record.as_dict())
        return {
            "source_path": str(self.path),
            "source_launch_environment": str(self.provenance_path),
            "source_recipe": str(self._recipe_path()),
            "source_run_name": launch_environment["RUN_NAME"],
            "source_model_path": model.model_id,
            "source_revision": launch_environment["RUN_SHA"],
            "selected_rollout_key": records[0].saved_training_provenance[
                "rollout_key"
            ],
            "imported_solves": len(records),
            "solve_generation": "training_rollout_sampled_not_greedy",
            "confidence_generation": "greedy_temperature_0",
        }

    def _recipe_path(self) -> Path:
        return self.provenance_path.parent / "recipe_overrides.txt"

    def _validate_recipe(self) -> None:
        path = self._recipe_path()
        if not path.is_file():
            raise ValueError("saved training frozen recipe is missing")
        values = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            if line and "=" in line:
                key, value = line.split("=", 1)
                values[key] = value
        expected = {
            "actor_rollout_ref.rollout.temperature": "0.7",
            "actor_rollout_ref.rollout.seed": "43",
            "data.max_response_length": "4096",
        }
        for key, value in expected.items():
            if values.get(key) != value:
                raise ValueError(
                    "saved training frozen recipe does not match the pinned "
                    f"pilot: {key}={values.get(key)!r}, expected {value!r}"
                )

    def _launch_environment(self) -> dict[str, str]:
        values = {}
        for line in self.provenance_path.read_text(encoding="utf-8").splitlines():
            if line and "=" in line:
                key, value = line.split("=", 1)
                values[key] = value
        required = ("RUN_NAME", "RUN_SHA", "MODEL_PATH")
        missing = [key for key in required if not values.get(key)]
        if missing:
            raise ValueError(
                f"saved training launch environment is missing {missing!r}"
            )
        expected = {
            "SCORING_ARM": "rubric-rlcr-st",
            "ST_PILOT": "1",
            "ST_GRADIENT_PILOT": "1",
            "SEGMENT_LOSS_MODE": "joint_token_mean",
            "TOTAL_STEPS": "1",
            "TRAIN_BATCH": "1",
            "ROLLOUT_N": "8",
            "MAX_RESPONSE_LEN": "4096",
            "RESUME_MODE": "disable",
        }
        for key, value in expected.items():
            if values.get(key) != value:
                raise ValueError(
                    "saved training launch is not the pinned one-step ST "
                    f"pilot: {key}={values.get(key)!r}, expected {value!r}"
                )
        return values
