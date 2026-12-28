import tempfile
import unittest
from pathlib import Path

import pytest

from cygnus.adapters.data import DatasetSpec
from cygnus.adapters.datasets import HotpotQaRowMapper
from cygnus.adapters.hotpot_qa_data import (
    HotpotQaInputContract,
    HotpotQaParquetExporter,
)
from cygnus.adapters.prompts import GEN_PROMPT
from cygnus.adapters.verl_reward import VerlRolloutReader
from tests.adapters.fakes import (
    FakeDataProto,
    FakeTensor,
    RecordingParquetWriter,
    TokenTableTokenizer,
)
from cygnus.cli.build_hotpot_qa import HotpotQaBuild

MODIFIED_PROBLEM = (
    "Question: Which film did the director of Film X make next? \n\n"
    " Your answer will be verified with exact match score. \n\n"
    "Supporting Information: Paragraph 0 \n\n Support 1 text. \n\n"
    "--------------------------------\n\n"
)


class HotpotQaDataFixture:
    """Builds upstream rows, exported rows, and data specifications."""

    def spec(self, split: str = "train") -> DatasetSpec:
        return DatasetSpec(
            name="hotpot-qa-modified",
            dataset_id="mehuldamani/hotpot_qa",
            split=split,
            question_field="problem",
            answer_field="answer",
            correctness="exact",
        )

    def upstream_row(self, problem: str = MODIFIED_PROBLEM, answer: str = "Film Y"):
        return {
            "id": "5a7a06995542990198eaf1b3",
            "problem": problem,
            "answer": answer,
            "source": "hotpot",
            "type": "bridge",
            "level": "medium",
            "gold_removed": 1,
            "removed_titles": ["Distract 1"],
            "supporting_facts": {"title": ["Support 1"], "sent_id": [0]},
            "context": {"title": ["Support 1"], "sentences": [["Support 1 text."]]},
        }

    def valid_rows(self, split: str, count: int) -> list[dict]:
        return [
            {
                "data_source": "mehuldamani/hotpot_qa",
                "prompt": [
                    {"role": "system", "content": GEN_PROMPT},
                    {
                        "role": "user",
                        "content": f"\n\nPROBLEM: {MODIFIED_PROBLEM}{i}\n\n",
                    },
                ],
                "ability": "qa",
                "reward_model": {"style": "rule", "ground_truth": "Film Y"},
                "extra_info": {
                    "split": split,
                    "index": i,
                    "question": f"{MODIFIED_PROBLEM}{i}",
                    "answer": "Film Y",
                    "source": "hotpot",
                    "source_id": f"id-{split}-{i}",
                    "task": "qa",
                    "correctness": "exact",
                    "judge": "normalized_exact_match",
                },
            }
            for i in range(count)
        ]

    def upstream_dataset_rows(self, count: int, prefix: str) -> list[dict]:
        return [
            self.upstream_row(
                problem=f"Question: q {prefix} {i}?\n\nSupporting Information: ctx {i}",
                answer=f"answer-{prefix}-{i}",
            )
            for i in range(count)
        ]


class UpstreamHotpotLibrary:
    """Records load_dataset calls and serves fixed upstream split rows."""

    def __init__(self, splits):
        self.splits = splits
        self.calls = []

    def load_dataset(self, dataset_id, name=None, split=None):
        self.calls.append((dataset_id, name, split))
        return self.splits[split]


class TestHotpotQaData(unittest.TestCase):
    def setUp(self):
        tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(tmp_dir.cleanup)
        self._tmp_path = Path(tmp_dir.name)
        monkeypatch = pytest.MonkeyPatch()
        self.addCleanup(monkeypatch.undo)
        self._monkeypatch = monkeypatch

    def test_exporter_preserves_modified_problem_without_vanilla_removal(self):
        tmp_path = self._tmp_path
        monkeypatch = self._monkeypatch
        def forbidden_map(self, row, example_id):
            raise AssertionError("vanilla HotpotQaRowMapper must not run on modified data")

        monkeypatch.setattr(HotpotQaRowMapper, "map", forbidden_map)
        library = UpstreamHotpotLibrary({"train": [HotpotQaDataFixture().upstream_row()]})
        writer = RecordingParquetWriter()

        path = HotpotQaParquetExporter(library, writer).export(
            HotpotQaDataFixture().spec("train"), tmp_path
        )

        assert path == tmp_path / "train.parquet"
        assert library.calls == [("mehuldamani/hotpot_qa", None, "train")]
        rows, written_path = writer.calls[0]
        assert written_path == path
        assert len(rows) == 1
        row = rows[0]
        assert row["data_source"] == "mehuldamani/hotpot_qa"
        assert row["ability"] == "qa"
        assert row["prompt"] == [
            {"role": "system", "content": GEN_PROMPT},
            {"role": "user", "content": f"\n\nPROBLEM: {MODIFIED_PROBLEM}\n\n"},
        ]
        assert row["reward_model"] == {"style": "rule", "ground_truth": "Film Y"}
        assert row["extra_info"]["question"] == MODIFIED_PROBLEM
        assert row["extra_info"]["answer"] == "Film Y"
        assert row["extra_info"]["split"] == "train"
        assert row["extra_info"]["index"] == 0
        assert row["extra_info"]["source"] == "hotpot"
        assert row["extra_info"]["source_id"] == "5a7a06995542990198eaf1b3"
        assert row["extra_info"]["gold_removed"] == 1
        assert row["extra_info"]["removed_titles"] == ["Distract 1"]

    def test_exporter_selects_qa_and_normalized_exact_match_metadata(self):
        tmp_path = self._tmp_path
        library = UpstreamHotpotLibrary({"test": [HotpotQaDataFixture().upstream_row()]})
        writer = RecordingParquetWriter()

        HotpotQaParquetExporter(library, writer).export(
            HotpotQaDataFixture().spec("test"), tmp_path
        )

        rows, _ = writer.calls[0]
        row = rows[0]
        assert row["extra_info"]["task"] == "qa"
        assert row["extra_info"]["correctness"] == "exact"
        assert row["extra_info"]["judge"] == "normalized_exact_match"
        assert row["extra_info"]["split"] == "test"
        assert row["extra_info"]["index"] == 0

    def test_exporter_keeps_source_order_and_sequential_indices(self):
        tmp_path = self._tmp_path
        problems = [MODIFIED_PROBLEM + f" row {i}" for i in range(3)]
        library = UpstreamHotpotLibrary(
            {"train": [HotpotQaDataFixture().upstream_row(problem=p) for p in problems]}
        )
        writer = RecordingParquetWriter()

        HotpotQaParquetExporter(library, writer).export(
            HotpotQaDataFixture().spec("train"), tmp_path
        )

        rows, _ = writer.calls[0]
        assert [r["extra_info"]["index"] for r in rows] == [0, 1, 2]
        assert [r["extra_info"]["question"] for r in rows] == problems
        assert [r["prompt"][1]["content"] for r in rows] == [
            f"\n\nPROBLEM: {p}\n\n" for p in problems
        ]

    def test_exporter_supports_test_only_limit_without_touching_source_order(self):
        tmp_path = self._tmp_path
        library = UpstreamHotpotLibrary(
            {
                "train": [
                    HotpotQaDataFixture().upstream_row(MODIFIED_PROBLEM + str(i))
                    for i in range(5)
                ]
            }
        )
        writer = RecordingParquetWriter()

        HotpotQaParquetExporter(library, writer).export(
            HotpotQaDataFixture().spec("train"), tmp_path, limit=2
        )

        rows, _ = writer.calls[0]
        assert len(rows) == 2
        assert [r["extra_info"]["index"] for r in rows] == [0, 1]

    def test_exporter_rejects_non_exact_or_shuffled_spec(self):
        tmp_path = self._tmp_path
        library = UpstreamHotpotLibrary({"train": [HotpotQaDataFixture().upstream_row()]})
        writer = RecordingParquetWriter()

        with pytest.raises(ValueError, match="correctness"):
            HotpotQaParquetExporter(library, writer).export(
                DatasetSpec(
                    name="hotpot-qa-modified",
                    dataset_id="mehuldamani/hotpot_qa",
                    correctness="math",
                ),
                tmp_path,
            )

        with pytest.raises(ValueError, match="shuffle"):
            HotpotQaParquetExporter(library, writer).export(
                DatasetSpec(
                    name="hotpot-qa-modified",
                    dataset_id="mehuldamani/hotpot_qa",
                    correctness="exact",
                    shuffle_seed=42,
                ),
                tmp_path,
            )
        assert writer.calls == []

    def test_full_input_contract_accepts_20000_train_and_500_test(self):
        contract = HotpotQaInputContract()
        train_rows = HotpotQaDataFixture().valid_rows("train", 20_000)
        test_rows = HotpotQaDataFixture().valid_rows("test", 500)

        summary = contract.validate_full(train_rows, test_rows)

        assert summary.train_count == 20_000
        assert summary.test_count == 500

    def test_full_input_contract_rejects_small_sample_exports(self):
        contract = HotpotQaInputContract()

        with pytest.raises(ValueError, match="20,000"):
            contract.validate_full(
                HotpotQaDataFixture().valid_rows("train", 10),
                HotpotQaDataFixture().valid_rows("test", 500),
            )

        with pytest.raises(ValueError, match="500"):
            contract.validate_full(
                HotpotQaDataFixture().valid_rows("train", 20_000),
                HotpotQaDataFixture().valid_rows("test", 20),
            )

    def test_full_input_contract_rejects_train_test_mixing(self):
        contract = HotpotQaInputContract()
        train_rows = HotpotQaDataFixture().valid_rows("train", 20_000)
        test_rows = HotpotQaDataFixture().valid_rows("test", 500)
        test_rows[0]["extra_info"]["split"] = "train"

        with pytest.raises(ValueError, match="split"):
            contract.validate_full(train_rows, test_rows)

        test_rows = HotpotQaDataFixture().valid_rows("test", 500)
        test_rows[0]["extra_info"]["index"] = 0
        train_rows[0] = {
            **train_rows[0],
            "extra_info": dict(test_rows[0]["extra_info"], split="train"),
        }
        with pytest.raises(ValueError, match="overlap|held-out"):
            contract.validate_full(train_rows, test_rows)

    def test_full_input_contract_rejects_missing_or_wrong_judge_metadata(self):
        contract = HotpotQaInputContract()
        test_rows = HotpotQaDataFixture().valid_rows("test", 500)

        for key, bad_value in (
            ("task", "math"),
            ("correctness", "math"),
            ("correctness", None),
            ("judge", "math_verify"),
        ):
            train_rows = HotpotQaDataFixture().valid_rows("train", 20_000)
            if bad_value is None:
                del train_rows[3]["extra_info"][key]
            else:
                train_rows[3]["extra_info"][key] = bad_value
            with pytest.raises(ValueError, match=key):
                contract.validate_full(train_rows, test_rows)

    def test_full_input_contract_rejects_empty_problem_and_bad_fields(self):
        contract = HotpotQaInputContract()
        test_rows = HotpotQaDataFixture().valid_rows("test", 500)

        train_rows = HotpotQaDataFixture().valid_rows("train", 20_000)
        train_rows[7]["extra_info"]["question"] = "   "
        with pytest.raises(ValueError, match="question"):
            contract.validate_full(train_rows, test_rows)

        train_rows = HotpotQaDataFixture().valid_rows("train", 20_000)
        train_rows[7]["reward_model"]["ground_truth"] = ""
        with pytest.raises(ValueError, match="ground_truth|answer"):
            contract.validate_full(train_rows, test_rows)

        train_rows = HotpotQaDataFixture().valid_rows("train", 20_000)
        train_rows[7]["extra_info"]["index"] = 9
        with pytest.raises(ValueError, match="index"):
            contract.validate_full(train_rows, test_rows)

    def test_recovered_rollout_fields_do_not_depend_on_prompt_text(self):
        contract = HotpotQaInputContract()
        row = HotpotQaDataFixture().valid_rows("train", 1)[0]
        row["prompt"] = [{"role": "user", "content": "garbled"}]

        recovered = contract.recover_example(row)

        assert recovered.question == row["extra_info"]["question"]
        assert recovered.gold_answer == "Film Y"
        assert recovered.split == "train"
        assert recovered.index == 0


class InMemoryParquetStore:
    """Parquet writer/reader double storing rows by path."""

    def __init__(self):
        self.tables = {}

    def write(self, rows, path):
        self.tables[Path(path)] = [dict(row) for row in rows]

    def read(self, path):
        return list(self.tables[Path(path)])


class SplitDatasetLibrary:
    def __init__(self, splits):
        self.splits = splits

    def load_dataset(self, dataset_id, name=None, split=None):
        return self.splits[split]

    def load_from_disk(self, path):
        return self.splits


class TestHotpotQaData2(unittest.TestCase):
    def setUp(self):
        tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(tmp_dir.cleanup)
        self._tmp_path = Path(tmp_dir.name)

    def test_build_command_exports_train_and_test_and_writes_manifest(self):
        tmp_path = self._tmp_path
        store = InMemoryParquetStore()
        library = SplitDatasetLibrary(
            {
                "train": HotpotQaDataFixture().upstream_dataset_rows(3, "tr"),
                "test": HotpotQaDataFixture().upstream_dataset_rows(2, "te"),
            }
        )
        command = HotpotQaBuild(
            dataset_library=library,
            writer=store,
            reader=store,
        )

        exit_code = command.run(
            ["--output-dir", str(tmp_path), "--limit-train", "3", "--limit-test", "2"]
        )

        assert exit_code == 0
        train_rows = store.tables[tmp_path / "train.parquet"]
        test_rows = store.tables[tmp_path / "test.parquet"]
        assert len(train_rows) == 3
        assert len(test_rows) == 2
        assert train_rows[0]["extra_info"]["question"] == (
            "Question: q tr 0?\n\nSupporting Information: ctx 0"
        )
        assert test_rows[1]["reward_model"]["ground_truth"] == "answer-te-1"
        assert test_rows[1]["extra_info"]["split"] == "test"
        assert (tmp_path / "manifest.json").exists()

    def test_build_command_full_validation_rejects_small_exports(self):
        tmp_path = self._tmp_path
        store = InMemoryParquetStore()
        library = SplitDatasetLibrary(
            {
                "train": HotpotQaDataFixture().upstream_dataset_rows(3, "tr"),
                "test": HotpotQaDataFixture().upstream_dataset_rows(2, "te"),
            }
        )
        command = HotpotQaBuild(
            dataset_library=library,
            writer=store,
            reader=store,
        )
        command.run(
            ["--output-dir", str(tmp_path), "--limit-train", "3", "--limit-test", "2"]
        )

        with pytest.raises(ValueError, match="20,000"):
            command.run(["--output-dir", str(tmp_path), "--validate-full"])

    def test_full_input_contract_rejects_duplicate_train_indices_and_missing_fields(self):
        contract = HotpotQaInputContract()
        test_rows = HotpotQaDataFixture().valid_rows("test", 500)

        train_rows = HotpotQaDataFixture().valid_rows("train", 20_000)
        train_rows[5]["extra_info"]["index"] = 4
        with pytest.raises(ValueError, match="index"):
            contract.validate_full(train_rows, test_rows)

        train_rows = HotpotQaDataFixture().valid_rows("train", 20_000)
        train_rows[5]["extra_info"]["index"] = True
        with pytest.raises(ValueError, match="index"):
            contract.validate_full(train_rows, test_rows)

        train_rows = HotpotQaDataFixture().valid_rows("train", 20_000)
        del train_rows[5]["extra_info"]
        with pytest.raises(ValueError, match="extra_info"):
            contract.validate_full(train_rows, test_rows)

        train_rows = HotpotQaDataFixture().valid_rows("train", 20_000)
        del train_rows[5]["extra_info"]["answer"]
        with pytest.raises(ValueError, match="answer"):
            contract.validate_full(train_rows, test_rows)

        train_rows = HotpotQaDataFixture().valid_rows("train", 20_000)
        train_rows[5]["ability"] = "math"
        with pytest.raises(ValueError, match="ability"):
            contract.validate_full(train_rows, test_rows)

        train_rows = HotpotQaDataFixture().valid_rows("train", 20_000)
        train_rows[5]["prompt"] = []
        with pytest.raises(ValueError, match="prompt"):
            contract.validate_full(train_rows, test_rows)

    def test_full_input_contract_rejects_duplicate_source_ids_within_test(self):
        contract = HotpotQaInputContract()
        train_rows = HotpotQaDataFixture().valid_rows("train", 20_000)
        test_rows = HotpotQaDataFixture().valid_rows("test", 500)
        test_rows[3]["extra_info"]["source_id"] = test_rows[1]["extra_info"]["source_id"]
        test_rows[3]["extra_info"]["question"] = test_rows[1]["extra_info"]["question"]

        with pytest.raises(ValueError, match="overlap"):
            contract.validate_full(train_rows, test_rows)

    def test_verl_reward_reader_recovers_question_and_answer_from_exported_row(self):
        exported = HotpotQaDataFixture().valid_rows("train", 1)[0]
        question = exported["extra_info"]["question"]
        tokenizer = TokenTableTokenizer(
            {1: "ignored", 2: "<think>t</think><answer>Film Y</answer>"}
        )
        batch = FakeDataProto(
            batch={
                "prompts": FakeTensor([[1]]),
                "responses": FakeTensor([[2]]),
                "attention_mask": FakeTensor([[1, 1]]),
            },
            non_tensor_batch={
                "reward_model": [exported["reward_model"]],
                "extra_info": [exported["extra_info"]],
                "raw_prompt": [exported["prompt"]],
            },
        )

        record = VerlRolloutReader(tokenizer).records(batch)[0]

        assert record.question == question
        assert record.gold_answer == "Film Y"
        assert record.group_id == "index-0"
