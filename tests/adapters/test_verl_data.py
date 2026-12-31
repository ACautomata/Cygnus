from cygnus.adapters.data import (
    BigMathDigitsParquetExporter,
    DatasetSpec,
)
from cygnus.adapters.prompts import GEN_PROMPT, TABC_PROMPT
from tests.adapters.fakes import (
    ExampleDatasets,
    RecordingParquetWriter,
    StaticDatasetLoader,
)
import unittest
import tempfile
from pathlib import Path

SPEC = DatasetSpec(
    name="big-math-digits",
    dataset_id="mehuldamani/big-math-digits",
    split="train",
    question_field="problem",
    answer_field="answer",
)


class TestVerlData(unittest.TestCase):
    def _make_tmp_path(self):
        tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(tmp_dir.cleanup)
        return Path(tmp_dir.name)

    def test_exporter_writes_the_paper_prompt_and_ground_truth(self):
        tmp_path = self._make_tmp_path()
        examples = ExampleDatasets()
        loader = StaticDatasetLoader(
            {"big-math-digits": [examples.make("q1", "What is 3 + 4?", "7")]}
        )
        writer = RecordingParquetWriter()

        path = BigMathDigitsParquetExporter(loader, writer).export(SPEC, tmp_path)

        assert path == tmp_path / "train.parquet"
        rows, written_path = writer.calls[0]
        assert written_path == path
        row = rows[0]
        assert row["data_source"] == "cygnus/big-math-digits"
        assert row["ability"] == "math"
        assert row["prompt"] == [
            {"role": "system", "content": GEN_PROMPT},
            {"role": "user", "content": "\n\nPROBLEM: What is 3 + 4?\n\n"},
        ]
        assert row["reward_model"] == {"style": "rule", "ground_truth": "7"}
        assert row["extra_info"] == {
            "split": "train",
            "index": 0,
            "question": "What is 3 + 4?",
            "answer": "7",
        }

    def test_exporter_uses_the_dataset_split_as_the_file_name(self):
        tmp_path = self._make_tmp_path()
        examples = ExampleDatasets()
        loader = StaticDatasetLoader(
            {"big-math-digits": [examples.make("q1", "What is 3 + 4?", "7")]}
        )
        writer = RecordingParquetWriter()
        spec = DatasetSpec(
            name="big-math-digits",
            dataset_id="mehuldamani/big-math-digits",
            split="test",
            question_field="problem",
            answer_field="answer",
        )

        path = BigMathDigitsParquetExporter(loader, writer).export(spec, tmp_path)

        assert path == tmp_path / "test.parquet"

    def test_exporter_passes_the_limit_to_the_dataset_loader(self):
        tmp_path = self._make_tmp_path()
        examples = ExampleDatasets()
        loader = StaticDatasetLoader(
            {"big-math-digits": [examples.make("q1", "What is 3 + 4?", "7")]}
        )
        writer = RecordingParquetWriter()

        BigMathDigitsParquetExporter(loader, writer).export(
            SPEC, tmp_path, limit=5
        )

        assert loader.requests == [(SPEC, 5)]

    def test_exporter_writes_the_tabc_prompt_for_the_rlcr_preset(self):
        tmp_path = self._make_tmp_path()
        examples = ExampleDatasets()
        loader = StaticDatasetLoader(
            {"big-math-digits": [examples.make("q1", "What is 3 + 4?", "7")]}
        )
        writer = RecordingParquetWriter()

        BigMathDigitsParquetExporter(loader, writer).export(
            SPEC, tmp_path, prompt_name="tabc"
        )

        rows, _ = writer.calls[0]
        row = rows[0]
        assert row["prompt"] == [
            {"role": "system", "content": TABC_PROMPT},
            {"role": "user", "content": "\n\nPROBLEM: What is 3 + 4?\n\n"},
        ]
        assert row["reward_model"] == {"style": "rule", "ground_truth": "7"}
        assert row["extra_info"]["question"] == "What is 3 + 4?"
        assert row["extra_info"]["answer"] == "7"
