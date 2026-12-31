import unittest
import tempfile
from pathlib import Path
import json

from cygnus.cli.fetch_paper_eval_data import PaperEvalDataFetcher


class FakeReader:
    """Contents reader double that returns one marker per requested path."""

    def __init__(self):
        self.paths = []

    def read(self, path):
        self.paths.append(path)
        return f"content:{path}".encode("utf-8")


class TestPaperDataFetch(unittest.TestCase):
    def _tmp_path(self):
        return Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()

    def test_fetcher_writes_the_save_to_disk_layout(self):
        tmp_path = self._tmp_path()
        reader = FakeReader()
        fetcher = PaperEvalDataFetcher(reader, tmp_path)

        fetcher.fetch_dataset("gpqa")

        target = tmp_path / "gpqa"
        assert json.loads((target / "dataset_dict.json").read_text()) == {
            "splits": ["test"]
        }
        for filename in PaperEvalDataFetcher.SPLIT_FILES:
            path = target / "test" / filename
            assert path.read_bytes() == (
                f"content:data/gpqa/test/{filename}".encode("utf-8")
            )
        assert reader.paths == [
            f"data/gpqa/test/{filename}"
            for filename in PaperEvalDataFetcher.SPLIT_FILES
        ]

    def test_fetcher_covers_the_five_paper_derived_datasets(self):
        assert set(PaperEvalDataFetcher.DATASETS) == {
            "gsm8k",
            "gpqa",
            "commonsenseqa",
            "trivia",
            "hotpot_qa_vanilla",
        }
