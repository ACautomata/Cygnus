"""Fetch the paper's evaluation arrows from the public RLCR repository.

The paper's HF datasets are private, but the same ``save_to_disk`` test splits
are checked into the public ``damanimehul/RLCR`` repository under ``data/``.
This script rebuilds the local dataset directories that
``configs/eval/paper-all.json`` points at.
"""

from __future__ import annotations

import argparse
import base64
import json
import shutil
import urllib.request
from pathlib import Path
from typing import Sequence


class GithubContentsReader:
    """Reads one file from the public repository through the contents API."""

    API = "https://api.github.com/repos/damanimehul/RLCR/contents/"
    BLOBS = "https://api.github.com/repos/damanimehul/RLCR/git/blobs/"

    def get_json(self, url: str) -> dict[str, object]:
        request = urllib.request.Request(
            url,
            headers={
                "Accept": "application/vnd.github+json",
                "User-Agent": "cygnus-paper-data-fetcher",
            },
        )
        with urllib.request.urlopen(request, timeout=60) as response:
            return json.load(response)

    def read(self, path: str) -> bytes:
        payload = self.get_json(self.API + path)
        if payload.get("encoding") == "base64":
            return base64.b64decode(payload["content"])
        blob = self.get_json(self.BLOBS + str(payload["sha"]))
        return base64.b64decode(blob["content"])


class PaperEvalDataFetcher:
    """Writes the test split of each paper dataset as a local dataset."""

    DATASETS = (
        "gsm8k",
        "gpqa",
        "commonsenseqa",
        "trivia",
        "hotpot_qa_vanilla",
    )
    SPLITS = ("test",)
    SPLIT_FILES = (
        "dataset_info.json",
        "state.json",
        "data-00000-of-00001.arrow",
    )

    def __init__(self, reader, output_dir: Path) -> None:
        self.reader = reader
        self.output_dir = Path(output_dir)

    def fetch(self) -> None:
        for name in self.DATASETS:
            self.fetch_dataset(name)

    def fetch_dataset(self, name: str) -> None:
        target = self.output_dir / name
        if target.exists():
            shutil.rmtree(target)
        target.mkdir(parents=True)
        (target / "dataset_dict.json").write_text(
            json.dumps({"splits": list(self.SPLITS)}),
            encoding="utf-8",
        )
        for split in self.SPLITS:
            split_dir = target / split
            split_dir.mkdir(parents=True)
            for filename in self.SPLIT_FILES:
                data = self.reader.read(
                    f"data/{name}/{split}/{filename}"
                )
                (split_dir / filename).write_bytes(data)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Fetch the paper's evaluation arrows from GitHub."
    )
    parser.add_argument(
        "--output-dir",
        default="data/paper-eval",
        help="directory that receives <dataset>/<split>/ files",
    )
    args = parser.parse_args(argv)
    PaperEvalDataFetcher(
        GithubContentsReader(), Path(args.output_dir)
    ).fetch()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
