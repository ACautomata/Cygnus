"""Build the fixed scorer-health slice from the Big-Math Digits test split.

The slice is the first N rows of the test parquet in source order. It is
written as JSONL with the exact prompt, question, and ground truth, so later
runs use identical content in identical order. The data file stays on the
server persistent disk; this script and ``configs/health/slice-500.json`` are
committed.

Example on the training server::

    cd /openbayes/home/cygnus
    PYTHONPATH=src /usr/bin/python3 src/scripts/build_health_slice.py \
        --source-parquet data/big-math-digits/test.parquet \
        --output data/health-slice/health-slice-500.jsonl \
        --size 500
"""

from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path
from typing import Sequence

from cygnus.adapters.health import (
    HealthSliceBuilder,
    HealthSliceLoader,
    HealthSliceWriter,
)


class ParquetRowReader:
    """Reads parquet rows through the HuggingFace datasets library."""

    def read(self, path: Path) -> list[dict[str, object]]:
        datasets = importlib.import_module("datasets")
        table = datasets.load_dataset(
            "parquet", data_files=str(path), split="train"
        )
        return [dict(row) for row in table]


class HealthSliceBuildCommand:
    """The command-line application that freezes one health slice."""

    def __init__(
        self,
        reader: ParquetRowReader | None = None,
        builder: HealthSliceBuilder | None = None,
        writer: HealthSliceWriter | None = None,
        loader: HealthSliceLoader | None = None,
    ) -> None:
        self.reader = reader or ParquetRowReader()
        self.builder = builder or HealthSliceBuilder()
        self.writer = writer or HealthSliceWriter()
        self.loader = loader or HealthSliceLoader()

    def run(self, argv: Sequence[str] | None = None) -> int:
        args = self.build_parser().parse_args(argv)
        source = Path(args.source_parquet)
        rows = self.reader.read(source)
        entries = self.builder.build(rows, size=args.size)
        output = Path(args.output)
        self.writer.write(entries, output)
        signature = self.loader.signature(entries)
        metadata_path = (
            Path(args.metadata) if args.metadata else output.with_suffix(
                output.suffix + ".meta.json"
            )
        )
        payload = {
            "name": args.name,
            "source_parquet": str(source),
            "source_rows": len(rows),
            "dataset_id": args.dataset_id,
            "split": args.split,
            "prompt_name": args.prompt_name,
            "selection": "first rows in source order",
            "size": args.size,
            "output": str(output),
            "signature": signature,
        }
        self.writer.write_metadata(metadata_path, payload)
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    def build_parser(self) -> argparse.ArgumentParser:
        parser = argparse.ArgumentParser(
            description="Build a fixed scorer-health slice as JSONL."
        )
        parser.add_argument(
            "--source-parquet",
            required=True,
            help="Big-Math Digits test parquet in verl schema",
        )
        parser.add_argument(
            "--output",
            required=True,
            help="JSONL slice path",
        )
        parser.add_argument("--size", type=int, default=500)
        parser.add_argument("--name", default="health-slice-500")
        parser.add_argument(
            "--dataset-id", default="mehuldamani/big-math-digits"
        )
        parser.add_argument("--split", default="test")
        parser.add_argument("--prompt-name", default="gen")
        parser.add_argument(
            "--metadata",
            default=None,
            help="metadata JSON path; default <output>.meta.json",
        )
        return parser


def main(argv: Sequence[str] | None = None) -> int:
    return HealthSliceBuildCommand().run(argv)


if __name__ == "__main__":
    raise SystemExit(main())
