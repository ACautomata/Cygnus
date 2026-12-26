"""Build the HotPotQA-Modified parquet files for verl and validate full input.

The published ``mehuldamani/hotpot_qa`` dataset already carries the modified
``problem`` and ``answer`` columns. This command wraps ``problem`` in the
standard solve prompt without re-running the vanilla paragraph-removal mapper.
``--limit-train`` / ``--limit-test`` exist for exporter tests only;
``--validate-full`` rejects anything other than 20,000 train / 500 test rows.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

from cygnus.adapters.data import HuggingFaceParquetWriter, ParquetTableWriter
from cygnus.adapters.datasets import DatasetLibrary, DatasetSpec, HuggingFaceDatasetLibrary
from cygnus.adapters.hotpot_qa_data import (
    HotpotQaInputContract,
    HotpotQaManifestWriter,
    HotpotQaParquetExporter,
    ParquetRowReader,
    ParquetRowReaderPort,
)


class HotpotQaBuild:
    """Command that exports HotPotQA-Modified train/test splits for verl."""

    def __init__(
        self,
        dataset_library: DatasetLibrary | None = None,
        writer: ParquetTableWriter | None = None,
        reader: ParquetRowReaderPort | None = None,
        contract: HotpotQaInputContract | None = None,
    ) -> None:
        self.dataset_library = dataset_library or HuggingFaceDatasetLibrary()
        self.writer = writer or HuggingFaceParquetWriter()
        self.reader = reader or ParquetRowReader()
        self.contract = contract or HotpotQaInputContract()

    def run(self, argv: Sequence[str] | None = None) -> int:
        args = self.build_parser().parse_args(argv)
        output_dir = Path(args.output_dir)
        exporter = HotpotQaParquetExporter(
            dataset_library=self.dataset_library,
            writer=self.writer,
        )
        exported: dict[str, Path] = {}
        for split, limit in (("train", args.limit_train), ("test", args.limit_test)):
            spec = DatasetSpec(
                name="hotpot-qa-modified",
                dataset_id=args.dataset_id,
                split=split,
                question_field="problem",
                answer_field="answer",
                correctness="exact",
                local_path=args.local_dataset_path,
            )
            exported[split] = exporter.export(
                spec,
                output_dir,
                limit=limit,
                prompt_name=args.prompt_name,
            )
            print(f"{split}: {exported[split]}")

        train_rows = self.reader.read(exported["train"])
        test_rows = self.reader.read(exported["test"])
        full_validated = False
        if args.validate_full:
            summary = self.contract.validate_full(train_rows, test_rows)
            full_validated = True
            print(
                f"validated full HotPotQA-Modified input: "
                f"train={summary.train_count} test={summary.test_count}"
            )

        manifest = HotpotQaManifestWriter().write(
            output_dir=output_dir,
            dataset_id=args.dataset_id,
            train_rows=len(train_rows),
            test_rows=len(test_rows),
            full_validated=full_validated,
        )
        print(f"manifest: {manifest}")
        return 0

    def build_parser(self) -> argparse.ArgumentParser:
        parser = argparse.ArgumentParser(
            description="Export HotPotQA-Modified as verl parquet files."
        )
        parser.add_argument("--output-dir", required=True)
        parser.add_argument(
            "--dataset-id", default="mehuldamani/hotpot_qa"
        )
        parser.add_argument("--local-dataset-path", default=None)
        parser.add_argument("--limit-train", type=int, default=None)
        parser.add_argument("--limit-test", type=int, default=None)
        parser.add_argument(
            "--validate-full",
            action="store_true",
            help="require exactly 20,000 train rows and 500 held-out test rows",
        )
        parser.add_argument(
            "--prompt-name",
            default="gen",
            choices=["gen"],
            help="standard solve prompt baked into the parquet (rubric-rlcr uses 'gen')",
        )
        return parser


def main(argv: Sequence[str] | None = None) -> int:
    return HotpotQaBuild().run(argv)


if __name__ == "__main__":
    raise SystemExit(main())
