"""Build the paper Big-Math Digits parquet files for verl."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

from cygnus.adapters.data import (
    BigMathDigitsParquetExporter,
    DatasetSpec,
    DatasetLoader,
    HuggingFaceDatasetLoader,
    HuggingFaceParquetWriter,
    ParquetTableWriter,
)
from cygnus.adapters.prompts import PaperPromptCatalog


class BigMathDigitsBuild:
    """Command that exports the train and test splits in verl's schema.

    ``prompt_name`` selects the paper prompt variant baked into the parquet:
    ``gen`` for standard GRPO, ``tabc`` for RLCR. The reward side reads the
    question and the ground truth from ``extra_info`` and ``reward_model``.
    """

    def __init__(
        self,
        dataset_loader: DatasetLoader | None = None,
        writer: ParquetTableWriter | None = None,
    ) -> None:
        self.dataset_loader = dataset_loader or HuggingFaceDatasetLoader()
        self.writer = writer or HuggingFaceParquetWriter()

    def run(self, argv: Sequence[str] | None = None) -> int:
        args = self.build_parser().parse_args(argv)
        exporter = BigMathDigitsParquetExporter(
            dataset_loader=self.dataset_loader,
            writer=self.writer,
        )
        output_dir = Path(args.output_dir)
        paths = []
        for split, limit in (
            ("train", args.limit_train),
            ("test", args.limit_test),
        ):
            spec = DatasetSpec(
                name="big-math-digits",
                dataset_id=args.dataset_id,
                split=split,
                question_field="problem",
                answer_field="answer",
                local_path=args.local_dataset_path,
            )
            path = exporter.export(
                spec,
                output_dir,
                limit=limit,
                prompt_name=args.prompt_name,
            )
            paths.append(path)
            print(f"{split}: {path}")
        return 0

    def build_parser(self) -> argparse.ArgumentParser:
        parser = argparse.ArgumentParser(
            description="Export Big-Math Digits as verl parquet files."
        )
        parser.add_argument("--output-dir", required=True)
        parser.add_argument(
            "--dataset-id", default="mehuldamani/big-math-digits"
        )
        parser.add_argument("--local-dataset-path", default=None)
        parser.add_argument("--limit-train", type=int, default=None)
        parser.add_argument("--limit-test", type=int, default=None)
        parser.add_argument(
            "--prompt-name",
            default="gen",
            choices=sorted(PaperPromptCatalog.SYSTEM_PROMPTS),
            help="paper prompt variant baked into the parquet",
        )
        return parser


def main(argv: Sequence[str] | None = None) -> int:
    return BigMathDigitsBuild().run(argv)


if __name__ == "__main__":
    raise SystemExit(main())
