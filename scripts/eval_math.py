"""Evaluate the paper checkpoints on the two math benchmarks.

Run one model against a vLLM OpenAI-compatible server at a time::

    vllm serve mehuldamani/big-math-digits-v2-brier-base-tabc \
        --served-model-name rlcr-math --port 8000
    uv run python scripts/eval_math.py --model RLCR-math \
        --served-model rlcr-math --output runs/t7-eval/RLCR-math

Greedy decoding, the paper prompts, and the paper metrics are fixed in
``configs/eval/math-paper.json`` and the adapter modules.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
from typing import Sequence

from cygnus.adapters.data import (
    DatasetSpec,
    HuggingFaceDatasetLoader,
)
from cygnus.adapters.eval import (
    EvaluationConfig,
    EvaluationConfigLoader,
    EvaluationRun,
    MathEvaluation,
    ModelSpec,
    PaperAnswerFallback,
    PaperConfidenceReader,
)
from cygnus.adapters.generator import (
    OpenAICompatibleGenerator,
    RoundRobinGenerator,
)
from cygnus.adapters.judge import MathCorrectnessJudge
from cygnus.adapters.metrics import (
    EvaluationRow,
    JsonlEvaluationLog,
    JsonResultWriter,
)
from cygnus.adapters.prompts import PaperPromptCatalog
from cygnus.reward.calibration import Calibrator
from cygnus.reward.parse import ConfidenceParser
from cygnus.reward.rules import (
    AnswerExtractor,
    OutcomeJudge,
    RewardFormula,
)


class MathEvalCommand:
    """The command-line application for the T7 evaluation flow."""

    def run(self, argv: Sequence[str] | None = None) -> int:
        args = self.build_parser().parse_args(argv)
        config = EvaluationConfigLoader().load(Path(args.config))
        models = self.select_models(config, args.model)
        datasets = self.select_datasets(config, args.datasets, args.limit)
        model = models[0]
        served_model = args.served_model or model.model_id
        urls = self.endpoint_urls(args.base_url)
        concurrency = (
            config.concurrency
            if args.concurrency is None
            else args.concurrency
        )
        if concurrency < 1:
            raise SystemExit("concurrency must be at least 1")
        output_dir = (
            Path(args.output)
            if args.output is not None
            else Path(config.output_dir) / model.name
        )

        evaluator = MathEvaluation(
            generator=self.build_generator(urls, served_model, args.timeout),
            judge=MathCorrectnessJudge(AnswerExtractor(), OutcomeJudge()),
            confidence_reader=PaperConfidenceReader(ConfidenceParser()),
            calibrator=Calibrator(),
            reward_formula=RewardFormula(),
            prompt_catalog=PaperPromptCatalog(),
            answer_fallback=PaperAnswerFallback(AnswerExtractor()),
        )
        run = EvaluationRun(
            evaluator=evaluator,
            dataset_loader=HuggingFaceDatasetLoader(),
            example_log=JsonlEvaluationLog(
                output_dir / "generations.jsonl"
            ),
            result_writer=JsonResultWriter(output_dir / "summary.json"),
        )
        rows = run.run(
            models,
            datasets,
            config.generation,
            concurrency=concurrency,
            resume=args.resume,
            run_metadata={
                "config": str(args.config),
                "base_url": args.base_url,
                "base_urls": list(urls),
                "served_model": served_model,
                "concurrency": concurrency,
                "resume": args.resume,
            },
        )
        self.print_rows(rows)
        return 0

    def endpoint_urls(self, value: str) -> tuple[str, ...]:
        """Split a comma-separated endpoint list and reject an empty result."""
        urls = tuple(
            url.strip() for url in value.split(",") if url.strip()
        )
        if not urls:
            raise SystemExit("at least one --base-url endpoint is required")
        return urls

    def build_generator(
        self,
        urls: Sequence[str],
        served_model: str,
        timeout: float,
    ) -> OpenAICompatibleGenerator | RoundRobinGenerator:
        generators = [
            OpenAICompatibleGenerator(
                base_url=url,
                model=served_model,
                timeout_seconds=timeout,
            )
            for url in urls
        ]
        if len(generators) == 1:
            return generators[0]
        return RoundRobinGenerator(generators)

    def build_parser(self) -> argparse.ArgumentParser:
        parser = argparse.ArgumentParser(
            description=(
                "Evaluate one paper checkpoint on the math benchmarks with "
                "greedy decoding and the paper's prompts and metrics."
            )
        )
        parser.add_argument(
            "--config",
            default="configs/eval/math-paper.json",
            help="evaluation config JSON",
        )
        parser.add_argument(
            "--model",
            required=True,
            help="model entry name in the config (for example RLCR-math)",
        )
        parser.add_argument(
            "--datasets",
            default=None,
            help="comma-separated dataset entry names; default: all",
        )
        parser.add_argument(
            "--base-url",
            default="http://127.0.0.1:8000/v1",
            help=(
                "OpenAI-compatible server base URL including /v1; "
                "comma-separated list for multiple replicas"
            ),
        )
        parser.add_argument(
            "--served-model",
            default=None,
            help="name the server exposes; default: the config model_id",
        )
        parser.add_argument(
            "--concurrency",
            type=int,
            default=None,
            help=(
                "concurrent generation requests; "
                "default: the config concurrency"
            ),
        )
        parser.add_argument(
            "--no-resume",
            dest="resume",
            action="store_false",
            help="ignore and rewrite an existing generations.jsonl",
        )
        parser.add_argument(
            "--output",
            default=None,
            help="output directory; default: <config output_dir>/<model>",
        )
        parser.add_argument(
            "--limit",
            type=int,
            default=None,
            help="cap examples per dataset for a smoke test",
        )
        parser.add_argument(
            "--timeout",
            type=float,
            default=3600.0,
            help="per-request HTTP timeout in seconds",
        )
        return parser

    def select_models(
        self, config: EvaluationConfig, name: str
    ) -> tuple[ModelSpec, ...]:
        matches = tuple(
            model for model in config.models if model.name == name
        )
        if not matches:
            choices = ", ".join(model.name for model in config.models)
            raise SystemExit(
                f"unknown model {name!r}; config has: {choices}"
            )
        return matches

    def select_datasets(
        self,
        config: EvaluationConfig,
        names: str | None,
        limit: int | None,
    ) -> tuple[DatasetSpec, ...]:
        known = {dataset.name: dataset for dataset in config.datasets}
        if names is None:
            selected = tuple(config.datasets)
        else:
            requested = [
                name.strip() for name in names.split(",") if name.strip()
            ]
            unknown = [
                name for name in requested if name not in known
            ]
            if unknown:
                choices = ", ".join(known)
                raise SystemExit(
                    f"unknown dataset(s) {unknown}; config has: {choices}"
                )
            selected = tuple(known[name] for name in requested)

        if limit is None:
            return selected
        return tuple(replace(dataset, limit=limit) for dataset in selected)

    def print_rows(self, rows: Sequence[EvaluationRow]) -> None:
        for row in rows:
            print(
                f"{row.model}\t{row.dataset}\tn={row.n}"
                f"\tAcc={self.format_number(row.accuracy)}"
                f"\tAUROC={self.format_number(row.auroc)}"
                f"\tBrier={self.format_number(row.brier_score)}"
                f"\tECE={self.format_number(row.ece)}"
                f"\tmean_conf={self.format_number(row.mean_confidence)}"
                f"\tparse_failures={row.parse_failures}"
                f"\treasks={row.reask_count}"
            )

    def format_number(self, value: float | None) -> str:
        return "n/a" if value is None else f"{value:.4f}"


def main(argv: Sequence[str] | None = None) -> int:
    return MathEvalCommand().run(argv)


if __name__ == "__main__":
    raise SystemExit(main())
