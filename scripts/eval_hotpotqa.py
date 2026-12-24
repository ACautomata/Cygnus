"""Evaluate the final HotPotQA-Modified checkpoint on its 500 held-out samples.

The command binds one complete full run to its final step-312 checkpoint at
``checkpoints/global_step_312/actor/huggingface`` and writes exactly
``runs/evaluation/global_step_312/summary.json`` and ``generations.jsonl``.
The run directory may be either ``.../runs`` or the run root containing
``runs/launch_env.txt``.

Before any generation starts, both launch artifacts must agree on
EXPERIMENT_MODE=full, TOTAL_STEPS=312, RUN_NAME, and CKPT_DIR, the exported
checkpoint must contain config.json plus complete nonempty HF weights, and the
served model's `/models` root must resolve to that exact checkpoint directory.
The 500 held-out rows come from the frozen HotPotQA-Modified test.parquet; the
solve segment uses the standard ``gen`` prompt and confidence comes from the
policy's QA rubric scoring segment. Correctness is normalized exact match with
the same normalized-empty guard as the training reward. Truncated solve
responses (finish_reason == "length") stay in the journal with an explicit
``truncated`` flag and ``finish_reason`` instead of being silently dropped.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

from cygnus.adapters.eval import (
    ConfidenceStrategyCatalog,
    EvaluationRun,
    GenerationSettings,
    PaperAnswerFallback,
    PaperConfidenceReader,
    PaperConfidenceStrategy,
    PaperEvaluation,
    RubricScoringStrategy,
)
from cygnus.adapters.generator import (
    OpenAIModelCatalog,
    OpenAICompatibleGenerator,
    RoundRobinGenerator,
)
from cygnus.adapters.hotpot_qa_data import ParquetRowReader, ParquetRowReaderPort
from cygnus.adapters.hotpotqa_evaluation import (
    HotpotQaEvaluationBinding,
    HotpotQaEvaluationLaunch,
    HotpotQaHeldOutContract,
    HotpotQaTestDatasetLoader,
)
from cygnus.adapters.judge import (
    ExactMatchJudge,
    JudgeCatalog,
    MathCorrectnessJudge,
)
from cygnus.adapters.metrics import (
    EvaluationRow,
    JsonlEvaluationLog,
    JsonResultWriter,
    MetricAverage,
    PaperSummary,
)
from cygnus.adapters.prompts import PaperPromptCatalog
from cygnus.adapters.scorer import OpenAICompatibleScorer
from cygnus.reward.calibration import Calibrator
from cygnus.reward.parse import ConfidenceParser
from cygnus.reward.policy import DomainPolicyCatalog
from cygnus.reward.rules import AnswerExtractor, OutcomeJudge


class HotpotQaEvalCommand:
    """Command-line application for the bound HotPotQA-Modified held-out eval."""

    def __init__(self, reader: ParquetRowReaderPort | None = None) -> None:
        self.reader = reader

    def run(self, argv: Sequence[str] | None = None) -> int:
        raw_argv = list(argv) if argv is not None else sys.argv[1:]
        args = self.build_parser().parse_args(raw_argv)
        run_dir = args.run_dir or args.run_dir_option
        if args.run_dir and args.run_dir_option:
            raise SystemExit("pass either run_dir or --run-dir, not both")
        if run_dir is None:
            raise SystemExit("a HotPotQA full run directory is required")
        try:
            binding = HotpotQaEvaluationBinding.load(Path(run_dir))
        except ValueError as error:
            raise SystemExit(str(error)) from error
        contract = HotpotQaHeldOutContract()
        try:
            settings = contract.generation_settings(
                max_tokens=args.max_tokens,
                seed=args.seed,
                max_model_len=args.max_model_len,
            )
        except ValueError as error:
            raise SystemExit(str(error)) from error
        model = contract.model_spec(binding.checkpoint_dir)
        dataset = contract.dataset_spec()
        parquet_path = contract.test_parquet_path(args.test_parquet)
        served_model = args.served_model or model.model_id
        urls = self.endpoint_urls(args.base_url)
        if args.concurrency < 1:
            raise SystemExit("concurrency must be at least 1")
        launch = HotpotQaEvaluationLaunch(binding)
        output_dir = launch.output_dir
        try:
            binding.validate_launch(output_dir)
        except ValueError as error:
            raise SystemExit(str(error)) from error
        try:
            OpenAIModelCatalog().verify_checkpoint(
                urls, served_model, binding.checkpoint_dir
            )
        except (OSError, ValueError, RuntimeError) as error:
            raise SystemExit(str(error)) from error

        generator = self.build_generator(urls, served_model, args.timeout)
        if args.dry_run:
            print(f"BOUND_EVAL {binding.checkpoint_dir} rows=500")
            return 0
        evaluator = self.build_evaluator(
            generator, model_name=model.name, settings=settings
        )
        loader = HotpotQaTestDatasetLoader(
            parquet_path,
            reader=self.reader if self.reader is not None else ParquetRowReader(),
        )
        run = EvaluationRun(
            evaluator=evaluator,
            dataset_loader=loader,
            example_log=JsonlEvaluationLog(output_dir / "generations.jsonl"),
            result_writer=JsonResultWriter(output_dir / "summary.json"),
        )
        try:
            launch.write_journal(raw_argv, settings.max_model_len)
        except ValueError as error:
            raise SystemExit(str(error)) from error
        rows = run.run(
            [model],
            [dataset],
            settings,
            concurrency=args.concurrency,
            resume=args.resume,
            run_metadata={
                "base_url": args.base_url,
                "base_urls": list(urls),
                "served_model": served_model,
                "concurrency": args.concurrency,
                "resume": args.resume,
                "max_model_len": settings.max_model_len,
                "test_parquet": str(parquet_path),
                "checkpoint_step": binding.checkpoint_step,
                **binding.as_dict(),
            },
        )
        self.print_rows(rows)
        self.print_summary(PaperSummary.from_rows(rows, [dataset]))
        return 0

    def endpoint_urls(self, value: str) -> tuple[str, ...]:
        urls = tuple(url.strip() for url in value.split(",") if url.strip())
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

    def build_evaluator(
        self,
        generator: OpenAICompatibleGenerator | RoundRobinGenerator,
        model_name: str,
        settings: GenerationSettings,
    ) -> PaperEvaluation:
        policy = DomainPolicyCatalog().for_domain("qa")
        confidence_parser = ConfidenceParser()
        prompt_catalog = PaperPromptCatalog()
        prompt = prompt_catalog.eval_prompt(HotpotQaHeldOutContract.PROMPT_NAME)
        rubric_scorer = OpenAICompatibleScorer(
            generator=generator,
            prompt=prompt,
            max_tokens=settings.rubric_max_tokens,
            reask_max_tokens=settings.rubric_reask_max_tokens,
            temperature=settings.temperature,
            seed=settings.seed,
        )
        return PaperEvaluation(
            generator=generator,
            judge_catalog=JudgeCatalog(
                math_judge=MathCorrectnessJudge(AnswerExtractor(), OutcomeJudge()),
                exact_judge=ExactMatchJudge(AnswerExtractor(), policy.outcome_judge),
            ),
            confidence_strategies=ConfidenceStrategyCatalog(
                paper_strategy=PaperConfidenceStrategy(
                    PaperConfidenceReader(confidence_parser)
                ),
                rubric_strategy=RubricScoringStrategy(
                    scorer=rubric_scorer,
                    confidence_parser=confidence_parser,
                    rubric=policy.rubric,
                ),
            ),
            calibrator=Calibrator(),
            prompt_catalog=prompt_catalog,
            answer_fallback=PaperAnswerFallback(AnswerExtractor()),
        )

    def build_parser(self) -> argparse.ArgumentParser:
        parser = argparse.ArgumentParser(
            description=(
                "Evaluate the bound step-312 HotPotQA-Modified checkpoint on "
                "the 500 held-out test samples."
            )
        )
        parser.add_argument(
            "run_dir",
            nargs="?",
            default=None,
            help="full run directory: .../runs or run root containing runs/",
        )
        parser.add_argument(
            "--run-dir",
            dest="run_dir_option",
            default=None,
            help="alternative form of the full run directory",
        )
        parser.add_argument(
            "--base-url",
            default="http://127.0.0.1:8000/v1",
            help=(
                "OpenAI-compatible policy server URL including /v1; "
                "comma-separated for multiple replicas"
            ),
        )
        parser.add_argument(
            "--served-model",
            default=None,
            help=(
                "model name exposed by the server; default: the bound "
                "checkpoint directory"
            ),
        )
        parser.add_argument(
            "--concurrency",
            type=int,
            default=1,
            help="concurrent generation requests",
        )
        parser.add_argument(
            "--timeout",
            type=float,
            default=3600.0,
            help="per-request HTTP timeout in seconds",
        )
        parser.add_argument(
            "--dry-run",
            action="store_true",
            help="verify the bound run and served checkpoint without generating",
        )
        parser.add_argument(
            "--no-resume",
            dest="resume",
            action="store_false",
            default=True,
            help="ignore and rewrite an existing generations.jsonl journal",
        )
        parser.add_argument(
            "--test-parquet",
            default=None,
            help=(
                "exported HotPotQA-Modified test.parquet; default: the frozen "
                "remote dataset path"
            ),
        )
        parser.add_argument(
            "--max-tokens",
            type=int,
            default=None,
            help="solve max_tokens; default: 4096 (must be at least 1536)",
        )
        parser.add_argument(
            "--seed",
            type=int,
            default=None,
            help="generation seed; default: 42",
        )
        parser.add_argument(
            "--max-model-len",
            type=int,
            default=None,
            help="served context window; default: 12288 (at least 12288)",
        )
        return parser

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
                f"\tjudge_parse_failures={row.judge_parse_failures}"
            )

    def print_summary(self, summary: PaperSummary) -> None:
        for model in summary.models:
            self.print_average(model.model, "OOD", model.ood_average)

    def print_average(
        self,
        model: str,
        partition: str,
        average: MetricAverage | None,
    ) -> None:
        if average is None:
            print(f"SUMMARY\t{model}\t{partition}\tn/a")
            return
        print(
            f"SUMMARY\t{model}\t{partition}\tdatasets={average.datasets}"
            f"\tAcc={self.format_number(average.accuracy)}"
            f"\tAUROC={self.format_number(average.auroc)}"
            f"\tBrier={self.format_number(average.brier_score)}"
            f"\tECE={self.format_number(average.ece)}"
        )

    def format_number(self, value: float | None) -> str:
        return "n/a" if value is None else f"{value:.4f}"


def main(argv: Sequence[str] | None = None) -> int:
    return HotpotQaEvalCommand().run(argv)


if __name__ == "__main__":
    raise SystemExit(main())
