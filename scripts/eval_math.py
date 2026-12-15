"""Evaluate one checkpoint on the paper's benchmarks.

Run one model against a vLLM OpenAI-compatible server at a time. The policy and
the Llama judge are separate endpoints::

    vllm serve mehuldamani/big-math-digits-v2-brier-base-tabc \
        --served-model-name rlcr-math --port 8000
    vllm serve meta-llama/Llama-3.1-8B-Instruct \
        --served-model-name llama-judge --port 8001
    uv run python scripts/eval_math.py \
        --config configs/eval/paper-all.json \
        --model RLCR-math --served-model rlcr-math \
        --base-url http://127.0.0.1:8000/v1 \
        --judge-base-url http://127.0.0.1:8001/v1 \
        --judge-served-model llama-judge \
        --output runs/t8-eval/RLCR-math

The T7 math-only flow is unchanged: the default config is
``configs/eval/math-paper.json`` and needs no judge endpoint.

Full eight-dataset comparison runs (``configs/eval/paper-all.json`` or
``configs/eval/paper-all-external.json``) serve one checkpoint with
``scripts/serve_eval_replicas.sh`` and the Llama-3.1-8B-Instruct judge on a
separate port, then pass ``--judge-base-url`` / ``--judge-served-model``.
The external preset expands ``CYGNUS_EVAL_OUTPUT_ROOT``,
``CYGNUS_RLCR_CHECKPOINT``, ``CYGNUS_RLVR_CHECKPOINT``,
``CYGNUS_RUBRIC_RLCR_CHECKPOINT``, ``CYGNUS_LLAMA_JUDGE_MODEL`` and the eight
``CYGNUS_EVAL_*`` dataset variables; unset or empty variables fail fast.
``serve_eval_replicas.sh`` requires ``HF_HOME`` for Hub model IDs (or an
existing local checkpoint directory) and a numeric ``CARD_OFFSET``.

Pass ``--training-run-dir <complete T10 run>`` to bind the final step-234
checkpoint at ``global_step_234/actor/huggingface`` and write ``summary.json``
into ``runs/evaluation/global_step_234/``; ``--limit``, ``--datasets`` and
``--output`` are rejected there. The checkpoint needs either a nonempty
``model.safetensors`` or an index whose referenced weight shards are all
nonempty before evaluation can begin.
Afterwards compare ``summary.json`` files side by side::

    uv run python scripts/compare_paper_eval.py \
        --result RLCR-math=<rlcr>/summary.json \
        --result RLVR-math=<rlvr>/summary.json \
        --result rubric-rlcr=<t10-run>/runs/evaluation/global_step_234/summary.json

For the final T11 cross-stack report and spec hypothesis verdict, pass the
T10 run's ``report.json`` (written by ``scripts/report_rubric_rlcr_run.py``)::

    uv run python scripts/compare_paper_eval.py \
        --result RLCR-math=<rlcr>/summary.json \
        --result RLVR-math=<rlvr>/summary.json \
        --result rubric-rlcr=<t10-run>/runs/evaluation/global_step_234/summary.json \
        --t10-report <t10-run>/report.json \
        --require-final \
        --output t11-comparison.md \
        --json-output t11-comparison.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict, replace
from pathlib import Path
from typing import Sequence

from cygnus.adapters.datasets import (
    DatasetSpec,
    HuggingFaceDatasetLoader,
)
from cygnus.adapters.eval import (
    ConfidenceStrategyCatalog,
    EvaluationConfig,
    EvaluationConfigLoader,
    EvaluationRun,
    ModelSpec,
    PaperAnswerFallback,
    PaperConfidenceReader,
    PaperConfidenceStrategy,
    PaperEvaluation,
    RubricScoringStrategy,
)
from cygnus.adapters.generator import (
    OpenAICompatibleGenerator,
    RoundRobinGenerator,
)
from cygnus.adapters.judge import (
    ExactMatchJudge,
    JudgeCatalog,
    JudgePrompt,
    LlmCorrectnessJudge,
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
from cygnus.adapters.training_evaluation import TrainingEvaluationBinding
from cygnus.reward.calibration import Calibrator
from cygnus.reward.parse import ConfidenceParser
from cygnus.reward.rubric import Rubric
from cygnus.reward.rules import (
    AnswerExtractor,
    OutcomeJudge,
    RewardFormula,
)

from scripts.report_rubric_rlcr_run import RunReportCommand


class PaperEvalCommand:
    """The command-line application for the paper evaluation flow."""

    def run(self, argv: Sequence[str] | None = None) -> int:
        argv = list(argv) if argv is not None else sys.argv[1:]
        args = self.build_parser().parse_args(argv)
        config = EvaluationConfigLoader(
            environment=dict(os.environ)
        ).load(Path(args.config))
        model = self.select_models(config, args.model)[0]
        try:
            binding = (
                TrainingEvaluationBinding.load(Path(args.training_run_dir))
                if args.training_run_dir is not None
                else None
            )
        except ValueError as error:
            raise SystemExit(str(error)) from error
        if binding is not None:
            if model.name != "rubric-rlcr" or model.confidence_source != "rubric":
                raise SystemExit(
                    "a T10 training run requires the rubric-rlcr model"
                )
            if args.output is not None:
                raise SystemExit(
                    "--output is not allowed with --training-run-dir; output is "
                    f"fixed at {binding.output_dir}"
                )
            if args.limit is not None or args.datasets is not None:
                raise SystemExit(
                    "T10 evaluation fixes --limit, --datasets and --output; "
                    "results are written to the training run's evaluation dir"
                )
            model = replace(model, model_id=str(binding.checkpoint_dir))
        datasets = self.select_datasets(config, args.datasets, args.limit)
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
            binding.output_dir
            if binding is not None
            else Path(args.output)
            if args.output is not None
            else Path(config.output_dir) / model.name
        )

        generator = self.build_generator(urls, served_model, args.timeout)
        needs_llm_judge = any(
            dataset.correctness == "llm" for dataset in datasets
        )
        judge_catalog = self.build_judge_catalog(
            config, args, needs_llm_judge
        )
        evaluator = PaperEvaluation(
            generator=generator,
            judge_catalog=judge_catalog,
            confidence_strategies=self.build_confidence_strategies(
                config, model, generator
            ),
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
        if binding is not None:
            try:
                binding.validate_launch(output_dir)
            except ValueError as error:
                raise SystemExit(str(error)) from error
            output_dir.mkdir(parents=True, exist_ok=True)
            (output_dir / "launch.json").write_text(
                json.dumps(
                    {**binding.as_dict(), "argv": list(argv)}, indent=2
                )
                + "\n",
                encoding="utf-8",
            )
        rows = run.run(
            [model],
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
                "judge_base_url": args.judge_base_url,
                "judge_served_model": (
                    args.judge_served_model or config.judge.model_id
                    if needs_llm_judge
                    else None
                ),
                "judge": asdict(config.judge),
                **(binding.as_dict() if binding is not None else {}),
            },
        )
        self.print_rows(rows)
        self.print_summary(PaperSummary.from_rows(rows, datasets))
        if binding is not None:
            RunReportCommand().run([str(Path(args.training_run_dir))])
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
                "Evaluate one checkpoint on the paper benchmarks with greedy "
                "decoding, the paper prompts, and the paper metrics."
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
            "--training-run-dir",
            default=None,
            help=(
                "complete T10 run directory; binds the final checkpoint "
                "and eight full datasets"
            ),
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
                "policy server base URL including /v1; "
                "comma-separated list for multiple replicas"
            ),
        )
        parser.add_argument(
            "--served-model",
            default=None,
            help="name the policy server exposes; default: the config model_id",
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
            "--judge-base-url",
            default=None,
            help=(
                "Llama judge server base URL, including /v1; required when a "
                "selected dataset uses LLM correctness"
            ),
        )
        parser.add_argument(
            "--judge-served-model",
            default=None,
            help="name the judge server exposes; default: the config judge id",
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

    def build_judge_catalog(
        self,
        config: EvaluationConfig,
        args: argparse.Namespace,
        needs_llm_judge: bool,
    ) -> JudgeCatalog:
        llm_judge = None
        if needs_llm_judge:
            if args.judge_base_url is None:
                raise SystemExit(
                    "a selected dataset uses LLM correctness, but no "
                    "--judge-base-url was given"
                )
            judge_generator = OpenAICompatibleGenerator(
                base_url=args.judge_base_url,
                model=args.judge_served_model or config.judge.model_id,
                timeout_seconds=args.timeout,
            )
            llm_judge = LlmCorrectnessJudge(
                generator=judge_generator,
                prompt=JudgePrompt(),
                answer_extractor=AnswerExtractor(),
                settings=config.judge,
            )
        return JudgeCatalog(
            math_judge=MathCorrectnessJudge(
                AnswerExtractor(), OutcomeJudge()
            ),
            exact_judge=ExactMatchJudge(AnswerExtractor()),
            llm_judge=llm_judge,
        )

    def build_confidence_strategies(
        self,
        config: EvaluationConfig,
        model: ModelSpec,
        generator: OpenAICompatibleGenerator,
    ) -> ConfidenceStrategyCatalog:
        confidence_parser = ConfidenceParser()
        rubric_scorer = OpenAICompatibleScorer(
            generator=generator,
            prompt=PaperPromptCatalog().eval_prompt(model.prompt_name),
            max_tokens=config.generation.rubric_max_tokens,
            reask_max_tokens=config.generation.rubric_reask_max_tokens,
            temperature=config.generation.temperature,
            seed=config.generation.seed,
        )
        return ConfidenceStrategyCatalog(
            paper_strategy=PaperConfidenceStrategy(
                PaperConfidenceReader(confidence_parser)
            ),
            rubric_strategy=RubricScoringStrategy(
                scorer=rubric_scorer,
                confidence_parser=confidence_parser,
                rubric=Rubric(),
            ),
        )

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
            self.print_average(model.model, "ID", model.id_average)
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
    return PaperEvalCommand().run(argv)


if __name__ == "__main__":
    raise SystemExit(main())
