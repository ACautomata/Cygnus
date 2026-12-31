"""Run the paired dual-path confidence evaluation for one checkpoint.

For every ``(model, dataset, example_id)`` the command generates and saves the
solve segment and its correctness outcome once, then runs both confidence
request paths on the same saved solve segment and outcome:

- ``training_prompt``: the versioned reflective training request, verbatim.
- ``user_followup``: a natural-language user follow-up conversation.

Both paths use greedy decoding with a fixed seed and never re-ask or impute.
Each confidence generation receives ``generation.rubric_max_tokens`` from the
config (2048 in ``rubric-rlcr-st-paired.json``, aligned with the training-side
scoring budget; legacy configs keep their own explicit budgets).

Because neither paired path issues a re-ask turn, ``PairedEvaluationRun``
parses one response per path (training gate for ``training_prompt``, strict
terminal tag parser for ``user_followup``) and never calls
``ConfidenceParser.parse_reask``. An analysis restart or partial tag is recorded
as ``parse_status=failed`` with ``confidence=None`` (never a fabricated
``0.01``) without aborting the batch. Re-ask-based scoring flows
(``ScoringSegmentRunner`` and ``RubricScoringStrategy``) use the tightened
``ConfidenceParser.parse_reask`` rules from #252.
The command writes ``solve_segments.jsonl``, ``confidence_records.jsonl``, and
``summary.json`` into the output directory. Render the Markdown report with
``cygnus report paired-confidence``::

    vllm serve <checkpoint> --served-model-name rubric-rlcr-st --port 8000
    uv run cygnus eval paired-confidence \
        --config configs/eval/rubric-rlcr-st-paired.json \
        --model rubric-rlcr-st \
        --base-url http://127.0.0.1:8000/v1 \
        --output runs/paired/rubric-rlcr-st
    uv run cygnus report paired-confidence \
        --summary runs/paired/rubric-rlcr-st/summary.json
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Callable, Mapping, Sequence

from cygnus.adapters.datasets import (
    DatasetLoader,
    HuggingFaceDatasetLoader,
)
from cygnus.adapters.eval import (
    EvaluationConfig,
    EvaluationConfigLoader,
)
from cygnus.adapters.generator import (
    Generator,
    OpenAIModelCatalog,
)
from cygnus.adapters.judge import (
    JudgeCatalog,
)
from cygnus.adapters.paired_eval import PairedEvaluationRun
from cygnus.adapters.paired_records import PairedExample
from cygnus.adapters.prompts import PaperPromptCatalog
from cygnus.adapters.saved_solve_pairing import SavedTrainingSolveImporter
from cygnus.cli.evaluation import EvaluationSetup
from cygnus.reward.confidence_paths import TrainingPromptRequestBuilder

GeneratorFactory = Callable[[Sequence[str], str, float], Generator]
JudgeCatalogFactory = Callable[
    [EvaluationConfig, argparse.Namespace, bool], JudgeCatalog
]


class PairedConfidenceEvalCommand:
    """Command-line composition root for paired confidence evaluation."""

    def __init__(
        self,
        environment: Mapping[str, str] | None = None,
        generator_factory: GeneratorFactory | None = None,
        judge_catalog_factory: JudgeCatalogFactory | None = None,
        dataset_loader: DatasetLoader | None = None,
        training_prompt_builder: TrainingPromptRequestBuilder | None = None,
        model_catalog: OpenAIModelCatalog | None = None,
    ) -> None:
        self.environment = (
            dict(os.environ) if environment is None else dict(environment)
        )
        self.setup = EvaluationSetup()
        self.real_model_evidence = generator_factory is None
        self.model_catalog = model_catalog or OpenAIModelCatalog()
        self.generator_factory = (
            generator_factory or self.setup.build_generator
        )
        self.judge_catalog_factory = (
            judge_catalog_factory or self.setup.build_judge_catalog
        )
        self.dataset_loader = dataset_loader or HuggingFaceDatasetLoader()
        self.training_prompt_builder = training_prompt_builder

    def build_parser(self, argv: Sequence[str] | None = None) -> argparse.ArgumentParser:
        parser = argparse.ArgumentParser(
            description=(
                "Run the paired dual-path confidence evaluation: one saved "
                "solve segment per example, then the training-prompt and "
                "user-followup confidence paths with greedy decoding."
            )
        )
        parser.add_argument(
            "--config",
            default="configs/eval/rubric-rlcr-st-paired.json",
            help="evaluation config JSON",
        )
        parser.add_argument(
            "--model",
            required=True,
            help="model entry name in the config (for example rubric-rlcr-st)",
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
        parser.add_argument(
            "--saved-training-solve",
            default=None,
            help=(
                "actor-batch material JSONL; reuse its exact sampled solve "
                "and outcome instead of generating a new greedy solve"
            ),
        )
        parser.add_argument(
            "--saved-training-provenance",
            default=None,
            help="frozen launch_env.txt for the saved training rollout",
        )
        parser.add_argument(
            "--saved-solve-key",
            default=None,
            required="--saved-training-solve" in (sys.argv[1:] if argv is None else argv),
            help="the one solve rollout key to reuse for the two-path smoke",
        )
        parser.add_argument(
            "--no-resume",
            dest="resume",
            action="store_false",
            help="ignore and rewrite existing paired journals",
        )
        return parser

    def run(self, argv: Sequence[str] | None = None) -> int:
        args = self.build_parser(argv).parse_args(argv)
        try:
            config = EvaluationConfigLoader(
                environment=self.environment
            ).load(Path(args.config))
            model = self.setup.select_models(config, args.model)[0]
            datasets = self.setup.select_datasets(config, args.datasets, args.limit)
            served_model = args.served_model or model.model_id
            urls = self.setup.endpoint_urls(args.base_url)
            needs_llm_judge = any(
                dataset.correctness == "llm" for dataset in datasets
            )
            output_dir = (
                Path(args.output)
                if args.output is not None
                else Path(config.output_dir) / model.name
            )
            saved_metadata = None
            if (args.saved_training_solve is None) != (
                args.saved_training_provenance is None
            ):
                raise ValueError(
                    "--saved-training-solve and --saved-training-provenance "
                    "must be provided together"
                )
            importer = None
            served_models = None
            if args.saved_training_solve is not None:
                if not args.resume:
                    raise ValueError(
                        "saved training solve import requires resume so the "
                        "exact journal cannot be discarded"
                    )
                if args.limit is not None:
                    raise ValueError(
                        "saved training solve import selects its own examples; "
                        "--limit is not supported"
                    )
                importer = SavedTrainingSolveImporter(
                    Path(args.saved_training_solve),
                    Path(args.saved_training_provenance),
                    args.saved_solve_key,
                )
                importer.validate_model(model)
                self.model_catalog.verify_checkpoint(
                    urls, served_model, model.model_id, args.timeout
                )
                served_models = [
                    {
                        "base_url": url,
                        "models": [
                            row
                            for row in self.model_catalog.list_models(
                                url, args.timeout
                            )
                            if row.get("id") == served_model
                        ],
                    }
                    for url in urls
                ]
            elif args.saved_solve_key is not None:
                raise ValueError(
                    "--saved-solve-key requires --saved-training-solve"
                )
            generator = self.generator_factory(
                urls, served_model, args.timeout
            )
            judge_catalog = self.judge_catalog_factory(
                config, args, needs_llm_judge
            )
            if importer is not None:
                saved_metadata = importer.import_solves(
                    model, datasets, self.dataset_loader, output_dir
                )
            run = PairedEvaluationRun(
                generator=generator,
                judge_catalog=judge_catalog,
                prompt_catalog=PaperPromptCatalog(),
                output_dir=output_dir,
                training_prompt_builder=self.training_prompt_builder,
                saved_training_solve=saved_metadata is not None,
            )
            pairs = run.run(
                [model],
                datasets,
                self.dataset_loader,
                config.generation,
                resume=args.resume,
                run_metadata={
                    **self.run_metadata(
                        args, urls, served_model, needs_llm_judge, config
                    ),
                    **(
                        {"saved_training_solve": saved_metadata}
                        if saved_metadata is not None
                        else {}
                    ),
                    **(
                        {
                            "checkpoint_verified": self.real_model_evidence,
                            "served_models": served_models,
                        }
                        if served_models is not None
                        else {}
                    ),
                },
                concurrency=config.concurrency,
            )
        except (OSError, ValueError, KeyError, RuntimeError) as error:
            print(f"error: {error}", file=sys.stderr)
            return 2
        self.print_summary(pairs, output_dir)
        return 0

    def run_metadata(
        self,
        args: argparse.Namespace,
        urls: Sequence[str],
        served_model: str,
        needs_llm_judge: bool,
        config: EvaluationConfig,
    ) -> dict[str, object]:
        return {
            "config": str(args.config),
            "base_url": args.base_url,
            "base_urls": list(urls),
            "served_model": served_model,
            "concurrency": config.concurrency,
            "resume": args.resume,
            "judge_base_url": args.judge_base_url,
            "judge_served_model": (
                args.judge_served_model or config.judge.model_id
                if needs_llm_judge
                else None
            ),
        }

    def print_summary(
        self, pairs: Sequence[PairedExample], output_dir: Path
    ) -> None:
        complete = sum(1 for pair in pairs if pair.complete)
        missing_training = sum(
            1 for pair in pairs if pair.training_prompt is None
        )
        missing_followup = sum(
            1 for pair in pairs if pair.user_followup is None
        )
        print(
            f"PAIRED\tpairs={len(pairs)}\tcomplete={complete}"
            f"\tmissing_training_prompt={missing_training}"
            f"\tmissing_user_followup={missing_followup}"
        )
        print(f"OUTPUT\t{output_dir}")


def main(argv: Sequence[str] | None = None) -> int:
    return PairedConfidenceEvalCommand().run(argv)


if __name__ == "__main__":
    raise SystemExit(main())
