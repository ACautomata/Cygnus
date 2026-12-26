"""Compare the legacy and reflective rubrics on one fixed checkpoint.

One saved solve and correctness outcome feed both self-contained single-user
requests. Every prompt receives exactly one greedy generation; records retain
the full messages, prompt version/hash, raw response and decoding provenance.
This command does not run training and does not claim prompt optimality.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Callable, Mapping, Sequence

from cygnus.adapters.datasets import DatasetLoader, HuggingFaceDatasetLoader
from cygnus.adapters.eval import EvaluationConfigLoader
from cygnus.adapters.generator import Generator, OpenAIModelCatalog
from cygnus.adapters.prompt_comparison import RubricPromptComparisonRun
from cygnus.adapters.prompts import PaperPromptCatalog
from cygnus.cli.evaluation import EvaluationSetup
from cygnus.reward.prompt_comparison import RubricComparisonPromptCatalog

GeneratorFactory = Callable[[Sequence[str], str, float], Generator]


class RubricPromptComparisonCommand:
    """CLI composition root for the fixed-checkpoint prompt comparison."""

    def __init__(
        self,
        environment: Mapping[str, str] | None = None,
        generator_factory: GeneratorFactory | None = None,
        judge_catalog_factory=None,
        dataset_loader: DatasetLoader | None = None,
        model_catalog: OpenAIModelCatalog | None = None,
    ) -> None:
        self.environment = dict(os.environ) if environment is None else dict(environment)
        self.setup = EvaluationSetup(prompt_comparison=True)
        self.real_model_evidence = generator_factory is None
        self.generator_factory = generator_factory or self.setup.build_generator
        self.judge_catalog_factory = judge_catalog_factory or self.setup.build_judge_catalog
        self.dataset_loader = dataset_loader or HuggingFaceDatasetLoader()
        self.model_catalog = model_catalog or OpenAIModelCatalog()

    def build_parser(self) -> argparse.ArgumentParser:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--config", default="configs/eval/rubric-rlcr-st-prompt-comparison.json")
        parser.add_argument("--model", required=True)
        parser.add_argument("--datasets", default=None)
        parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
        parser.add_argument("--served-model", default=None)
        parser.add_argument("--judge-base-url", default=None)
        parser.add_argument("--judge-served-model", default=None)
        parser.add_argument("--output", default=None)
        parser.add_argument("--limit", type=int, default=None)
        parser.add_argument("--timeout", type=float, default=3600.0)
        parser.add_argument("--no-resume", dest="resume", action="store_false")
        return parser

    def run(self, argv: Sequence[str] | None = None) -> int:
        args = self.build_parser().parse_args(argv)
        try:
            config = EvaluationConfigLoader(environment=self.environment).load(Path(args.config))
            model = next(model for model in config.models if model.name == args.model)
            datasets = self.setup.select_datasets(config, args.datasets, args.limit)
            served_model = args.served_model or model.model_id
            urls = self.setup.endpoint_urls(args.base_url)
            self.model_catalog.verify_checkpoint(urls, served_model, model.model_id, args.timeout)
            generator = self.generator_factory(urls, served_model, args.timeout)
            needs_llm_judge = any(dataset.correctness == "llm" for dataset in datasets)
            judge_catalog = self.judge_catalog_factory(config, args, needs_llm_judge)
            output_dir = Path(args.output) if args.output else Path(config.output_dir) / model.name
            records = RubricPromptComparisonRun(
                generator=generator,
                judge_catalog=judge_catalog,
                prompt_catalog=PaperPromptCatalog(),
                comparison_prompts=RubricComparisonPromptCatalog(),
                output_dir=output_dir,
            ).run(
                [model], datasets, self.dataset_loader, config.generation,
                resume=args.resume,
                run_metadata={
                    "config": str(args.config),
                    "base_urls": list(urls),
                    "served_model": served_model,
                    "checkpoint_verified": self.real_model_evidence,
                    "source_revision": os.environ.get("CYGNUS_SOURCE_REVISION", "unspecified"),
                    "source_dirty": os.environ.get("CYGNUS_SOURCE_DIRTY", "unspecified"),
                },
                concurrency=config.concurrency,
            )
        except (OSError, ValueError, KeyError, StopIteration, RuntimeError) as error:
            print(f"error: {error}", file=sys.stderr)
            return 2
        print(f"PROMPT_COMPARISON\trecords={len(records)}")
        print(f"OUTPUT\t{output_dir}")
        return 0


def main(argv: Sequence[str] | None = None) -> int:
    return RubricPromptComparisonCommand().run(argv)


if __name__ == "__main__":
    raise SystemExit(main())
