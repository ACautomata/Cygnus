"""Shared evaluation configuration selection and inference clients."""

import argparse
from dataclasses import dataclass, replace
from typing import Sequence

from cygnus.adapters.datasets import DatasetSpec
from cygnus.adapters.eval import EvaluationConfig, ModelSpec
from cygnus.adapters.generator import OpenAICompatibleGenerator, RoundRobinGenerator
from cygnus.adapters.judge import (
    ExactMatchJudge,
    JudgeCatalog,
    JudgePrompt,
    LlmCorrectnessJudge,
    MathCorrectnessJudge,
)
from cygnus.reward.rules import AnswerExtractor, OutcomeJudge


@dataclass(frozen=True)
class EvaluationSetup:
    """Preserve each CLI's validation errors while sharing client construction."""

    error: type[SystemExit] | type[ValueError] = ValueError
    prompt_comparison: bool = False

    def endpoint_urls(self, value: str) -> tuple[str, ...]:
        """Split a comma-separated endpoint list and reject an empty result."""
        urls = tuple(url.strip() for url in value.split(",") if url.strip())
        if not urls:
            raise self.error("at least one --base-url endpoint is required")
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

    def select_models(
        self, config: EvaluationConfig, name: str
    ) -> tuple[ModelSpec, ...]:
        matches = tuple(model for model in config.models if model.name == name)
        if not matches:
            choices = ", ".join(model.name for model in config.models)
            raise self.error(f"unknown model {name!r}; config has: {choices}")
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
            requested = [name.strip() for name in names.split(",") if name.strip()]
            unknown = [name for name in requested if name not in known]
            if unknown and self.prompt_comparison:
                raise KeyError(unknown[0])
            if unknown:
                choices = ", ".join(known)
                raise self.error(f"unknown dataset(s) {unknown}; config has: {choices}")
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
            if self.prompt_comparison and not args.judge_base_url:
                raise ValueError("a selected dataset needs --judge-base-url")
            if args.judge_base_url is None:
                raise self.error(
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
            math_judge=MathCorrectnessJudge(AnswerExtractor(), OutcomeJudge()),
            exact_judge=ExactMatchJudge(AnswerExtractor()),
            llm_judge=llm_judge,
        )
