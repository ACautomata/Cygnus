"""Auditable old/new rubric generation over shared saved solve records."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Mapping, Sequence

from microscopium import Condition, Lean, Relation, check

from cygnus.adapters.datasets import DatasetLoader, DatasetSpec, EvalExample
from cygnus.adapters.eval import GenerationSettings, ModelSpec
from cygnus.adapters.generator import (
    ChatMessage,
    GenerationRequest,
    GenerationResponse,
    Generator,
)
from cygnus.adapters.judge import JudgeCatalog
from cygnus.adapters.paired_records import JsonlRecordLog, QuestionIdentity, SolveSegmentRecord
from cygnus.adapters.prompts import PaperPromptCatalog
from cygnus.reward.confidence_paths import StrictConfidenceParser
from cygnus.reward.model import RolloutRecord
from cygnus.reward.prompt_comparison import PromptComparisonRequest, RubricComparisonPromptCatalog
from cygnus.reward.reflective import ScoringTrainingGate
from cygnus.evaluation.prompt_comparison import RubricPromptComparisonReporter


class RubricPromptComparisonRun:
    """Generates one solve and one response per prompt for each example."""

    def __init__(
        self,
        generator: Generator,
        judge_catalog: JudgeCatalog,
        prompt_catalog: PaperPromptCatalog,
        comparison_prompts: RubricComparisonPromptCatalog,
        output_dir: str | Path,
    ) -> None:
        self.generator = generator
        self.judge_catalog = judge_catalog
        self.prompt_catalog = prompt_catalog
        self.comparison_prompts = comparison_prompts
        self.output_dir = Path(output_dir)
        self.solve_log = JsonlRecordLog(self.output_dir / "solve_segments.jsonl")
        self.response_log = JsonlRecordLog(self.output_dir / "prompt_responses.jsonl")
        self.parser = StrictConfidenceParser()
        self.training_gate = ScoringTrainingGate()
        self.reporter = RubricPromptComparisonReporter()

    @property
    def summary_path(self) -> Path:
        return self.output_dir / "summary.json"

    def run(
        self,
        models: Sequence[ModelSpec],
        datasets: Sequence[DatasetSpec],
        dataset_loader: DatasetLoader,
        settings: GenerationSettings,
        resume: bool = True,
        run_metadata: Mapping[str, object] | None = None,
        concurrency: int = 1,
    ) -> list[dict[str, object]]:
        if settings.temperature != 0.0 or settings.seed is None:
            raise ValueError("prompt comparison requires greedy decoding and a fixed seed")
        if concurrency < 1:
            raise ValueError("concurrency must be at least 1")
        examples = {
            dataset.name: dataset_loader.load(dataset, limit=dataset.limit)
            for dataset in datasets
        }
        solves = self._stored_solves(resume)
        responses = self._stored_responses(resume)
        self._validate_solves(solves, models, datasets, examples, settings)
        self._validate_responses(responses, solves, settings, models, datasets)
        for model in models:
            system_prompt = self.prompt_catalog.eval_prompt(
                model.prompt_name
            ).system_prompt
            for dataset in datasets:
                judge = self.judge_catalog.judge_for(dataset.correctness)
                missing_solves = [
                    example for example in examples[dataset.name]
                    if (model.name, dataset.name, example.example_id) not in solves
                ]
                with ThreadPoolExecutor(max_workers=concurrency) as executor:
                    futures = [
                        (example, executor.submit(
                            self._generate_solve, model, example, settings
                        ))
                        for example in missing_solves
                    ]
                    for example, future in futures:
                        response = future.result()
                        solve = self._solve_record(
                            model, dataset, example, response,
                            judge.judge(example.question, example.gold_answer, response.text),
                            settings,
                        )
                        self.solve_log.append(solve.as_dict())
                        solves[(model.name, dataset.name, example.example_id)] = solve
                        self._write_summary(
                            solves, responses, models, datasets, settings, resume, run_metadata
                        )
                    pending = []
                    for example in examples[dataset.name]:
                        key = (model.name, dataset.name, example.example_id)
                        requests = self.comparison_prompts.build(
                            self._rollout(solves[key]), system_prompt
                        )
                        for request in requests:
                            if (*key, request.prompt_version) in responses:
                                continue
                            future = executor.submit(
                                self._generate_scoring, request, settings
                            )
                            pending.append((example, request, future))
                    for example, request, future in pending:
                        key = (model.name, dataset.name, example.example_id)
                        record = self._response_record(
                            model, dataset, example, solves[key], request,
                            future.result(), settings,
                        )
                        self.response_log.append(record)
                        responses[(*key, request.prompt_version)] = record
                        self._write_summary(
                            solves, responses, models, datasets, settings, resume, run_metadata
                        )
        return list(responses.values())

    def _generate_solve(self, model, example, settings):
        return self.generator.generate(
            GenerationRequest(
                messages=self.prompt_catalog.eval_prompt(
                    model.prompt_name
                ).messages(example.question),
                temperature=settings.temperature,
                max_tokens=settings.max_tokens,
                seed=settings.seed,
            )
        )

    def _generate_scoring(self, request, settings):
        return self.generator.generate(
            GenerationRequest(
                messages=tuple(
                    ChatMessage(turn.role, turn.content) for turn in request.turns
                ),
                temperature=settings.temperature,
                max_tokens=settings.rubric_max_tokens,
                seed=settings.seed,
            )
        )

    @staticmethod
    def _rollout(solve):
        return RolloutRecord(
            rollout_id=solve.example_id,
            group_id=solve.dataset,
            question=solve.question,
            solve_segment=solve.solve_segment,
            gold_answer=solve.gold_answer,
        )

    @staticmethod
    def _solve_record(model, dataset, example, response, judgement, settings):
        return SolveSegmentRecord(
            model=model.name,
            model_id=model.model_id,
            dataset=dataset.name,
            example_id=example.example_id,
            question=example.question,
            question_hash=QuestionIdentity(example.question).digest,
            gold_answer=example.gold_answer,
            solve_segment=response.text,
            outcome=int(judgement.correct),
            judge_status=judgement.status,
            candidate_answer=judgement.candidate_answer,
            finish_reason=response.finish_reason,
            truncated=response.finish_reason == "length",
            temperature=settings.temperature,
            max_tokens=settings.max_tokens,
            seed=settings.seed,
        )

    @check(
        Lean(project="cygnus", module="Frontier.Audit.PromptComparison", theorem="Frontier.prompt_pair_shared_outcome"),
        relation=Relation(
            id="confidence.shared_outcome",
            property="Both prompt variants reuse the saved solve target.",
            conditions=(Condition("domain", "Paired requests for one solve"),),
            mapping={"pair.outcome": "solve.outcome"},
            tests=(
                "tests/cli/test_rubric_prompt_comparison_cli.py::TestRubricPromptComparisonCli::test_one_saved_solve_feeds_old_and_new_single_user_requests",
            ),
        ),
    )
    def _response_record(self, model, dataset, example, solve, request, response, settings):
        truncated = response.finish_reason == "length"
        judgement = self.training_gate.judge(response.text, truncated=truncated)
        parsed = self.parser.parse(response.text)
        return {
            "model": model.name,
            "model_id": model.model_id,
            "dataset": dataset.name,
            "example_id": example.example_id,
            "question_hash": solve.question_hash,
            "outcome": solve.outcome,
            "prompt_version": request.prompt_version,
            "prompt_hash": request.prompt_hash,
            "messages": [asdict(turn) for turn in request.turns],
            "solve_segment": solve.solve_segment,
            "response": response.text,
            "finish_reason": response.finish_reason,
            "truncated": truncated,
            "confidence": judgement.confidence if judgement.accepted else None,
            "parse_failure": (
                None if judgement.accepted else judgement.failure_reason.value
            ),
            "best_effort_confidence": parsed.confidence,
            "temperature": settings.temperature,
            "max_tokens": settings.rubric_max_tokens,
            "seed": settings.seed,
        }

    def _stored_solves(self, resume):
        if not resume:
            if self.solve_log.path.exists():
                raise ValueError("fresh run refuses to overwrite existing solve journal")
            return {}
        stored = {}
        for payload in self.solve_log.load():
            record = SolveSegmentRecord.from_dict(payload)
            key = (record.model, record.dataset, record.example_id)
            if key in stored:
                raise ValueError(f"duplicate saved solve for {key!r}")
            stored[key] = record
        return stored

    def _stored_responses(self, resume):
        if not resume:
            if self.response_log.path.exists():
                raise ValueError("fresh run refuses to overwrite existing response journal")
            return {}
        stored = {}
        for row in self.response_log.load():
            key = (row["model"], row["dataset"], row["example_id"], row["prompt_version"])
            if key in stored:
                raise ValueError(f"duplicate prompt response for {key!r}")
            stored[key] = row
        return stored

    def _validate_solves(self, solves, models, datasets, examples, settings):
        model_ids = {model.name: model.model_id for model in models}
        example_keys = {
            (dataset.name, example.example_id): example
            for dataset in datasets
            for example in examples[dataset.name]
        }
        for key, solve in solves.items():
            if model_ids.get(solve.model) != solve.model_id:
                raise ValueError(f"stored solve checkpoint provenance differs for {key!r}")
            example = example_keys.get((solve.dataset, solve.example_id))
            if example is None or solve.question != example.question:
                raise ValueError(f"stored solve sample provenance differs for {key!r}")
            if (solve.temperature, solve.max_tokens, solve.seed) != (
                settings.temperature, settings.max_tokens, settings.seed
            ):
                raise ValueError(f"stored solve decoding provenance differs for {key!r}")

    def _validate_responses(self, responses, solves, settings, models, datasets):
        expected_requests = {}
        for solve in solves.values():
            model = next(model for model in models if model.name == solve.model)
            rollout = RolloutRecord(
                rollout_id=solve.example_id,
                group_id=solve.dataset,
                question=solve.question,
                solve_segment=solve.solve_segment,
                gold_answer=solve.gold_answer,
            )
            for request in self.comparison_prompts.build(
                rollout, self.prompt_catalog.eval_prompt(model.prompt_name).system_prompt
            ):
                expected_requests[
                    (solve.model, solve.dataset, solve.example_id, request.prompt_version)
                ] = request
        for key, record in responses.items():
            solve = solves.get(key[:3])
            if solve is None or record["model_id"] != solve.model_id:
                raise ValueError(f"stored prompt response has no matching solve for {key!r}")
            if (
                record["question_hash"] != solve.question_hash
                or record["solve_segment"] != solve.solve_segment
                or record["outcome"] != solve.outcome
            ):
                raise ValueError(f"stored prompt response solve identity differs for {key!r}")
            if (record["temperature"], record["max_tokens"], record["seed"]) != (
                settings.temperature, settings.rubric_max_tokens, settings.seed
            ):
                raise ValueError(f"stored prompt decoding provenance differs for {key!r}")
            expected = expected_requests.get(key)
            if expected is None:
                raise ValueError(f"stored prompt version is not in this comparison: {key!r}")
            if record["prompt_hash"] != expected.prompt_hash or record["messages"] != [
                asdict(turn) for turn in expected.turns
            ]:
                raise ValueError(f"stored complete prompt provenance differs for {key!r}")

    @staticmethod
    def _pairs_complete(solves, responses):
        return bool(solves) and all(
            sum(1 for response_key in responses if response_key[:3] == key) == 2
            for key in solves
        )

    def _write_summary(self, solves, responses, models, datasets, settings, resume, metadata):
        report = self.reporter.report(responses.values())
        if not self._pairs_complete(solves, responses):
            report["decision"] = {
                "status": "incomplete",
                "reasons": ["incomplete_prompt_pairs"],
                "prompt_search_performed": False,
            }
        evidence_status = report["decision"]["status"]
        if evidence_status == "human_review":
            evidence_status = "measured"
        payload = {
            "metadata": {
                "experiment_ticket": 145,
                "real_model_evidence": bool((metadata or {}).get("checkpoint_verified")),
                "evidence_status": evidence_status,
                "models": [asdict(model) for model in models],
                "datasets": [asdict(dataset) for dataset in datasets],
                "generation": asdict(settings),
                "resume": resume,
                **dict(metadata or {}),
            },
            "report": report,
            "pairing": {
                "total_solves": len(solves),
                "total_prompt_responses": len(responses),
                "complete_pairs": sum(
                    1 for key in solves
                    if sum(1 for response_key in responses if response_key[:3] == key) == 2
                ),
            },
        }
        self.summary_path.parent.mkdir(parents=True, exist_ok=True)
        self.summary_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
