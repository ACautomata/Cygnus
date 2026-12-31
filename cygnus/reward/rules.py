"""Reward rules copied from the RLCR paper code (``reward_fns.py``)."""

from __future__ import annotations

import logging
import multiprocessing
import re
import string
import threading
from concurrent.futures import Future, ProcessPoolExecutor, TimeoutError, wait
from concurrent.futures.process import BrokenProcessPool

from math_verify import parse, verify

from microscopium import Condition, Lean, Relation, check

from cygnus.reward.formula import RewardFormula
from cygnus.reward.parse import ConfidenceParser

LOGGER = logging.getLogger("cygnus.reward.verifier")


class FormatRule:
    """The paper's solve-segment format check."""

    PATTERNS = {
        "ta": r".*?</think>\s*<answer>.*?</answer>\s*\Z",
        "tabc": (
            r".*?</think>\s*<answer>.*?</answer>\s*"
            r"<analysis>.*?</analysis>\s*"
            r"<confidence>.*?</confidence>\s*\Z"
        ),
    }

    def __init__(self, confidence_parser: ConfidenceParser | None = None) -> None:
        self.confidence_parser = confidence_parser or ConfidenceParser()

    @check(
        Lean(project="cygnus", module="Frontier.Mechanism.Reward", theorem="Frontier.Mechanism.mech_rlcr_missing_label_reward_zero"),
        relation=Relation(
            id="confidence.missing_label",
            property="A missing confidence tag fails the RLCR format predicate.",
            conditions=(Condition("domain", "tabc variant with absent label"),),
            mapping={"label present": "confidence tag exists"},
            tests=(
                "tests/test_confidence_relations.py::TestConfidenceRelations::test_missing_replacements_and_paper_bounds",
                "tests/reward/test_rules.py::TestRewardRules::test_tabc_format_requires_parseable_confidence_in_unit_interval",
            ),
        ),
    )
    def accepts(self, content: str, variant: str) -> bool:
        """Return whether ``content`` follows the paper's format pattern.

        ``variant`` is ``"ta"`` or ``"tabc"``. For a variant with a confidence
        tag, the paper also requires the last tag to hold a float in [0, 1].
        """
        try:
            pattern = self.PATTERNS[variant]
        except KeyError as exc:
            raise ValueError(f"unknown format variant: {variant!r}") from exc

        if re.match(pattern, content, re.DOTALL | re.MULTILINE) is None:
            return False

        if "c" in variant:
            raw = self.confidence_parser.last_confidence_content(content)
            if raw is None:
                return False
            try:
                confidence = float(raw)
            except ValueError:
                return False
            return 0.0 <= confidence <= 1.0

        return True


class NormalizedExactMatch:
    """The paper evaluation's normalized exact-match fallback policy."""

    ARTICLES = re.compile(r"\b(a|an|the)\b")
    PUNCTUATION = frozenset(string.punctuation)

    def matches(self, prediction: str, ground_truth: str) -> bool:
        return self.normalize(prediction) == self.normalize(ground_truth)

    def normalize(self, text: str) -> str:
        lowered = text.lower()
        without_punctuation = "".join(
            character for character in lowered if character not in self.PUNCTUATION
        )
        without_articles = self.ARTICLES.sub(" ", without_punctuation)
        return " ".join(without_articles.split())


class NormalizedExactMatchJudge:
    """Grades an extracted answer with HotPotQA's normalized exact match.

    Surface differences are normalized by :class:`NormalizedExactMatch`. No
    math equivalence, semantic rewriting, or LLM judgement is applied. An
    answer that normalizes to the empty string is always incorrect, and extra
    explanation text is compared as part of the answer rather than stripped.
    """

    def __init__(self, normalized: NormalizedExactMatch | None = None) -> None:
        self.normalized = normalized or NormalizedExactMatch()

    def is_correct(self, gold_answer: str, answer: str) -> bool:
        gold = self.normalized.normalize(gold_answer)
        candidate = self.normalized.normalize(answer)
        if not gold or not candidate:
            return False
        return gold == candidate


class AnswerExtractor:
    """Reads the final answer tag from a solve segment."""

    ANSWER_PATTERN = re.compile(r"<answer>(.*?)</answer>", re.DOTALL | re.MULTILINE)

    def last_answer(self, content: str) -> str | None:
        """Return the content of the last <answer> tag, as the paper code does."""
        matches = self.ANSWER_PATTERN.findall(content)
        return matches[-1] if matches else None


class MathVerificationError(RuntimeError):
    """A math-verify failure that must not become an incorrect-answer reward."""


class MathVerifyTask:
    """One math-verify judgment executed on a spawned worker main thread."""

    def __init__(self, gold_answer: str, answer: str) -> None:
        self.gold_answer = gold_answer
        self.answer = answer

    def __call__(self) -> bool:
        try:
            return bool(verify(self.gold_answer, parse(self.answer)))
        except Exception as error:
            raise MathVerificationError(
                f"math verification failed ({type(error).__name__}); "
                f"answer={self.answer[:160]!r}: {error}"
            ) from error


class MainThreadMathVerifier:
    """Run signal-based math verification on a dedicated process main thread.

    The offending answer is graded incorrect when verification itself raises,
    while failures are logged with rate limiting so a broken worker cannot
    flood train.log. A worker still running after ``timeout_seconds`` is an
    explicit judging failure rather than evidence that the answer is wrong.
    """

    _failure_count = 0
    _failure_lock = threading.Lock()

    def __init__(self, timeout_seconds: float = 60.0) -> None:
        if timeout_seconds <= 0:
            raise ValueError("math verification timeout must be positive")
        self.timeout_seconds = timeout_seconds
        self._executor: ProcessPoolExecutor | None = None
        self._lock = threading.Lock()

    def is_correct(self, gold_answer: str, answer: str) -> bool:
        task = MathVerifyTask(gold_answer, answer)
        if threading.current_thread() is threading.main_thread():
            try:
                return task()
            except Exception as error:
                self._warn_failure("answer verification", error)
                return False
        pool = None
        try:
            pool = self._pool()
            return self._await(pool, task)
        except MathVerificationError:
            raise
        except BrokenProcessPool as error:
            self._warn_failure("broken process pool", error)
            if pool is not None:
                self._discard_pool(pool)
            return self._retry(task)
        except Exception as error:
            self._warn_failure("process pool", error)
            return False

    def _retry(self, task: MathVerifyTask) -> bool:
        try:
            retry_pool = self._pool()
            return self._await(retry_pool, task)
        except MathVerificationError:
            raise
        except Exception as error:
            self._warn_failure("process pool retry", error)
            return False

    def _await(
        self, pool: ProcessPoolExecutor, task: MathVerifyTask
    ) -> bool:
        future = pool.submit(task)
        if not isinstance(future, Future):
            return bool(future.result())
        done, pending = wait([future], timeout=self.timeout_seconds)
        if pending:
            self._discard_pool(pool)
            raise MathVerificationError(
                "math verification timed out; "
                f"answer={task.answer[:160]!r}: "
                f"exceeded {self.timeout_seconds} seconds"
            ) from TimeoutError(
                f"math verification timed out after {self.timeout_seconds} seconds"
            )
        return bool(future.result())

    @classmethod
    def _warn_failure(cls, scope: str, error: BaseException) -> None:
        with cls._failure_lock:
            cls._failure_count += 1
            count = cls._failure_count
        # A broken verifier can fail on every rollout. Keep the first ten
        # failures and one heartbeat per thousand so train.log stays usable.
        if count <= 10 or count % 1000 == 0:
            LOGGER.warning(
                "math verifier %s failed; grading incorrect: %s: %s "
                "(cumulative failures=%d)",
                scope,
                type(error).__name__,
                error,
                count,
            )

    def _discard_pool(self, pool: ProcessPoolExecutor) -> None:
        with self._lock:
            if self._executor is not pool:
                return
            self._executor = None
        pool.shutdown(wait=False, cancel_futures=True)

    def _pool(self) -> ProcessPoolExecutor:
        with self._lock:
            if self._executor is None:
                self._executor = ProcessPoolExecutor(
                    max_workers=1,
                    mp_context=multiprocessing.get_context("spawn"),
                )
            return self._executor


class OutcomeJudge:
    """Grades an extracted answer with math-verify in a signal-safe context."""

    def __init__(self, verifier: MainThreadMathVerifier | None = None) -> None:
        self.verifier = verifier or MainThreadMathVerifier()

    def is_correct(self, gold_answer: str, answer: str) -> bool:
        """Grade ``answer`` with math-verify, in the paper's argument order.

        A verifier failure remains explicit rather than becoming evidence that
        the answer is wrong; its original exception stays on ``__cause__``.
        """
        try:
            return self.verifier.is_correct(gold_answer, answer)
        except MathVerificationError:
            raise
        except Exception as error:
            raise MathVerificationError(
                f"math verification failed; answer={answer[:160]!r}: {error}"
            ) from error
