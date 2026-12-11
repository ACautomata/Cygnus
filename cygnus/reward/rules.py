"""Reward rules copied from the RLCR paper code (``reward_fns.py``)."""

from __future__ import annotations

import logging
import multiprocessing
import re
import string
import threading
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool

from math_verify import parse, verify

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


class AnswerExtractor:
    """Reads the final answer tag from a solve segment."""

    ANSWER_PATTERN = re.compile(r"<answer>(.*?)</answer>", re.DOTALL | re.MULTILINE)

    def last_answer(self, content: str) -> str | None:
        """Return the content of the last <answer> tag, as the paper code does."""
        matches = self.ANSWER_PATTERN.findall(content)
        return matches[-1] if matches else None


class MainThreadMathVerifier:
    """Run signal-based math verification on a dedicated process main thread."""

    _executor: ProcessPoolExecutor | None = None
    _lock = threading.Lock()
    _failure_count = 0

    def is_correct(self, gold_answer: str, answer: str) -> bool:
        try:
            if threading.current_thread() is threading.main_thread():
                return bool(verify(gold_answer, parse(answer)))
            return (
                self._pool()
                .submit(MainThreadMathVerifier.is_correct, self, gold_answer, answer)
                .result()
            )
        except BrokenProcessPool as error:
            self._warn_failure("broken process pool", error)
            self._discard_pool()
            try:
                return (
                    self._pool()
                    .submit(
                        MainThreadMathVerifier.is_correct, self, gold_answer, answer
                    )
                    .result()
                )
            except Exception as error:  # noqa: BLE001 - paper grades failure false
                self._warn_failure("process pool retry", error)
                return False
        except Exception as error:  # noqa: BLE001 - paper grading contract
            # One unusual answer must not abort a reward group. A pool failure
            # is also visible to the operator instead of looking like a wrong answer.
            scope = (
                "answer verification"
                if threading.current_thread() is threading.main_thread()
                else "process pool"
            )
            self._warn_failure(scope, error)
            return False

    @classmethod
    def _warn_failure(cls, scope: str, error: BaseException) -> None:
        with cls._lock:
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

    @classmethod
    def _discard_pool(cls) -> None:
        with cls._lock:
            if cls._executor is not None:
                cls._executor.shutdown(wait=False, cancel_futures=True)
                cls._executor = None

    @classmethod
    def _pool(cls) -> ProcessPoolExecutor:
        with cls._lock:
            if cls._executor is None:
                cls._executor = ProcessPoolExecutor(
                    max_workers=1,
                    mp_context=multiprocessing.get_context("spawn"),
                )
            return cls._executor


class OutcomeJudge:
    """Grades an extracted answer with math-verify in a signal-safe context."""

    def __init__(self, verifier: MainThreadMathVerifier | None = None) -> None:
        self.verifier = verifier or MainThreadMathVerifier()

    def is_correct(self, gold_answer: str, answer: str) -> bool:
        """Grade ``answer`` with math-verify, in the paper's argument order."""
        return self.verifier.is_correct(gold_answer, answer)


class RewardFormula:
    """The Brier term and the reward composition from the paper code."""

    def brier_term(self, outcome: int, confidence: float) -> float:
        """Return ``1 - (outcome - confidence) ** 2``."""
        return 1.0 - (float(outcome) - float(confidence)) ** 2

    def compose(
        self,
        format_valid: bool,
        outcome: int,
        brier: float,
        brier_coefficient: float,
    ) -> float:
        """Compose the paper-code reward.

        Format failure zeroes all three terms. The outcome term and the Brier
        term are already zero in that case, so the reward is zero.
        """
        if not format_valid:
            return 0.0
        return 0.5 + 0.5 * float(outcome) + brier_coefficient * brier
