"""Reward rules copied from the RLCR paper code (``reward_fns.py``)."""

from __future__ import annotations

import multiprocessing
import re
import threading
from concurrent.futures import ProcessPoolExecutor, TimeoutError
from concurrent.futures.process import BrokenProcessPool

from math_verify import parse, verify

from cygnus.reward.parse import ConfidenceParser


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
    """Run signal-based math verification on a dedicated process main thread."""

    def __init__(self, timeout_seconds: float = 60.0) -> None:
        if timeout_seconds <= 0:
            raise ValueError("math verification timeout must be positive")
        self.timeout_seconds = timeout_seconds
        self._executor: ProcessPoolExecutor | None = None
        self._lock = threading.Lock()

    def is_correct(self, gold_answer: str, answer: str) -> bool:
        task = MathVerifyTask(gold_answer, answer)
        if threading.current_thread() is threading.main_thread():
            return task()
        pool = self._pool()
        try:
            future = pool.submit(task)
            return future.result(timeout=self.timeout_seconds)
        except TimeoutError as error:
            self._discard_pool(pool)
            raise self._failure("verification timed out", answer, error) from error
        except MathVerificationError:
            raise
        except Exception as error:
            if isinstance(error, BrokenProcessPool):
                self._discard_pool(pool)
            raise self._failure(type(error).__name__, answer, error) from error

    def _failure(
        self, reason: str, answer: str, error: BaseException
    ) -> MathVerificationError:
        return MathVerificationError(
            f"math verification failed ({reason}); answer={answer[:160]!r}: {error}"
        )

    def _discard_pool(self, pool: ProcessPoolExecutor) -> None:
        with self._lock:
            if self._executor is pool:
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

        A verifier crash is a failed judgment, not evidence that the answer is
        wrong. Its original exception remains available through ``__cause__``.
        """
        try:
            return self.verifier.is_correct(gold_answer, answer)
        except MathVerificationError:
            raise
        except Exception as error:
            raise MathVerificationError(
                f"math verification failed; answer={answer[:160]!r}: {error}"
            ) from error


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
