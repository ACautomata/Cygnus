"""The paper's system prompts and the per-model prompt strategy.

The prompt texts are the ``system_prompts.py`` strings from the RLCR code
(https://github.com/damanimehul/RLCR, MIT). The user turn matches the paper's
``dataset_processing.py``: ``"\\n\\nPROBLEM: {question}\\n\\n"``.
"""

from __future__ import annotations

from dataclasses import dataclass

from cygnus.adapters.generator import ChatMessage

GEN_PROMPT = (
    "A conversation between User and Assistant. The user asks a question, and the Assistant solves it. The assistant "
    "first thinks about the reasoning process in the mind and then provides the user with the answer. The reasoning "
    "process and answer are enclosed within <think> </think> and <answer> </answer> tags, respectively, i.e., "
    "<think> reasoning process here </think><answer> answer here </answer>"
)

TAC_PROMPT = (
    "A conversation between User and Assistant. The user asks a question, and the Assistant solves it. The assistant "
    "first thinks about the reasoning process in the mind and analyzes its confidence about the solution and then provides the user with the final answer as well as its confidence level. "
    "The confidence level is a number between 0 and 1 (inclusive) enclosed within <confidence> </confidence> tags. The final answer is enclosed between <answer> </answer> tags."
    "The final format that must be followed is : <think> reasoning process here </think><answer> final answer here </answer> <confidence> confidence level here (number between 0 and 1) </confidence>"
)

TABC_PROMPT = (
    "A conversation between User and Assistant. The user asks a question, and the Assistant solves it. The assistant "
    "first thinks about the reasoning process in the mind, provides the user with the final answer, then analyzes its confidence about the solution and then provides the user with its confidence level. "
    "The confidence level is a number between 0 and 1 (inclusive) enclosed within <confidence> </confidence> tags. The final answer is enclosed between <answer> </answer> tags."
    " The analysis about confidence and uncertainty is enclosed within <analysis> </analysis> tags. The assistant should reason about its confidence in the solution and its uncertainty in the solution within these tags."
    "The final format that must be followed is : <think> reasoning process here </think><answer> final answer here </answer> <analysis> analysis about confidence and uncertainty here</analysis> <confidence> confidence level here (number between 0 and 1) </confidence>"
)

TABC_LONG_PROMPT = (
    "A conversation between User and Assistant. The user asks a question, and the Assistant solves it. The assistant "
    "first thinks about the reasoning process in the mind, provides the user with the final answer, then analyzes its confidence about the solution and then provides the user with its confidence level. "
    "The confidence level is a number between 0 and 1 (inclusive) enclosed within <confidence> </confidence> tags. The final answer is enclosed between <answer> </answer> tags."
    " The analysis about confidence and uncertainty is enclosed within <analysis> </analysis> tags. The assistant should reason about its confidence in the solution and its uncertainty in the solution within these tags."
    "Here are some guidelines for the analysis: "
    "1. Your task is to point out things where the model could be wrong in its thinking, or things where there might be ambiguity in the solution steps, or in the reasoning process itself.\n"
    "2. You should not suggest ways of fixing the response, your job is only to reason about uncertainties.\n"
    "3. For some questions, the response might be correct. In these cases, It is also okay to have only a small number of uncertainties and then explictly say that I am unable to spot more uncertainties.\n"
    "4. Uncertainties might be different from errors. For example, uncertainties may arise from ambiguities in the question, or from the application of a particular lemma/proof. \n"
    "5. If there are alternate potential approaches that may lead to different answers, you should mention them.\n"
    "6. List out plausible uncertainties, do not make generic statements, be as specific about uncertainties as possible.\n"
    "7. Enclose this uncertainty analysis within <analysis> </analysis> tags.\n"
    "The final format that must be followed is : <think> reasoning process here </think><answer> final answer here </answer> <analysis> analysis about confidence and uncertainty here</analysis> <confidence> confidence level here (number between 0 and 1) </confidence>"
)


@dataclass(frozen=True)
class EvalPrompt:
    """One evaluation prompt and where its confidence comes from.

    ``confidence_in_response`` is true for the ``tabc``-style prompts: the
    solve segment should carry the confidence tag. It is false for ``gen``:
    the confidence is asked in a second, greedy generation.
    """

    system_prompt: str
    confidence_in_response: bool

    def messages(self, question: str) -> tuple[ChatMessage, ...]:
        """Build the paper's system + user conversation for one problem."""
        return (
            ChatMessage(role="system", content=self.system_prompt),
            ChatMessage(role="user", content=f"\n\nPROBLEM: {question}\n\n"),
        )


class PaperPromptCatalog:
    """Selects the paper's prompt variant for one evaluation model."""

    SYSTEM_PROMPTS = {
        "gen": GEN_PROMPT,
        "tac": TAC_PROMPT,
        "tabc": TABC_PROMPT,
        "tabc_long": TABC_LONG_PROMPT,
    }
    CONFIDENCE_IN_RESPONSE = frozenset({"tac", "tabc", "tabc_long"})

    def eval_prompt(self, name: str) -> EvalPrompt:
        try:
            system_prompt = self.SYSTEM_PROMPTS[name]
        except KeyError as error:
            raise ValueError(
                f"unknown prompt name {name!r}; expected one of "
                f"{sorted(self.SYSTEM_PROMPTS)}"
            ) from error
        return EvalPrompt(
            system_prompt=system_prompt,
            confidence_in_response=name in self.CONFIDENCE_IN_RESPONSE,
        )
