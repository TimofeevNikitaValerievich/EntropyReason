import re
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal
from typing import Literal


StopReason = Literal["eos", "length", "other"]

AnswerStatus = Literal[
    "correct",
    "incorrect",
    "incomplete",
    "unparseable",
]

NUMBER_PATTERN = re.compile(
    r"[+-]?(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)"
    r"(?:\.[0-9]+)?"
)

BOXED_PATTERN = re.compile(r"\\boxed\s*\{([^{}]*)\}")


@dataclass(frozen=True)
class EvaluationResult:
    status: AnswerStatus
    predicted_answer: str | None

    @property
    def is_correct(self) -> bool:
        return self.status == "correct"


def build_math_prompt(question: str) -> str:
    return (
        f"{question}\n\n"
        "Solve the problem step by step. "
        "After reasoning, put only the final numerical answer "
        "inside \\boxed{}. Do not include units inside the box."
    )


def get_stop_reason(
    token_ids: Sequence[int],
    eos_token_id: int | Sequence[int] | None,
    max_new_tokens: int,
) -> StopReason:

    if isinstance(eos_token_id, int):
        eos_ids = {eos_token_id}
    else:
        eos_ids = set(eos_token_id or [])

    if token_ids and token_ids[-1] in eos_ids:
        return "eos"

    if len(token_ids) >= max_new_tokens:
        return "length"

    return "other"


def extract_final_token_ids(
    token_ids: list[int],
    end_think_id: int,
) -> list[int] | None:

    if token_ids.count(end_think_id) != 1:
        return None

    boundary = token_ids.index(end_think_id)

    return token_ids[boundary + 1:]


def extract_final_answer(
    final_text: str | None,
) -> str | None:

    if final_text is None or final_text.count(r"\boxed") != 1:
        return None

    match = BOXED_PATTERN.search(final_text)

    if match is None:
        return None

    value = match.group(1).strip()

    if NUMBER_PATTERN.fullmatch(value) is None:
        return None

    return value.replace(",", "")


def evaluate_answer(
    final_text: str | None,
    reference_answer: str,
    stop_reason: StopReason,
) -> EvaluationResult:

    predicted = extract_final_answer(final_text)
    reference = Decimal(reference_answer)

    if not reference.is_finite():
        raise ValueError("Reference answer must be finite.")

    if stop_reason != "eos":
        return EvaluationResult("incomplete", predicted)

    if predicted is None:
        return EvaluationResult("unparseable", None)

    status: AnswerStatus = (
        "correct"
        if Decimal(predicted) == reference
        else "incorrect"
    )

    return EvaluationResult(status, predicted)
