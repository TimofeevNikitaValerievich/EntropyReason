import pytest

from src.evaluation import (
    evaluate_answer,
    extract_final_answer,
    extract_final_token_ids,
    get_stop_reason,
)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (r"The answer is \boxed{105.60}.", "105.60"),
        (r"\boxed{-15}", "-15"),
        (r"\boxed{1,250}", "1250"),
        (r"\boxed{0}", "0"),
        (r"\boxed{12,34}", None),
        (r"\boxed{42 dollars}", None),
        (r"\boxed{5} or \boxed{6}", None),
        (r"\boxed{105.6", None),
        ("The answer is 42.", None),
        (None, None),
    ],
)
def test_extract_final_answer(text, expected):
    assert extract_final_answer(text) == expected


@pytest.mark.parametrize(
    ("token_ids", "expected"),
    [
        ([1, 2, 99, 3, 4], [3, 4]),
        ([1, 2], None),
        ([1, 99, 2, 99, 3], None),
        ([1, 99], []),
    ],
)
def test_extract_final_token_ids(token_ids, expected):
    assert extract_final_token_ids(
        token_ids, 99
    ) == expected


@pytest.mark.parametrize(
    ("token_ids", "eos_ids", "expected"),
    [
        ([1, 9], [9, 10], "eos"),
        ([1, 2, 10], [9, 10], "eos"),
        ([1, 2, 3], [9, 10], "length"),
        ([1, 2], 9, "other"),
        ([1, 9], 9, "eos"),
    ],
)
def test_get_stop_reason(token_ids, eos_ids, expected):
    assert get_stop_reason(
        token_ids, eos_ids, 3
    ) == expected


@pytest.mark.parametrize(
    ("text", "stop_reason", "status", "prediction"),
    [
        (r"\boxed{105.60}", "eos", "correct", "105.60"),
        (r"\boxed{106}", "eos", "incorrect", "106"),
        (None, "length", "incomplete", None),
        (r"\boxed{105.6}", "length", "incomplete", "105.6"),
        (None, "eos", "unparseable", None),
        ("105.6", "eos", "unparseable", None),
    ],
)
def test_evaluate_answer(
    text, stop_reason, status, prediction
):
    result = evaluate_answer(
        text, "105.6", stop_reason
    )

    assert result.status == status
    assert result.predicted_answer == prediction
    assert result.is_correct == (status == "correct")
