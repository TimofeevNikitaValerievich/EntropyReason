import pytest

from src import math_dataset
from src.math_dataset import (
    MathProblem,
    create_splits,
    extract_reference_answer,
)


@pytest.mark.parametrize(
    ("solution", "expected"),
    [
        ("Solution.\n#### 42", "42"),
        ("Solution.\n#### 1,250", "1250"),
        ("Solution.\n#### -15", "-15"),
        ("Solution.\n#### 105.60", "105.60"),
        ("Solution.\n#### 0", "0"),
    ],
)
def test_extract_reference_answer(solution, expected):
    assert extract_reference_answer(solution) == expected


def test_missing_answer_marker():
    with pytest.raises(ValueError):
        extract_reference_answer("No final answer.")


def test_create_splits(monkeypatch):
    def mock_load(split):
        return [
            MathProblem(
                problem_id=f"{split}_{i}",
                question=f"Question {i}",
                reference_solution="#### 42",
                reference_answer="42",
            )
            for i in range(20)
        ]

    monkeypatch.setattr(
        math_dataset,
        "load_gsm8k",
        mock_load,
    )

    splits = create_splits(
        train_size=10,
        validation_size=5,
        test_size=5,
        seed=42,
    )

    assert len(splits["train"]) == 10
    assert len(splits["validation"]) == 5
    assert len(splits["test"]) == 5

    train_ids = {
        problem.problem_id
        for problem in splits["train"]
    }

    validation_ids = {
        problem.problem_id
        for problem in splits["validation"]
    }

    test_ids = {
        problem.problem_id
        for problem in splits["test"]
    }

    assert train_ids.isdisjoint(validation_ids)
    assert train_ids.isdisjoint(test_ids)
    assert validation_ids.isdisjoint(test_ids)

    assert splits == create_splits(
        train_size=10,
        validation_size=5,
        test_size=5,
        seed=42,
    )
