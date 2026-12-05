import pytest

from src.collect_trajectories import (
    prepare_run,
    problem_seed,
    read_json,
    summarize,
    write_json,
)


def test_problem_seed():
    assert problem_seed("a", 42) == problem_seed("a", 42)
    assert problem_seed("a", 42) != problem_seed("b", 42)
    assert problem_seed("a", 42) != problem_seed("a", 43)


def test_resume_configuration(tmp_path):
    prepare_run(tmp_path, {"seed": 42})
    prepare_run(tmp_path, {"seed": 42})

    assert read_json(
        tmp_path / "manifest.json"
    ) == {"seed": 42}

    with pytest.raises(ValueError):
        prepare_run(tmp_path, {"seed": 43})


def test_atomic_write(tmp_path):
    path = tmp_path / "records" / "a.json"

    write_json(path, {"value": 1})
    write_json(path, {"value": 2})

    assert read_json(path) == {"value": 2}
    assert not path.with_suffix(".json.tmp").exists()


def test_summary():
    records = [
        {
            "status": status,
            "stop_reason": reason,
            "generated_tokens": 100,
            "generation_seconds": 2.0,
        }
        for status, reason in [
            ("correct", "eos"),
            ("incorrect", "eos"),
            ("incomplete", "length"),
            ("unparseable", "eos"),
        ]
    ]

    summary = summarize(records)

    assert summary["accuracy"] == 0.25
    assert summary["conditional_accuracy"] == 0.5
    assert summary["truncation_rate"] == 0.25
    assert summary["mean_generated_tokens"] == 100
    assert summary["mean_generation_seconds"] == 2.0


def test_summary_without_parsed_answers():
    records = [
        {
            "status": "incomplete",
            "stop_reason": "length",
            "generated_tokens": 100,
            "generation_seconds": 2.0,
        }
    ]

    assert summarize(records)["conditional_accuracy"] is None
