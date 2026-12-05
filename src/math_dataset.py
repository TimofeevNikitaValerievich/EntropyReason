import json
import random
from dataclasses import asdict, dataclass
from decimal import Decimal
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw" / "gsm8k"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"

SEED = 42

TRAIN_SIZE = 200
VALIDATION_SIZE = 50
TEST_SIZE = 100


@dataclass(frozen=True)
class MathProblem:
    problem_id: str
    question: str
    reference_solution: str
    reference_answer: str


def extract_reference_answer(answer: str) -> str:
    if "####" not in answer:
        raise ValueError("Reference answer marker not found.")

    value = answer.rsplit("####", 1)[1]
    value = value.strip().replace(",", "")

    number = Decimal(value)

    if not number.is_finite():
        raise ValueError("Reference answer must be finite.")

    return format(number, "f")


def load_gsm8k(split: str) -> list[MathProblem]:
    if split not in ("train", "test"):
        raise ValueError(f"Unknown split: {split}")

    path = RAW_DATA_DIR / f"{split}.jsonl"

    if not path.is_file():
        raise FileNotFoundError(
            f"Dataset file not found: {path}"
        )

    problems = []

    with path.open(encoding="utf-8") as file:
        for index, line in enumerate(file):
            record = json.loads(line)

            problems.append(
                MathProblem(
                    problem_id=f"gsm8k_{split}_{index:05d}",
                    question=record["question"],
                    reference_solution=record["answer"],
                    reference_answer=extract_reference_answer(
                        record["answer"]
                    ),
                )
            )

    return problems


def create_splits(
    train_size: int = TRAIN_SIZE,
    validation_size: int = VALIDATION_SIZE,
    test_size: int = TEST_SIZE,
    seed: int = SEED,
) -> dict[str, list[MathProblem]]:

    if min(train_size, validation_size, test_size) < 1:
        raise ValueError("Split sizes must be positive.")

    train_problems = load_gsm8k("train")
    test_problems = load_gsm8k("test")

    rng = random.Random(seed)

    selected_train = rng.sample(
        train_problems,
        train_size + validation_size,
    )

    selected_test = rng.sample(
        test_problems,
        test_size,
    )

    return {
        "train": selected_train[:train_size],
        "validation": selected_train[train_size:],
        "test": selected_test,
    }


def save_splits(
    splits: dict[str, list[MathProblem]],
) -> None:

    PROCESSED_DATA_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    for split_name, problems in splits.items():
        path = PROCESSED_DATA_DIR / f"{split_name}.jsonl"

        with path.open("w", encoding="utf-8") as file:
            for problem in problems:
                record = json.dumps(
                    asdict(problem),
                    ensure_ascii=False,
                )

                file.write(record + "\n")

        print(
            f"{split_name}: {len(problems)} problems"
            f" -> {path}"
        )


def main() -> None:
    splits = create_splits()
    save_splits(splits)

    example = splits["train"][0]

    print("\nExample problem:")
    print(f"ID: {example.problem_id}")
    print(f"Question: {example.question}")
    print(f"Reference answer: {example.reference_answer}")


if __name__ == "__main__":
    main()
