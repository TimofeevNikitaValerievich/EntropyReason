import hashlib
import json
import platform
import time
from collections import Counter
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

RUN_NAME = "pilot_train_1024"
SPLIT = "train"
LIMIT = 10
MAX_NEW_TOKENS = 1024
BASE_SEED = 42


def sha256_file(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def problem_seed(problem_id: str, base_seed: int) -> int:
    key = f"{base_seed}:{problem_id}".encode("utf-8")

    return int.from_bytes(
        hashlib.sha256(key).digest()[:4],
        "big",
    )


def read_json(path: Path):
    return json.loads(
        path.read_text(encoding="utf-8")
    )


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    temporary = path.with_suffix(
        path.suffix + ".tmp"
    )

    temporary.write_text(
        json.dumps(
            data,
            ensure_ascii=False,
            allow_nan=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    temporary.replace(path)


def prepare_run(run_dir: Path, manifest: dict) -> None:
    path = run_dir / "manifest.json"

    if path.exists():
        if read_json(path) != manifest:
            raise ValueError(
                "Run configuration changed. "
                "Choose a new RUN_NAME."
            )
    else:
        if any((run_dir / "records").glob("*.json")):
            raise ValueError(
                "Existing records have no manifest."
            )

        write_json(path, manifest)


def summarize(records: list[dict]) -> dict:
    total = len(records)

    if not total:
        raise ValueError("No records to summarize.")

    counts = Counter(
        record["status"] for record in records
    )

    correct = counts["correct"]
    parsed = correct + counts["incorrect"]

    return {
        "n_problems": total,
        "status_counts": {
            status: counts[status]
            for status in (
                "correct",
                "incorrect",
                "incomplete",
                "unparseable",
            )
        },
        "accuracy": correct / total,
        "conditional_accuracy": (
            correct / parsed if parsed else None
        ),
        "truncation_rate": sum(
            r["stop_reason"] == "length"
            for r in records
        ) / total,
        "mean_generated_tokens": sum(
            r["generated_tokens"] for r in records
        ) / total,
        "mean_generation_seconds": sum(
            r["generation_seconds"] for r in records
        ) / total,
    }


def main(
    *,
    run_name: str = RUN_NAME,
    split: str = SPLIT,
    limit: int = LIMIT,
    max_new_tokens: int = MAX_NEW_TOKENS,
) -> None:
    import matplotlib.pyplot as plt
    import torch
    import transformers

    from evaluation import (
        build_math_prompt,
        evaluate_answer,
    )
    from inference import (
        MODEL_PATH,
        generate,
        load_model,
    )
    from uncertainty import compute_token_metrics

    data_path = (
        PROJECT_ROOT
        / "data"
        / "processed"
        / f"{split}.jsonl"
    )

    with data_path.open(encoding="utf-8") as file:
        problems = [
            json.loads(line)
            for line in file
            if line.strip()
        ][:limit]

    ids = [
        problem["problem_id"]
        for problem in problems
    ]

    if len(ids) != limit or len(set(ids)) != len(ids):
        raise ValueError(
            "Unexpected dataset size or duplicate problem IDs."
        )

    model, tokenizer = load_model()

    run_dir = (
        PROJECT_ROOT
        / "artifacts"
        / "experiments"
        / run_name
    )

    records_dir = run_dir / "records"

    manifest = {
        "split": split,
        "problem_ids": ids,
        "base_seed": BASE_SEED,
        "max_new_tokens": max_new_tokens,
        "dataset_sha256": sha256_file(data_path),
        "model_files_sha256": {
            path.name: sha256_file(path)
            for path in sorted(MODEL_PATH.iterdir())
            if path.is_file()
        },
        "source_sha256": {
            name: sha256_file(PROJECT_ROOT / "src" / name)
            for name in (
                "inference.py",
                "uncertainty.py",
                "evaluation.py",
                "collect_trajectories.py",
            )
        },
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(model.device),
        "dtype": str(model.dtype),
    }

    prepare_run(run_dir, manifest)

    records = []

    for index, problem in enumerate(problems, start=1):
        problem_id = problem["problem_id"]
        path = records_dir / f"{problem_id}.json"

        if path.exists():
            record = read_json(path)

            if record["problem_id"] != problem_id:
                raise ValueError(
                    f"Record ID mismatch: {path}"
                )

            records.append(record)

            print(
                f"[{index}/{len(problems)}] "
                f"{problem_id}: already collected",
                flush=True,
            )

            continue

        seed = problem_seed(problem_id, BASE_SEED)
        torch.manual_seed(seed)

        prompt = build_math_prompt(
            problem["question"]
        )

        torch.cuda.synchronize(model.device)
        torch.cuda.reset_peak_memory_stats(model.device)

        start = time.perf_counter()

        result = generate(
            model,
            tokenizer,
            prompt,
            max_new_tokens=max_new_tokens,
        )

        torch.cuda.synchronize(model.device)

        elapsed = time.perf_counter() - start

        peak_vram = (
            torch.cuda.max_memory_allocated(model.device)
            / 1024**3
        )

        metrics = compute_token_metrics(
            result.logits,
            result.token_ids,
        )

        evaluation = evaluate_answer(
            result.final_text,
            problem["reference_answer"],
            result.stop_reason,
        )

        record = {
            "problem_id": problem_id,
            "split": split,
            "seed": seed,
            "question": problem["question"],
            "prompt": prompt,
            "reference_answer": problem["reference_answer"],
            "generated_text": result.text,
            "final_text": result.final_text,
            "predicted_answer": evaluation.predicted_answer,
            "status": evaluation.status,
            "stop_reason": result.stop_reason,
            "generated_tokens": result.token_ids.numel(),
            "generation_seconds": elapsed,
            "peak_vram_gib": peak_vram,
            "token_ids": result.token_ids.tolist(),
            "metrics": {
                name: values.tolist()
                for name, values in metrics.items()
            },
        }

        write_json(path, record)
        records.append(record)

        del result, metrics

        print(
            f"[{index}/{len(problems)}] "
            f"{problem_id}: {evaluation.status}, "
            f"{record['generated_tokens']} tokens, "
            f"{elapsed:.2f} s",
            flush=True,
        )

    summary = summarize(records)

    results_dir = PROJECT_ROOT / "results" / run_name

    write_json(
        results_dir / "summary.json",
        summary,
    )

    write_json(
        results_dir / "manifest.json",
        manifest,
    )

    first = records[0]
    entropy = first["metrics"]["entropy"]

    fig, ax = plt.subplots(figsize=(12, 4))

    ax.plot(
        range(1, len(entropy) + 1),
        entropy,
        linewidth=1,
    )

    ax.set(
        xlabel="Token position",
        ylabel="Entropy (nats)",
        title=(
            f"{first['problem_id']} — "
            f"{first['status']}"
        ),
    )

    ax.grid(alpha=0.25)

    fig.tight_layout()

    fig.savefig(
        results_dir / "entropy_first_problem.png",
        dpi=160,
    )

    plt.close(fig)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
