from collect_trajectories import main as collect


def main() -> None:
    collect(
        run_name="main_train_2048",
        split="train",
        limit=200,
        max_new_tokens=2048,
    )

    collect(
        run_name="main_validation_2048",
        split="validation",
        limit=50,
        max_new_tokens=2048,
    )


if __name__ == "__main__":
    main()