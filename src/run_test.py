from collect_trajectories import main as collect


def main() -> None:
    collect(
        run_name="main_test_2048",
        split="test",
        limit=100,
        max_new_tokens=2048,
    )


if __name__ == "__main__":
    main()