import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
EXPERIMENTS_PATH = BASE_DIR / "reports" / "experiments.json"


def compare_experiments():
    if not EXPERIMENTS_PATH.exists():
        print("No experiment history found.")
        return

    with open(EXPERIMENTS_PATH, "r") as file:
        experiments = json.load(file)

    if len(experiments) < 2:
        print("At least 2 training runs are required.")
        print("Current training runs:", len(experiments))
        return

    print("\nEXPERIMENT COMPARISON")
    print("-" * 65)

    ranked = sorted(
        experiments,
        key=lambda item: item["metrics"]["macro_f1_score"],
        reverse=True
    )

    for index, experiment in enumerate(ranked, start=1):
        metrics = experiment["metrics"]

        print(f"\nRun {index}")
        print("Model:", experiment["model_name"])
        print("Timestamp:", experiment["timestamp"])
        print("Dataset Size:", experiment["dataset_size"])
        print("Accuracy:", metrics["accuracy"])
        print("Macro F1:", metrics["macro_f1_score"])

    print("\nBEST EXPERIMENT")
    print("Model:", ranked[0]["model_name"])
    print("Best Macro F1:", ranked[0]["metrics"]["macro_f1_score"])


if __name__ == "__main__":
    compare_experiments()