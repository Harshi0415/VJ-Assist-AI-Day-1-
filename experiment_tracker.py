import json
from datetime import datetime, timezone
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
REPORT_DIR = BASE_DIR / "reports"
EXPERIMENTS_PATH = REPORT_DIR / "experiments.json"


def log_experiment(model_name, dataset_size, metrics, notes=""):
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    experiments = []

    if EXPERIMENTS_PATH.exists():
        with open(EXPERIMENTS_PATH, "r") as file:
            experiments = json.load(file)

    experiment = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model_name": model_name,
        "dataset_size": dataset_size,
        "metrics": metrics,
        "notes": notes
    }

    experiments.append(experiment)

    with open(EXPERIMENTS_PATH, "w") as file:
        json.dump(experiments, file, indent=4)

    print("\nExperiment logged successfully!")
    print("Total experiments:", len(experiments))