
from pathlib import Path
import subprocess
import sys

PROJECT_ROOT = Path(__file__).resolve().parent

PIPELINE = [
    "src/ingestion/generate_transactions.py",
    "src/ingestion/load_transactions.py",
    "src/models/train_anomaly_model.py",
    "src/explainability/shap_explainer.py",
]


def main():
    print("Starting FinSight AI data preparation...", flush=True)

    for script in PIPELINE:
        script_path = PROJECT_ROOT / script

        if not script_path.exists():
            raise FileNotFoundError(f"Script not found: {script_path}")

        print(f"\nRunning: {script}", flush=True)

        subprocess.run(
            [sys.executable, str(script_path)],
            cwd=PROJECT_ROOT,
            check=True,
        )

        print(f"Completed: {script}", flush=True)

    print("\nRunning dbt models...", flush=True)

    subprocess.run(
        [
            "dbt",
            "run",
            "--project-dir",
            str(PROJECT_ROOT / "dbt_project"),
            "--profiles-dir",
            str(PROJECT_ROOT / "dbt_project"),
        ],
        cwd=PROJECT_ROOT,
        check=True,
    )

    print("\nFinSight AI data preparation completed!", flush=True)


if __name__ == "__main__":
    main()
