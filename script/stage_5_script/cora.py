from pathlib import Path
import csv

from local_code.stage_5_code.trainmodel import train_and_evaluate

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_ROOT = PROJECT_ROOT / "data" / "stage_5_data"
OUTPUT_ROOT = PROJECT_ROOT / "result" / "stage_5_result"

# Stage 5.3 only:
DATASETS = ["cora"]

def main():
    results = []

    for dataset in DATASETS:
        result = train_and_evaluate(
            dataset_name=dataset,
            dataset_root=DATASET_ROOT,
            output_root=OUTPUT_ROOT,
            seed=42,
            hidden_dim=16,
            learning_rate=0.01,
            weight_decay=5e-4,
            max_epochs=1000,
            patience=10,
        )
        results.append(result)

    if results:
        OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
        summary_file = OUTPUT_ROOT / "stage5_summary.csv"
        with open(summary_file, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
            writer.writeheader()
            writer.writerows(results)
        print(f"Summary saved to: {summary_file}")


if __name__ == "__main__":
    main()