
from pathlib import Path

from local_code.stage_5_code.trainmodel import train_and_evaluate


# Project directory
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Dataset directory
DATA_ROOT = PROJECT_ROOT / "data" / "stage_5_data"

# Result directory
OUTPUT_ROOT = PROJECT_ROOT / "result" / "stage_5_result"


def main():

    # Stage 5.4: Train and evaluate on Pubmed and Citeseer
    DATASETS = ["pubmed", "citeseer"]

    for dataset_name in DATASETS:

        print("\n" + "=" * 60)
        print(f"STARTING GCN EXPERIMENT: {dataset_name.upper()}")
        print("=" * 60)

        dataset_path = DATA_ROOT / dataset_name

        # Check dataset folder
        if not dataset_path.exists():
            raise FileNotFoundError(
                f"Dataset not found: {dataset_path}"
            )

        # Train a NEW GCN model for this dataset
        metrics = train_and_evaluate(
            dataset_name=dataset_name,
            dataset_root=DATA_ROOT,  # Changed this line
            output_root=OUTPUT_ROOT,
            seed=42,
            hidden_dim=16,
            learning_rate=0.01,
            weight_decay=5e-4,
            max_epochs=1000,
            patience=10
        )

        print(f"\n{dataset_name.upper()} experiment completed!")
        print(metrics)


if __name__ == "__main__":
    main()
