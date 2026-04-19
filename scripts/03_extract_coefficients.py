"""
Step 3: Extract linear model coefficients across expanding windows.

Refits Logit and Elastic Net for each expanding window using the
best hyperparameters stored in the tuning parquets, extracts the
standardized coefficients from the fitted pipeline, and saves
one parquet per (model, feature_set, horizon) combination.
"""

import pandas as pd

from src.data.loader import load_config
from src.models.training import extract_coefficients
from src.utils.helpers import PROJECT_ROOT


def main():
    config = load_config()
    dataset = pd.read_parquet(
        PROJECT_ROOT / config["paths"]["processed_data"] / "dataset.parquet"
    )
    results_dir = PROJECT_ROOT / config["output"]["models"]["results_dir"]
    print(f"Loaded dataset: {len(dataset)} obs")

    linear_models = [
        name for name in ["logit", "elasticnet"]
        if config["models"][name].get("enabled", False)
    ]

    for model_name in linear_models:
        print(f"\n{'='*50}")
        print(f"  MODEL: {model_name}")
        print(f"{'='*50}")
        extract_coefficients(model_name, config, dataset, results_dir)

    print("\nCoefficient extraction complete.")


if __name__ == "__main__":
    main()
