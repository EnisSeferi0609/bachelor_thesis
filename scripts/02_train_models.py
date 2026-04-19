"""
Step 2: Model training pipeline.

Trains models using expanding-window CV across all combinations of
horizons and feature sets. Saves out-of-sample predictions and tuning
history to outputs/models/results/.

"""

import pandas as pd
import numpy as np

from src.data.loader import load_config
from src.models.estimators import get_model_and_params
from src.models.training import expanding_window_cv
from src.utils.helpers import PROJECT_ROOT


def train_model(
    model_name: str,
    config: dict,
    dataset: pd.DataFrame,
) -> None:
    """Train a single model across all horizons and feature sets."""

    horizons = config["data"]["horizons"]
    feature_groups = config["features"]
    ew_cfg = config["training"]["expanding_window"]
    hp_cfg = config["training"]["hyperparameter_tuning"]

    # Output directory
    results_dir = PROJECT_ROOT / config["output"]["models"]["results_dir"]
    results_dir.mkdir(parents=True, exist_ok=True)

    estimator, param_grid = get_model_and_params(model_name, config)

    benchmark_features = feature_groups["benchmark"]
    volatility_features = feature_groups["volatility"]

    feature_sets = {
        "benchmark": benchmark_features,
        "challenger": benchmark_features + volatility_features,
    }

    for horizon in horizons:
        target_col = f"y_{horizon}m"

        # Drop rows with NaN in target OR any feature (using challenger superset)
        # so that benchmark and challenger are evaluated on identical observations (important for DM test)
        all_features = feature_sets["challenger"]
        data = dataset.dropna(subset=[target_col] + all_features).copy()

        for fs_name, feature_cols in feature_sets.items():
            run_id = f"{model_name}_{fs_name}_{horizon}m"
            print(f"\n{'='*60}")
            print(f"  {run_id}")
            print(f"  Features: {len(feature_cols)} | Obs: {len(data)} | Target: {target_col}")
            print(f"{'='*60}")

            X = data[feature_cols]
            y = data[target_col]

            results = expanding_window_cv(
                X=X,
                y=y,
                estimator=estimator,
                param_grid=param_grid,
                initial_train_size=ew_cfg["initial_train_size"],
                refit_every=ew_cfg["refit_every"],
                n_splits=hp_cfg["n_splits"],
                scoring=hp_cfg["scoring"],
            )

            # Save predictions
            preds = results["predictions"].copy()
            # Add the actual date for each prediction
            preds["date"] = data.loc[preds["index"].values, "date"].values
            preds.to_parquet(results_dir / f"{run_id}_predictions.parquet", index=False)

            # Save tuning history
            tuning_rows = []
            for i, (params, score) in enumerate(
                zip(results["best_params"], results["cv_scores"])
            ):
                row = {"window": i, "cv_score": score}
                row.update(params)
                tuning_rows.append(row)
            tuning_df = pd.DataFrame(tuning_rows)
            tuning_df.to_parquet(results_dir / f"{run_id}_tuning.parquet", index=False)

            # Print summary
            n_tuned = sum(1 for s in results["cv_scores"] if not np.isnan(s))
            n_default = len(results["cv_scores"]) - n_tuned
            print(f"  Windows: {len(results['cv_scores'])} ({n_tuned} tuned, {n_default} default)")
            print(f"  OOS predictions: {len(preds)}")
            print(f"  Saved: {run_id}_predictions.parquet, {run_id}_tuning.parquet")


def main():
    config = load_config()

    dataset = pd.read_parquet(
        PROJECT_ROOT / config["paths"]["processed_data"] / "dataset.parquet"
    )
    print(f"Loaded dataset: {len(dataset)} obs, {dataset['date'].min():%Y-%m} to {dataset['date'].max():%Y-%m}")

    # Train enabled models
    models_to_train = [
        name for name in config["models"]
        if config["models"][name].get("enabled", False)
    ]

    for model_name in models_to_train:
        print(f"\n{'#'*60}")
        print(f"  MODEL: {model_name}")
        print(f"{'#'*60}")
        train_model(model_name, config, dataset)

    print("\n\nModel training complete.")


if __name__ == "__main__":
    main()
