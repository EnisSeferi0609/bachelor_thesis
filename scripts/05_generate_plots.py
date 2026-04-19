"""
Step 5: Generate all plots for the thesis.

Loads processed data and generates figures to outputs/figures/.
"""

import pandas as pd

from src.data.loader import load_config, load_gdp, load_gcee_recessions
from src.evaluation.plots import (
    plot_downturn_periods,
    plot_feature_target_distribution,
    plot_linear_coefficients,
    plot_recession_probabilities,
    plot_volatility_timeseries,
)
from src.utils.helpers import PROJECT_ROOT


def main():
    config = load_config()

    dataset = pd.read_parquet(PROJECT_ROOT / config["paths"]["processed_data"] / "dataset.parquet")
    results_dir = PROJECT_ROOT / config["output"]["models"]["results_dir"]

    # GDP with recession shading (Section 2)
    gdp  = load_gdp(config)
    gcee = load_gcee_recessions(config)
    plot_downturn_periods(gdp, gcee)

    # Panel B volatility measures time series (Appendix)
    plot_volatility_timeseries(dataset)

    # Feature distributions by recession status (Appendix)
    plot_feature_target_distribution(dataset)

    # Linear model coefficients (Section 4)
    logit_coef_path = results_dir / "logit_challenger_1m_coefficients.parquet"
    en_coef_path    = results_dir / "elasticnet_challenger_1m_coefficients.parquet"
    if logit_coef_path.exists() and en_coef_path.exists():
        logit_coef_df = pd.read_parquet(logit_coef_path)
        en_coef_df    = pd.read_parquet(en_coef_path)
        benchmark_features  = config["features"]["benchmark"]
        volatility_features = config["features"]["volatility"]
        feature_cols        = benchmark_features + volatility_features
        plot_linear_coefficients(logit_coef_df, en_coef_df, feature_cols, benchmark_features, volatility_features)
    else:
        print("Skipping linear coefficient plot — coefficients not found.")
        print("  Run scripts/03_extract_coefficients.py first.")

    # Recession probability time series (Section 4)
    sample_pred = results_dir / "logit_challenger_1m_predictions.parquet"
    if sample_pred.exists():
        for feature_set in ["benchmark", "challenger"]:
            for horizon in config["data"]["horizons"]:
                plot_recession_probabilities(results_dir, feature_set=feature_set, horizon=horizon)
    else:
        print("Skipping recession probability plots — predictions not found.")
        print("  Run scripts/02_train_models.py first.")


if __name__ == "__main__":
    main()
