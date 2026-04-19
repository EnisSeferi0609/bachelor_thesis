import sys
import warnings
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.loader import (
    load_config,
    load_dax,
    load_eurostoxx50,
    load_interest_rates,
    load_business_confidence,
    load_cpi,
    load_vstoxx,
    load_credit_spread,
    load_usd_eur,
    load_gcee_recessions,
    load_bund_yield,
)
from src.data.features import (
    create_target,
    compute_monthly_returns,
    compute_realized_volatility,
    compute_sx5e_returns,
    compute_term_spread,
    compute_monthly_vstoxx,
    compute_monthly_credit_spread,
    compute_rv_usd_eur,
    compute_rv_bund,
)
from src.models.estimators import get_model_and_params
from src.models.training import expanding_window_cv
from src.evaluation.metrics import diebold_mariano_test
from src.utils.helpers import PROJECT_ROOT

warnings.filterwarnings("ignore")

# Experiment definitions
EXPERIMENTS = {
    "A_original":      dict(start="2001-10", end="2025-11", rv_bund=True,  gcee_ext="zeros"),
    "B_no_bund":       dict(start="2001-10", end="2025-11", rv_bund=False, gcee_ext="zeros"),
    "C_truncated":     dict(start="2001-10", end="2022-09", rv_bund=True,  gcee_ext="none"),
    "D_long_start":    dict(start="1999-01", end="2025-11", rv_bund=False, gcee_ext="zeros"),
    "E_with_recession":dict(start="2001-10", end="2024-12", rv_bund=True,  gcee_ext="recession"),
    "F_current":       dict(start="1999-01", end="2022-09", rv_bund=False, gcee_ext="none"),
}

# SVR JG 2025/26 Kasten 5: recession from Q4 2022, GDP negative in 2023 and 2024
RECESSION_START = pd.Timestamp("2022-10-01")
RECESSION_END   = pd.Timestamp("2024-12-01")

# Models to run
MODELS = ["logit", "elasticnet", "random_forest", "gradient_boosting"]
MODEL_LABELS = {
    "logit":             "Logit",
    "elasticnet":        "Elastic Net",
    "random_forest":     "Random Forest",
    "gradient_boosting": "Gradient Boosting",
}
HORIZONS = [1, 3]

BENCHMARK_FEATURES = [
    "term_spread", "long_rate", "equity_returns", "sx5e_returns",
    "business_confidence", "cpi_inflation", "credit_spread", "fx_returns",
]
VOLATILITY_BASE = ["vstoxx", "rv_dax", "rv_usd_eur"]


# Data loading

def load_all_raw(config: dict) -> dict:
    """Load all raw data once — shared across all experiments."""
    print("Loading raw data (shared across experiments)...")
    raw = {
        "dax":    load_dax(config),
        "sx5e":   load_eurostoxx50(config),
        "rates":  load_interest_rates(config),
        "bci":    load_business_confidence(config),
        "cpi":    load_cpi(config),
        "vstoxx": load_vstoxx(config),
        "credit": load_credit_spread(config),
        "fx":     load_usd_eur(config),
        "gcee":   load_gcee_recessions(config),
        "bund":   load_bund_yield(config),
    }
    print(f"  DAX:    {raw['dax']['date'].min().date()} – {raw['dax']['date'].max().date()}")
    print(f"  VSTOXX: {raw['vstoxx']['date'].min().date()} – {raw['vstoxx']['date'].max().date()}")
    print(f"  FX:     {raw['fx']['date'].min().date()} – {raw['fx']['date'].max().date()}")
    print(f"  GCEE:   {raw['gcee']['date'].min().date()} – {raw['gcee']['date'].max().date()}")
    return raw


# Dataset construction

def build_dataset(exp: dict, raw: dict) -> pd.DataFrame:
    """Construct the monthly panel for one experiment configuration."""
    start = pd.to_datetime(exp["start"])
    end   = pd.to_datetime(exp["end"])

    # GCEE recession indicator
    gcee = raw["gcee"].copy()
    last = gcee["date"].max()

    if exp["gcee_ext"] == "zeros" and last < end:
        ext = pd.DataFrame({
            "date":     pd.date_range(last + pd.offsets.MonthBegin(1), end, freq="MS"),
            "downturn": 0,
        })
        gcee = pd.concat([gcee, ext], ignore_index=True)

    elif exp["gcee_ext"] == "recession" and last < end:
        ext_dates = pd.date_range(last + pd.offsets.MonthBegin(1), end, freq="MS")
        gcee = pd.concat([gcee, pd.DataFrame({
            "date":     ext_dates,
            "downturn": [1 if RECESSION_START <= d <= RECESSION_END else 0
                         for d in ext_dates],
        })], ignore_index=True)

    # gcee_ext == "none": no extension (data ends at config end_date = Sep 2022)

    # Features
    equity_returns = compute_monthly_returns(raw["dax"],  name="equity_returns")
    rv_dax         = compute_realized_volatility(raw["dax"], name="rv_dax")
    sx5e_returns   = compute_sx5e_returns(raw["sx5e"])
    term_spread    = compute_term_spread(raw["rates"])
    vstoxx         = compute_monthly_vstoxx(raw["vstoxx"])
    credit_spread  = compute_monthly_credit_spread(raw["credit"])
    fx_returns     = compute_monthly_returns(raw["fx"], price_col="usd_per_eur", name="fx_returns")
    rv_usd_eur     = compute_rv_usd_eur(raw["fx"])

    # Publication lags: BCI and CPI shifted +1 month
    bci = raw["bci"].copy(); bci["date"] = bci["date"] + pd.DateOffset(months=1)
    cpi = raw["cpi"].copy(); cpi["date"] = cpi["date"] + pd.DateOffset(months=1)

    # Merge
    df = (
        gcee
        .merge(equity_returns,                       on="date", how="left")
        .merge(sx5e_returns,                         on="date", how="left")
        .merge(rv_dax,                               on="date", how="left")
        .merge(raw["rates"][["date", "long_rate"]],  on="date", how="left")
        .merge(term_spread,                          on="date", how="left")
        .merge(bci,                                  on="date", how="left")
        .merge(cpi,                                  on="date", how="left")
        .merge(vstoxx,                               on="date", how="left")
        .merge(credit_spread,                        on="date", how="left")
        .merge(fx_returns,                           on="date", how="left")
        .merge(rv_usd_eur,                           on="date", how="left")
    )

    if exp["rv_bund"]:
        rv_bund = compute_rv_bund(raw["bund"])
        df = df.merge(rv_bund, on="date", how="left")

    # Targets
    for h in HORIZONS:
        df[f"y_{h}m"] = create_target(df["downturn"], horizon=h)

    # Date filter
    df = df[(df["date"] >= start) & (df["date"] <= end)].reset_index(drop=True)
    return df


# Training & evaluation

def run_experiment(exp_name: str, exp: dict, df: pd.DataFrame, config: dict) -> list[dict]:
    """
    Train all models for one experiment and return DM test results.
    """
    vol_features     = VOLATILITY_BASE + (["rv_bund_10y"] if exp["rv_bund"] else [])
    feature_sets     = {
        "benchmark":  BENCHMARK_FEATURES,
        "challenger": BENCHMARK_FEATURES + vol_features,
    }
    ew_cfg  = config["training"]["expanding_window"]
    tune_cfg = config["training"]["hyperparameter_tuning"]

    rows = []

    for h in HORIZONS:
        target_col   = f"y_{h}m"
        all_feats    = feature_sets["challenger"]
        missing_cols = [f for f in all_feats if f not in df.columns]
        if missing_cols:
            print(f"  [{exp_name}] h={h}m: missing columns {missing_cols} — skipping horizon")
            continue

        df_h = df.dropna(subset=all_feats + [target_col]).reset_index(drop=True)
        n_total = len(df_h)

        if n_total < ew_cfg["initial_train_size"] + 12:
            print(f"  [{exp_name}] h={h}m: only {n_total} rows after NaN drop — skipping")
            continue

        y = df_h[target_col].astype(int)
        n_oos = n_total - ew_cfg["initial_train_size"]
        n_pos = int(y.iloc[ew_cfg["initial_train_size"]:].sum())
        print(f"  [{exp_name}] h={h}m: {n_total} rows, {n_oos} OOS, "
              f"{n_pos} positives ({n_pos/n_oos:.1%})")

        preds = {}
        for fs_name, features in feature_sets.items():
            X = df_h[features]
            for model_name in MODELS:
                label = f"{model_name}/{fs_name}"
                estimator, param_grid = get_model_and_params(model_name, config)
                result = expanding_window_cv(
                    X, y, estimator, param_grid,
                    initial_train_size = ew_cfg["initial_train_size"],
                    refit_every        = ew_cfg["refit_every"],
                    n_splits           = tune_cfg["n_splits"],
                    scoring            = tune_cfg["scoring"],
                )
                preds[(model_name, fs_name)] = result["predictions"]
                print(f"    ✓ {label}")

        # DM tests
        for model_name in MODELS:
            b_df = preds.get((model_name, "benchmark"))
            c_df = preds.get((model_name, "challenger"))
            if b_df is None or c_df is None or len(b_df) == 0 or len(c_df) == 0:
                continue

            # Align on shared index positions
            n = min(len(b_df), len(c_df))
            y_true  = b_df["y_true"].values[:n]
            prob_b  = b_df["y_pred_proba"].values[:n]
            prob_c  = c_df["y_pred_proba"].values[:n]

            loss_b = (y_true - prob_b) ** 2
            loss_c = (y_true - prob_c) ** 2

            dm = diebold_mariano_test(loss_b, loss_c, h=h, alternative="less")

            rows.append({
                "experiment": exp_name,
                "horizon":    h,
                "model":      MODEL_LABELS[model_name],
                "p_value":    round(dm["p_value"], 4),
            })

    return rows


# Main

def main():
    config  = load_config()
    out_dir = PROJECT_ROOT / "outputs" / "experiments"
    out_dir.mkdir(parents=True, exist_ok=True)

    raw = load_all_raw(config)

    all_rows = []

    for exp_name, exp_params in EXPERIMENTS.items():
        print(f"\n{'=' * 60}")
        print(f"Experiment {exp_name}")
        print(f"  start={exp_params['start']}, end={exp_params['end']}, "
              f"rv_bund={exp_params['rv_bund']}, gcee_ext={exp_params['gcee_ext']}")

        try:
            df = build_dataset(exp_params, raw)

            # Summary stats for this experiment
            n_recession = int(df["downturn"].sum())
            print(f"  Dataset: {len(df)} rows, {n_recession} recession months "
                  f"({n_recession / len(df):.1%})")

            rows = run_experiment(exp_name, exp_params, df, config)
            all_rows.extend(rows)

        except Exception as e:
            import traceback
            print(f"  FAILED: {e}")
            traceback.print_exc()
            continue

    if not all_rows:
        print("\nNo results produced.")
        return

    results = pd.DataFrame(all_rows)

    csv_path = out_dir / "decomposition_results.csv"
    results.to_csv(csv_path, index=False)
    print(f"\nFull results saved to {csv_path}")


if __name__ == "__main__":
    main()
