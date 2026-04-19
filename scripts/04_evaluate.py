"""
Step 4: Evaluation pipeline.

Computes out-of-sample metrics, volatility effect deltas, and
Diebold-Mariano tests. Saves summary tables to outputs/tables/.
"""

import pandas as pd
import numpy as np
from sklearn.metrics import (
    roc_auc_score,
    brier_score_loss,
    precision_score,
    recall_score,
    f1_score,
)

from src.data.loader import load_config
from src.evaluation.metrics import diebold_mariano_test
from src.utils.helpers import PROJECT_ROOT


MODEL_LABELS = {
    "logit": "Logit",
    "elasticnet": "Elastic Net",
    "random_forest": "Random Forest",
    "gradient_boosting": "Gradient Boosting",
}


def evaluate_run(preds: pd.DataFrame) -> dict:
    """Compute metrics using per-window thresholds selected on training data."""
    y_true = preds["y_true"].values
    y_prob = preds["y_pred_proba"].values
    y_pred = preds["y_pred_class"].values

    return {
        "auc_roc": roc_auc_score(y_true, y_prob),
        "brier_score": brier_score_loss(y_true, y_prob),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1_score": f1_score(y_true, y_pred, zero_division=0),
    }


def main():
    config = load_config()
    results_dir = PROJECT_ROOT / config["output"]["models"]["results_dir"]
    tables_dir = PROJECT_ROOT / config["paths"]["tables"]
    tables_dir.mkdir(parents=True, exist_ok=True)

    models = [m for m in config["models"] if config["models"][m].get("enabled")]
    horizons = config["data"]["horizons"]
    feature_sets = ["benchmark", "challenger"]

    # 1. Metrics summary (all model and feature_set and horizon combinations)
    metrics_rows = []
    for h in horizons:
        for model in models:
            for fs in feature_sets:
                path = results_dir / f"{model}_{fs}_{h}m_predictions.parquet"
                preds = pd.read_parquet(path)
                m = evaluate_run(preds)
                metrics_rows.append({
                    "horizon": f"{h}m",
                    "model": MODEL_LABELS[model],
                    "features": "Panel A" if fs == "benchmark" else "Panel A+B",
                    "auc_roc": round(m["auc_roc"], 4),
                    "brier_score": round(m["brier_score"], 4),
                    "precision": round(m["precision"], 4),
                    "recall": round(m["recall"], 4),
                    "f1_score": round(m["f1_score"], 4),
                    "n_obs": len(preds),
                })

    metrics_df = pd.DataFrame(metrics_rows)
    metrics_df.to_csv(tables_dir / "metrics_summary.csv", index=False)

    # 2. Volatility effect (delta between challenger and benchmark)
    effect_rows = []
    for h in horizons:
        for model in models:
            b = pd.read_parquet(results_dir / f"{model}_benchmark_{h}m_predictions.parquet")
            c = pd.read_parquet(results_dir / f"{model}_challenger_{h}m_predictions.parquet")
            mb = evaluate_run(b)
            mc = evaluate_run(c)
            effect_rows.append({
                "horizon": f"{h}m",
                "model": MODEL_LABELS[model],
                "auc_benchmark": round(mb["auc_roc"], 4),
                "auc_challenger": round(mc["auc_roc"], 4),
                "delta_auc": round(mc["auc_roc"] - mb["auc_roc"], 4),
                "brier_benchmark": round(mb["brier_score"], 4),
                "brier_challenger": round(mc["brier_score"], 4),
                "delta_brier": round(mc["brier_score"] - mb["brier_score"], 4),
            })

    effect_df = pd.DataFrame(effect_rows)
    effect_df.to_csv(tables_dir / "volatility_effect.csv", index=False)

    # 3. Diebold-Mariano tests (benchmark vs challenger, squared loss)
    dm_rows = []
    for h in horizons:
        for model in models:
            b = pd.read_parquet(results_dir / f"{model}_benchmark_{h}m_predictions.parquet")
            c = pd.read_parquet(results_dir / f"{model}_challenger_{h}m_predictions.parquet")

            assert len(b) == len(c), (
                f"Benchmark and challenger have different observation counts for "
                f"{model} h={h}: {len(b)} vs {len(c)}"
            )

            loss_b = (b["y_true"].values - b["y_pred_proba"].values) ** 2
            loss_c = (c["y_true"].values - c["y_pred_proba"].values) ** 2

            dm = diebold_mariano_test(loss_b, loss_c, h=h, alternative="less")

            sig = ""
            if dm["p_value"] < 0.01:
                sig = "***"
            elif dm["p_value"] < 0.05:
                sig = "**"
            elif dm["p_value"] < 0.10:
                sig = "*"

            dm_rows.append({
                "horizon": f"{h}m",
                "model": MODEL_LABELS[model],
                "dm_statistic": round(dm["test_statistic"], 4),
                "p_value": round(dm["p_value"], 4),
                "mean_loss_diff": round(dm["mean_diff"], 6),
                "significance": sig,
            })

    dm_df = pd.DataFrame(dm_rows)
    dm_df.to_csv(tables_dir / "dm_tests.csv", index=False)

    # Print summary
    print("=" * 70)
    print("  OUT-OF-SAMPLE PERFORMANCE")
    print("=" * 70)
    print(metrics_df.to_string(index=False))

    print(f"\n{'=' * 70}")
    print("  VOLATILITY EFFECT (Challenger - Benchmark)")
    print("=" * 70)
    print(effect_df.to_string(index=False))

    print(f"\n{'=' * 70}")
    print("  DIEBOLD-MARIANO TESTS (H1: challenger < benchmark loss)")
    print("=" * 70)
    print(dm_df.to_string(index=False))

    print(f"\nSaved to {tables_dir}/")
    print("  - metrics_summary.csv")
    print("  - volatility_effect.csv")
    print("  - dm_tests.csv")


if __name__ == "__main__":
    main()
