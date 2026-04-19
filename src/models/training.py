"""
Training module.

Implements expanding-window cross-validation with periodic refitting
and hyperparameter tuning via average Brier score.
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import make_scorer, brier_score_loss, roc_curve


def expanding_window_cv(
    X: pd.DataFrame,
    y: pd.Series,
    estimator: BaseEstimator,
    param_grid: dict,
    initial_train_size: int,
    refit_every: int,
    n_splits: int = 5,
    scoring: str = "brier_score",
) -> dict:
    """
    Expanding-window cross-validation with hyperparameter tuning.

    For each window split:
    1. Train on expanding window [0, t]
    2. Tune hyperparameters using TimeSeriesSplit within training window
    3. Predict on [t+1, t+refit_every]
    4. Repeat until end of data

    Returns
    Dict with:
        - predictions: DataFrame with [index, y_true, y_pred_proba, y_pred_class, train_end, threshold]
        - best_params: list of best hyperparameters per window
        - cv_scores: list of best CV scores per window
    """
    n_obs = len(X)

    # Prepare output storage
    all_predictions = []
    all_best_params = []
    all_cv_scores = []

    # Create pipeline: scaler + estimator
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('estimator', estimator)
    ])

    # Prefix param_grid keys with 'estimator__'
    prefixed_param_grid = {f'estimator__{k}': v for k, v in param_grid.items()}


    # Setup scoring
    if scoring == "brier_score":
        # Lower is better for Brier, so negate for maximization
        # response_method tells sklearn to use predict_proba
        scorer = make_scorer(brier_score_loss, greater_is_better=False, response_method='predict_proba')
    elif scoring == "roc_auc":
        scorer = "roc_auc"
    else:
        raise ValueError(f"Unknown scoring: {scoring}")

    # Expanding window loop
    train_end = initial_train_size

    while train_end < n_obs:
        # Define test window
        test_start = train_end
        test_end = min(train_end + refit_every, n_obs)

        # Training and test sets
        X_train = X.iloc[:train_end]
        y_train = y.iloc[:train_end]
        X_test = X.iloc[test_start:test_end]
        y_test = y.iloc[test_start:test_end]

        # Skip if test set is empty
        if len(X_test) == 0:
            break

        # Skip if training set has only one class (can't fit a classifier)
        if len(np.unique(y_train)) < 2:
            train_end = test_end
            continue

        fit_params = {}

        # Check if inner CV folds will have both classes in the training portion
        tscv = TimeSeriesSplit(n_splits=n_splits)
        folds_valid = True
        for fold_train_idx, _ in tscv.split(X_train):
            if len(np.unique(y_train.iloc[fold_train_idx])) < 2:
                folds_valid = False
                break

        if folds_valid:
            # Full hyperparameter tuning with TimeSeriesSplit
            tscv = TimeSeriesSplit(n_splits=n_splits)
            grid_search = GridSearchCV(
                estimator=pipeline,
                param_grid=prefixed_param_grid,
                cv=tscv,
                scoring=scorer,
                n_jobs=-1,
                verbose=0
            )
            grid_search.fit(X_train, y_train, **fit_params)

            best_params = grid_search.best_params_
            best_score = grid_search.best_score_
            best_pipeline = grid_search.best_estimator_
        else:
            # Not enough class diversity for inner CV — use default params and fit directly
            default_params = {k: v[0] for k, v in prefixed_param_grid.items()}
            best_pipeline = clone(pipeline).set_params(**default_params)
            best_pipeline.fit(X_train, y_train, **fit_params)

            best_params = default_params
            best_score = np.nan

        # Store best params and CV score
        all_best_params.append(best_params)
        all_cv_scores.append(best_score)

        # Compute optimal threshold on training data (Youden's J)
        y_train_proba = best_pipeline.predict_proba(X_train)[:, 1]
        fpr, tpr, thresholds = roc_curve(y_train, y_train_proba)
        j_scores = tpr - fpr
        optimal_threshold = float(np.clip(thresholds[np.argmax(j_scores)], 0.0, 1.0))

        # Predict on test set
        y_pred_proba = best_pipeline.predict_proba(X_test)[:, 1]
        y_pred_class = (y_pred_proba >= optimal_threshold).astype(int)

        # Store predictions
        for i, idx in enumerate(X_test.index):
            all_predictions.append({
                'index': idx,
                'y_true': y_test.iloc[i],
                'y_pred_proba': y_pred_proba[i],
                'y_pred_class': y_pred_class[i],
                'train_end': train_end,
                'threshold': optimal_threshold,
            })

        # Move to next window
        train_end = test_end

    # Compile results
    predictions_df = pd.DataFrame(all_predictions)

    return {
        'predictions': predictions_df,
        'best_params': all_best_params,
        'cv_scores': all_cv_scores
    }


def _build_linear_estimator(model_name: str) -> LogisticRegression:
    """Return a fresh LogisticRegression estimator for coefficient extraction."""
    if model_name == "logit":
        return LogisticRegression(max_iter=1000, random_state=42)
    elif model_name == "elasticnet":
        return LogisticRegression(solver="saga", max_iter=5000, random_state=42)
    else:
        raise ValueError(f"Unsupported model for coefficient extraction: {model_name}")


def extract_coefficients(
    model_name: str,
    config: dict,
    dataset: pd.DataFrame,
    results_dir,
) -> None:
    """
    Extract and save linear model coefficients across expanding windows.

    Refits the pipeline at each window using the best hyperparameters
    from the tuning parquets produced by expanding_window_cv, then saves
    one parquet per (model, feature_set, horizon) with one row per window.

    Coefficients are on the standardized scale (StandardScaler inside
    pipeline), so magnitudes are directly comparable across features.
    """
    feature_groups = config["features"]
    ew_cfg = config["training"]["expanding_window"]
    initial_train_size = ew_cfg["initial_train_size"]
    refit_every = ew_cfg["refit_every"]

    benchmark_features = feature_groups["benchmark"]
    volatility_features = feature_groups["volatility"]
    feature_sets = {
        "benchmark": benchmark_features,
        "challenger": benchmark_features + volatility_features,
    }
    horizons = config["data"]["horizons"]
    base_estimator = _build_linear_estimator(model_name)

    for horizon in horizons:
        target_col = f"y_{horizon}m"
        all_features = feature_sets["challenger"]
        data = dataset.dropna(subset=[target_col] + all_features).copy()
        data = data.reset_index(drop=True)

        for fs_name, feature_cols in feature_sets.items():
            run_id = f"{model_name}_{fs_name}_{horizon}m"
            print(f"  Extracting: {run_id}")

            tuning = pd.read_parquet(results_dir / f"{run_id}_tuning.parquet")
            param_cols = [c for c in tuning.columns if c.startswith("estimator__")]

            X = data[feature_cols].values
            y = data[target_col].values
            n_obs = len(X)

            coef_records = []
            train_end = initial_train_size
            tuning_idx = 0

            while train_end < n_obs:
                test_end = min(train_end + refit_every, n_obs)
                X_train = X[:train_end]
                y_train = y[:train_end]

                if len(np.unique(y_train)) < 2:
                    train_end = test_end
                    continue  # tuning_idx NOT incremented (no row in tuning)

                params = {}
                if tuning_idx < len(tuning):
                    row = tuning.iloc[tuning_idx]
                    params = {
                        col: row[col]
                        for col in param_cols
                        if pd.notna(row[col])
                    }

                pipe = Pipeline([
                    ("scaler", StandardScaler()),
                    ("estimator", clone(base_estimator)),
                ])
                if params:
                    pipe.set_params(**params)
                pipe.fit(X_train, y_train)

                coef = pipe.named_steps["estimator"].coef_[0]
                record = {"window": tuning_idx, "train_end": train_end}
                for j, feat in enumerate(feature_cols):
                    record[feat] = coef[j]
                coef_records.append(record)

                tuning_idx += 1
                train_end = test_end

            coef_df = pd.DataFrame(coef_records)
            out_path = results_dir / f"{run_id}_coefficients.parquet"
            coef_df.to_parquet(out_path, index=False)
            print(f"    Saved {len(coef_df)} windows → {out_path.name}")
