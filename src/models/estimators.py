"""
Model definitions module.

Provides factory functions that return configured scikit-learn estimators
and their hyperparameter grids for tuning.
"""

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier


def get_model_and_params(model_name: str, config: dict) -> tuple:
    """
    Return (estimator, param_grid) for a given model name.
    """
    model_cfg = config["models"][model_name]
    
    if model_name == "logit":
        estimator = LogisticRegression(
            max_iter=1000,
            random_state=42
        )
        param_grid = {
            "C": model_cfg["hyperparameters"]["C"]
        }

    elif model_name == "elasticnet":

        estimator = LogisticRegression(
            solver="saga",
            max_iter=5000,
            random_state=42
        )
        param_grid = {
            "C": model_cfg["hyperparameters"]["C"],
            "l1_ratio": model_cfg["hyperparameters"]["l1_ratio"]
        }
    
    elif model_name == "random_forest":
        estimator = RandomForestClassifier(
            random_state=42
        )
        param_grid = {
            "n_estimators": model_cfg["hyperparameters"]["n_estimators"],
            "max_depth": model_cfg["hyperparameters"]["max_depth"],
            "min_samples_leaf": model_cfg["hyperparameters"]["min_samples_leaf"]
        }
    
    elif model_name == "gradient_boosting":
        estimator = GradientBoostingClassifier(random_state=42)
        param_grid = {
            "n_estimators": model_cfg["hyperparameters"]["n_estimators"],
            "max_depth": model_cfg["hyperparameters"]["max_depth"],
            "learning_rate": model_cfg["hyperparameters"]["learning_rate"],
            "subsample": model_cfg["hyperparameters"]["subsample"]
        }
    
    else:
        raise ValueError(f"Unknown model: {model_name}")
    
    return estimator, param_grid
