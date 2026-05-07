"""
src/models.py
-------------
ML model training, evaluation, and interpretation.

Covers:
    - OLS regression (baseline)
    - Ridge and Lasso regression (regularised)
    - Random Forest (non-linear baseline)
    - Cross-validation utilities
    - SHAP value computation for interpretability
    - Model comparison and reporting

Usage:
    Import into 06_ml_models.ipynb
"""

import logging
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

from sklearn.linear_model import Ridge, Lasso, LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.model_selection import cross_val_score, KFold
from sklearn.metrics import (
    mean_squared_error, r2_score,
    classification_report, roc_auc_score,
    mean_absolute_error,
)
import statsmodels.api as sm
import shap

OUTPUTS_DIR = Path("outputs")

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s")
log = logging.getLogger(__name__)


# ── OLS (statsmodels — for inference, not just prediction) ────────────────────

def fit_ols(X_train: pd.DataFrame, y_train: pd.Series) -> sm.regression.linear_model.RegressionResultsWrapper:
    """
    Fit OLS regression using statsmodels.
    Use this when you want coefficient p-values and confidence intervals
    (i.e. for the regression analysis / inference notebook).

    Returns fitted model. Call .summary() on result for full output.
    """
    X_with_const = sm.add_constant(X_train)
    model = sm.OLS(y_train, X_with_const).fit()
    log.info(f"OLS R²: {model.rsquared:.4f}  |  Adj R²: {model.rsquared_adj:.4f}")
    return model


# ── Regularised regression ────────────────────────────────────────────────────

def fit_ridge(
    X_train, y_train,
    alpha: float = 1.0,
    cv_folds: int = 5,
) -> Ridge:
    """
    Fit Ridge regression with cross-validated evaluation.
    alpha: regularisation strength (higher = more shrinkage)
    """
    model = Ridge(alpha=alpha)
    cv_scores = cross_val_score(model, X_train, y_train, cv=cv_folds, scoring="r2")
    model.fit(X_train, y_train)
    log.info(f"Ridge (α={alpha}) CV R²: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
    return model


def fit_lasso(
    X_train, y_train,
    alpha: float = 0.1,
    cv_folds: int = 5,
) -> Lasso:
    """
    Fit Lasso regression with cross-validated evaluation.
    Lasso performs feature selection by shrinking some coefficients to zero.
    alpha: regularisation strength
    """
    model = Lasso(alpha=alpha, max_iter=10000)
    cv_scores = cross_val_score(model, X_train, y_train, cv=cv_folds, scoring="r2")
    model.fit(X_train, y_train)

    n_zero = (model.coef_ == 0).sum()
    log.info(f"Lasso (α={alpha}) CV R²: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
    log.info(f"  Features zeroed out: {n_zero} / {len(model.coef_)}")
    return model


def fit_random_forest(
    X_train, y_train,
    n_estimators: int = 200,
    max_depth: int = 10,
    cv_folds: int = 5,
) -> RandomForestRegressor:
    """
    Fit Random Forest regressor.
    Useful as a non-linear comparison to regularised regression.
    """
    model = RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=42,
        n_jobs=-1,
    )
    cv_scores = cross_val_score(model, X_train, y_train, cv=cv_folds, scoring="r2")
    model.fit(X_train, y_train)
    log.info(f"Random Forest CV R²: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
    return model


# ── Evaluation ────────────────────────────────────────────────────────────────

def evaluate_regression(model, X_test, y_test, model_name: str = "Model") -> dict:
    """
    Evaluate a regression model on the test set.
    Returns dict of metrics and prints a summary.
    """
    # Handle statsmodels vs sklearn
    if hasattr(model, "predict") and hasattr(model, "params"):
        # statsmodels OLS
        X_with_const = sm.add_constant(X_test)
        y_pred = model.predict(X_with_const)
    else:
        y_pred = model.predict(X_test)

    metrics = {
        "model":  model_name,
        "r2":     round(r2_score(y_test, y_pred), 4),
        "rmse":   round(np.sqrt(mean_squared_error(y_test, y_pred)), 2),
        "mae":    round(mean_absolute_error(y_test, y_pred), 2),
    }

    log.info(
        f"{model_name} — R²: {metrics['r2']}  "
        f"RMSE: {metrics['rmse']}  MAE: {metrics['mae']}"
    )
    return metrics


def compare_models(results: list[dict]) -> pd.DataFrame:
    """
    Given a list of metric dicts from evaluate_regression,
    return a sorted comparison DataFrame.
    """
    df = pd.DataFrame(results).sort_values("r2", ascending=False)
    return df


# ── SHAP interpretability ─────────────────────────────────────────────────────

def compute_shap_values(model, X_train: pd.DataFrame, X_test: pd.DataFrame):
    """
    Compute SHAP values for model interpretation.
    Works with both linear models (LinearExplainer) and tree models (TreeExplainer).

    Returns shap_values array and explainer object.
    """
    if isinstance(model, (Ridge, Lasso, LinearRegression)):
        explainer = shap.LinearExplainer(model, X_train)
    elif isinstance(model, (RandomForestRegressor, RandomForestClassifier)):
        explainer = shap.TreeExplainer(model)
    else:
        # Fallback: KernelExplainer (slower but model-agnostic)
        background = shap.kmeans(X_train, 50)
        explainer = shap.KernelExplainer(model.predict, background)

    shap_values = explainer.shap_values(X_test)
    log.info(f"SHAP values computed for {X_test.shape[0]} test samples")
    return shap_values, explainer


def plot_shap_summary(shap_values, X_test: pd.DataFrame, save_path: Path = None):
    """
    Plot SHAP summary (beeswarm) showing feature importance and direction.
    """
    shap.summary_plot(shap_values, X_test, show=False)
    if save_path:
        plt.savefig(save_path, bbox_inches="tight", dpi=150)
        log.info(f"SHAP summary plot saved to {save_path}")
    plt.show()


def get_shap_importance(shap_values, feature_names: list[str]) -> pd.DataFrame:
    """
    Return a DataFrame of mean absolute SHAP values per feature,
    sorted by importance. Useful for tables and bar charts.
    """
    importance = np.abs(shap_values).mean(axis=0)
    df = pd.DataFrame({
        "feature":    feature_names,
        "shap_importance": importance,
    }).sort_values("shap_importance", ascending=False).reset_index(drop=True)
    return df


# ── Lasso feature selection helper ───────────────────────────────────────────

def get_lasso_selected_features(model: Lasso, feature_names: list[str]) -> pd.DataFrame:
    """
    Return features not zeroed out by Lasso, with their coefficients.
    Useful for showing which features Lasso selected as predictive.
    """
    df = pd.DataFrame({
        "feature":     feature_names,
        "coefficient": model.coef_,
    })
    selected = df[df["coefficient"] != 0].sort_values("coefficient", key=abs, ascending=False)
    log.info(f"Lasso selected {len(selected)} / {len(df)} features")
    return selected.reset_index(drop=True)


# ── Cross-validation utility ──────────────────────────────────────────────────

def kfold_cv(
    model,
    X: pd.DataFrame,
    y: pd.Series,
    k: int = 5,
    scoring: str = "r2",
) -> dict:
    """
    Run k-fold cross validation. Returns mean, std, and all fold scores.
    """
    kf = KFold(n_splits=k, shuffle=True, random_state=42)
    scores = cross_val_score(model, X, y, cv=kf, scoring=scoring)
    result = {
        "k":      k,
        "scoring": scoring,
        "mean":   round(scores.mean(), 4),
        "std":    round(scores.std(), 4),
        "scores": scores.tolist(),
    }
    log.info(f"  {k}-fold CV {scoring}: {result['mean']} ± {result['std']}")
    return result
