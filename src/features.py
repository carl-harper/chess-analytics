"""
src/features.py
---------------
Feature engineering for regression and ML models.

Responsibilities:
    - Encode categorical opening variables
    - Create interaction and derived features
    - Prepare train/test splits
    - Scale numerical features

Usage:
    python src/features.py
    Or import into 05_regression_analysis.ipynb and 06_ml_models.ipynb
"""

import logging
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder

PROCESSED_DIR = Path("data/processed")

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s")
log = logging.getLogger(__name__)


# ── Feature definitions ───────────────────────────────────────────────────────

# Numerical features for regression / ML
NUMERIC_FEATURES = [
    "start_rating",
    "total_games",
    "games_per_day",
    "days_active",
    "avg_session_size",
    "opening_consistency_pct",
    "n_distinct_openings",
    "win_rate",
    "draw_rate",
    "avg_opponent_elo",
    "avg_game_length",
    "log_total_games",
    "log_days_active",
    "log_games_per_day",
]

# Categorical features to encode
CATEGORICAL_FEATURES = [
    "top_eco_family",
    "elo_band",
]

# Target variable
TARGET = "elo_change"
TARGET_BINARY = "improved"  # for classification tasks


# ── Feature engineering ───────────────────────────────────────────────────────

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create additional derived features from cleaned player profiles.

    New features:
        - consistency_x_volume: interaction between consistency and game volume
        - rating_vs_opponents: average rating gap vs opponents (proxy for challenge level)
        - opening_focus_score: composite of consistency and low diversity
        - elo_band_numeric: ordinal encoding of elo band for tree models

    Returns enriched DataFrame.
    """
    df = df.copy()

    # Interaction: consistency × volume (high consistency AND high volume)
    df["consistency_x_volume"] = (
        df["opening_consistency_pct"] * df["log_total_games"]
    )

    # Rating gap vs opponents
    df["avg_rating_gap"] = df["avg_opponent_elo"] - df["start_rating"]

    # Opening focus score (high = focused on one opening)
    # Combines high consistency with low diversity
    df["opening_focus_score"] = (
        df["opening_consistency_pct"] / (df["n_distinct_openings"] + 1)
    )

    # Ordinal elo band
    band_order = {
        "400–600": 1, "600–800": 2, "800–1000": 3,
        "1000–1200": 4, "1200–1400": 5, "1400–1600": 6, "1600–1800": 7
    }
    df["elo_band_numeric"] = df["elo_band"].map(band_order)

    log.info(f"Feature engineering complete. Shape: {df.shape}")
    return df


def encode_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    """
    One-hot encode categorical features for linear models.
    Returns DataFrame with encoded columns appended.
    """
    df = df.copy()
    for col in CATEGORICAL_FEATURES:
        if col in df.columns:
            dummies = pd.get_dummies(df[col], prefix=col, drop_first=True)
            df = pd.concat([df, dummies], axis=1)
    return df


def get_feature_matrix(
    df: pd.DataFrame,
    extra_features: list[str] = None,
    encode_cats: bool = True,
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """
    Prepare X (feature matrix), y_continuous (elo_change), y_binary (improved).

    Args:
        df:             cleaned + engineered player profiles
        extra_features: any additional feature columns to include
        encode_cats:    whether to one-hot encode categorical features

    Returns:
        X, y_continuous, y_binary
    """
    if encode_cats:
        df = encode_categoricals(df)

    feature_cols = NUMERIC_FEATURES.copy()

    # Add one-hot encoded columns
    if encode_cats:
        for col in CATEGORICAL_FEATURES:
            ohe_cols = [c for c in df.columns if c.startswith(f"{col}_")]
            feature_cols.extend(ohe_cols)

    if extra_features:
        feature_cols.extend(extra_features)

    # Add engineered features if present
    engineered = ["consistency_x_volume", "avg_rating_gap",
                  "opening_focus_score", "elo_band_numeric"]
    for feat in engineered:
        if feat in df.columns and feat not in feature_cols:
            feature_cols.append(feat)

    # Keep only columns that exist
    feature_cols = [c for c in feature_cols if c in df.columns]

    X = df[feature_cols].copy()
    y_cont   = df[TARGET]
    y_binary = df[TARGET_BINARY]

    log.info(f"Feature matrix: {X.shape[0]} players × {X.shape[1]} features")
    return X, y_cont, y_binary


def train_test_split_players(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple:
    """
    Stratified train/test split on Elo change direction (improved vs not).
    Returns X_train, X_test, y_train, y_test.
    """
    # Stratify on direction of change
    stratify = (y > 0).astype(int)
    return train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify,
    )


def scale_features(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, StandardScaler]:
    """
    Fit StandardScaler on training data, transform both sets.
    Returns scaled X_train, X_test, and the fitted scaler.
    """
    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train),
        columns=X_train.columns,
        index=X_train.index,
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test),
        columns=X_test.columns,
        index=X_test.index,
    )
    return X_train_scaled, X_test_scaled, scaler


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    profiles = pd.read_parquet(PROCESSED_DIR / "player_profiles_clean.parquet")
    profiles = engineer_features(profiles)

    X, y_cont, y_binary = get_feature_matrix(profiles)
    X_train, X_test, y_train, y_test = train_test_split_players(X, y_cont)
    X_train_s, X_test_s, scaler = scale_features(X_train, X_test)

    log.info(f"Train set: {X_train.shape}, Test set: {X_test.shape}")

    # Save engineered profiles
    profiles.to_parquet(PROCESSED_DIR / "player_profiles_engineered.parquet", index=False)
    log.info("Saved engineered profiles.")
