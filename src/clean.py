"""
src/clean.py
------------
Data cleaning and preprocessing pipeline.

Responsibilities:
    - Load raw parquet files from data/raw/
    - Validate schema and handle missing values
    - Standardise opening names and ECO codes
    - Derive Elo band labels for subgroup analysis
    - Save cleaned data to data/processed/

Usage:
    python src/clean.py
    Or import into 02_cleaning_eda.ipynb
"""

import logging
import pandas as pd
import numpy as np
from pathlib import Path

# ── Config ────────────────────────────────────────────────────────────────────

RAW_DIR       = Path("data/raw")
PROCESSED_DIR = Path("data/processed")
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s")
log = logging.getLogger(__name__)

# Elo band definitions — adjust boundaries as analysis requires
ELO_BANDS = [
    (400,  600,  "400–600"),
    (600,  800,  "600–800"),
    (800,  1000, "800–1000"),
    (1000, 1200, "1000–1200"),
    (1200, 1400, "1200–1400"),
    (1400, 1600, "1400–1600"),
    (1600, 1800, "1600–1800"),
]

# ECO family labels (first letter of ECO code)
ECO_FAMILIES = {
    "A": "Flank / Irregular Openings",
    "B": "Semi-Open Games (not French)",
    "C": "Open Games & French Defence",
    "D": "Closed & Semi-Closed Games",
    "E": "Indian Defences",
}


# ── Loaders ───────────────────────────────────────────────────────────────────

def load_games(path: Path = RAW_DIR / "games_raw.parquet") -> pd.DataFrame:
    """Load raw games parquet file."""
    df = pd.read_parquet(path)
    log.info(f"Loaded {len(df):,} raw games from {path}")
    return df


def load_profiles(path: Path = RAW_DIR / "player_profiles_raw.parquet") -> pd.DataFrame:
    """Load raw player profiles parquet file."""
    df = pd.read_parquet(path)
    log.info(f"Loaded {len(df):,} raw player profiles from {path}")
    return df


# ── Games cleaning ────────────────────────────────────────────────────────────

def clean_games(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean and validate the games DataFrame.

    Steps:
        - Drop rows missing critical fields
        - Parse dates
        - Standardise result column
        - Derive Elo band for each player
        - Flag incomplete games
        - Add ECO family label

    Returns cleaned DataFrame.
    """
    log.info("Cleaning games DataFrame...")
    original_len = len(df)

    # Drop rows missing critical fields
    required = ["username", "opening", "eco", "result", "white_elo", "black_elo"]
    df = df.dropna(subset=required)
    log.info(f"  Dropped {original_len - len(df):,} rows with missing critical fields")

    # Parse date
    df["date"] = pd.to_datetime(df["date"], errors="coerce")

    # Parse end_time to datetime if not already
    if "end_time" in df.columns and not pd.api.types.is_datetime64_any_dtype(df["end_time"]):
        df["end_datetime"] = pd.to_datetime(df["end_time"], unit="s", utc=True)
    
    # Standardise result
    df["result"] = df["result"].str.strip()
    valid_results = {"1-0", "0-1", "1/2-1/2"}
    df = df[df["result"].isin(valid_results)]

    # Add ECO family
    df["eco_family"] = df["eco"].str[0].map(ECO_FAMILIES).fillna("Unknown")

    # Elo sanity check — drop clearly erroneous values
    df = df[(df["white_elo"] >= 100) & (df["white_elo"] <= 3500)]
    df = df[(df["black_elo"] >= 100) & (df["black_elo"] <= 3500)]

    # Truncate very long opening names for readability
    df["opening_short"] = df["opening"].str.split(":").str[0].str.strip()

    log.info(f"  Games after cleaning: {len(df):,}")
    return df.reset_index(drop=True)


# ── Player profiles cleaning ──────────────────────────────────────────────────

def clean_profiles(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean and enrich player profiles DataFrame.

    Steps:
        - Drop players with insufficient data
        - Add Elo band labels
        - Add improvement category
        - Normalise features for ML

    Returns cleaned DataFrame.
    """
    log.info("Cleaning player profiles DataFrame...")
    original_len = len(df)

    # Drop players missing key analytical fields
    required = ["username", "start_rating", "end_rating", "elo_change",
                "total_games", "opening_consistency_pct", "top_opening"]
    df = df.dropna(subset=required)
    log.info(f"  Dropped {original_len - len(df):,} profiles with missing fields")

    # Add Elo band based on starting rating
    df["elo_band"] = df["start_rating"].apply(_assign_elo_band)
    df = df[df["elo_band"] != "Out of range"]

    # Improvement categories (useful for classification tasks)
    df["improved"] = (df["elo_change"] > 0).astype(int)
    df["improvement_category"] = pd.cut(
        df["elo_change"],
        bins=[-np.inf, -100, -25, 25, 100, np.inf],
        labels=["Large decline", "Slight decline", "Stable", "Slight gain", "Large gain"]
    )

    # Clip extreme outliers in games_per_day
    upper = df["games_per_day"].quantile(0.99)
    df["games_per_day"] = df["games_per_day"].clip(upper=upper)

    # Clip extreme outliers in days_active
    df["days_active"] = df["days_active"].clip(lower=1)

    # Log-transform skewed features (useful for regression/ML later)
    df["log_total_games"]   = np.log1p(df["total_games"])
    df["log_days_active"]   = np.log1p(df["days_active"])
    df["log_games_per_day"] = np.log1p(df["games_per_day"])

    log.info(f"  Profiles after cleaning: {len(df):,}")
    return df.reset_index(drop=True)


def _assign_elo_band(rating: float) -> str:
    """Assign a human-readable Elo band label to a rating value."""
    for low, high, label in ELO_BANDS:
        if low <= rating < high:
            return label
    return "Out of range"


# ── Opening standardisation ───────────────────────────────────────────────────

def get_top_openings(games_df: pd.DataFrame, n: int = 30) -> pd.DataFrame:
    """
    Return the top N most frequently played openings across all games,
    with win/draw/loss rates and game counts.
    Useful for filtering to statistically meaningful openings.
    """
    opening_stats = (
        games_df
        .groupby("opening")
        .agg(
            total_games=("result", "count"),
            white_wins=("result", lambda x: (x == "1-0").sum()),
            black_wins=("result", lambda x: (x == "0-1").sum()),
            draws=("result", lambda x: (x == "1/2-1/2").sum()),
        )
        .assign(
            white_win_rate=lambda d: d["white_wins"] / d["total_games"],
            black_win_rate=lambda d: d["black_wins"] / d["total_games"],
            draw_rate=lambda d: d["draws"] / d["total_games"],
        )
        .sort_values("total_games", ascending=False)
        .head(n)
        .reset_index()
    )
    return opening_stats


# ── Save processed data ───────────────────────────────────────────────────────

def save_processed(df: pd.DataFrame, filename: str):
    """Save a cleaned DataFrame to data/processed/ as parquet."""
    path = PROCESSED_DIR / filename
    df.to_parquet(path, index=False)
    log.info(f"Saved {len(df):,} rows to {path}")


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # Load
    games_raw    = load_games()
    profiles_raw = load_profiles()

    # Clean
    games_clean    = clean_games(games_raw)
    profiles_clean = clean_profiles(profiles_raw)

    # Opening summary table
    top_openings = get_top_openings(games_clean, n=50)

    # Save
    save_processed(games_clean,    "games_clean.parquet")
    save_processed(profiles_clean, "player_profiles_clean.parquet")
    save_processed(top_openings,   "top_openings_summary.parquet")

    log.info("Cleaning pipeline complete.")
