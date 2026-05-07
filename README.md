# Chess Analytics — Opening Strategy & Elo Improvement

**An end-to-end data science project using the Chess.com Public API**

> *Which opening strategies and playing behaviours are most associated with Elo improvement among recreational players (400–1800 rapid)?*

---

## Project Overview

This project collects and analyses rapid chess game data from Chess.com's public API to explore the relationship between player behaviour — opening consistency, session frequency, playing duration — and Elo rating improvement over time.

The unit of analysis is the **player**, not the game. By building longitudinal behavioural profiles for hundreds of thousands of amateur players, we move beyond simple win-rate analysis to ask a more meaningful question: *what habits make you improve?*

---

## Repository Structure

```
chess-analytics/
│
├── notebooks/
│   ├── 01_data_collection.ipynb       # API pipeline, seeding, filtering
│   ├── 02_cleaning_eda.ipynb          # Data cleaning, EDA, correlation analysis
│   ├── 03_descriptive_stats.ipynb     # Opening stats by Elo band
│   ├── 04_hypothesis_testing.ipynb    # t-tests, ANOVA, chi-square
│   ├── 05_regression_analysis.ipynb   # OLS, Ridge, subgroup regressions
│   └── 06_ml_models.ipynb             # Lasso, Random Forest, SHAP values
│
├── src/
│   ├── collect.py      # Chess.com API collection pipeline
│   ├── clean.py        # Data cleaning and preprocessing
│   ├── features.py     # Feature engineering and train/test split
│   └── models.py       # ML model training, evaluation, SHAP
│
├── data/
│   ├── raw/            # Parquet files from API (not committed — too large)
│   └── processed/      # Cleaned and engineered data (not committed)
│
├── outputs/
│   ├── figures/        # All saved plots
│   └── tables/         # Summary tables and model results
│
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Data

**Source:** [Chess.com Published Data API](https://www.chess.com/news/view/published-data-api) — free, public, no authentication required.

**Collection strategy:**
- Seed usernames from country-level endpoints (US, DE, GB, FR, IN, BR, RU)
- Filter to players with rapid rating 400–1800
- Pull last 6 months of rapid game archives per player
- Minimum 20 games required per player (Elo signal otherwise too noisy)

**Scale:** ~200,000+ players, ~5M+ games (varies by run)

**Key tables:**

| Table | Rows | Description |
|-------|------|-------------|
| `games_clean.parquet` | ~5M | One row per game |
| `player_profiles_clean.parquet` | ~200K | One row per player |
| `top_openings_summary.parquet` | 50 | Opening-level win rates |

---

## Key Features (Player-Level)

| Feature | Description |
|---------|-------------|
| `elo_change` | Rating change from first to last game in window *(outcome)* |
| `opening_consistency_pct` | % of games using the player's most common opening |
| `n_distinct_openings` | Number of distinct openings played |
| `games_per_day` | Average games played per calendar day |
| `avg_session_size` | Average games per active day |
| `days_active` | Days between first and last game |
| `top_opening` | Most frequently played opening |
| `top_eco_family` | ECO family (A–E) of top opening |
| `win_rate` | Overall win rate in observation window |

---

## Methods

### Descriptive Statistics (Notebook 03)
- Opening popularity and win rates by Elo band
- Opening consistency trends across skill levels
- Activity and session patterns

### Hypothesis Testing (Notebook 04)
- Welch's t-test: focused vs diverse opening usage
- One-way ANOVA: Elo improvement across rating bands
- Chi-square: opening choice and improvement association
- Pearson correlation: play volume and improvement

### Regression Analysis (Notebook 05)
- OLS regression (statsmodels) — coefficients, p-values, confidence intervals
- Ridge regression — regularised comparison
- Subgroup OLS regressions by Elo band

### Machine Learning (Notebook 06)
- LassoCV — automatic feature selection
- Random Forest — non-linear benchmark
- SHAP values — feature-level interpretability
- Logistic regression + ROC-AUC — binary classification (improved/not)

---

## Selected Findings

*(To be updated after full data collection and analysis)*

---

## Setup & Reproduction

```bash
# Clone
git clone https://github.com/YOUR_USERNAME/chess-analytics.git
cd chess-analytics

# Install dependencies
pip install -r requirements.txt

# Run collection (takes several hours for full dataset)
python src/collect.py

# Or step through notebooks sequentially
jupyter notebook notebooks/01_data_collection.ipynb
```

> **Note:** Raw and processed data files are not committed to this repo due to size.  
> Run `src/collect.py` or `01_data_collection.ipynb` to reproduce the dataset.

---

## Skills Demonstrated

| Area | Skills |
|------|--------|
| **Data Engineering** | REST API consumption, rate limiting, incremental parquet storage, PGN parsing |
| **Data Wrangling** | pandas, missing value handling, outlier detection, feature derivation |
| **Statistics** | Descriptive stats, hypothesis testing (t-test, ANOVA, chi-square), correlation |
| **Regression** | OLS inference, Ridge/Lasso regularisation, subgroup analysis |
| **Machine Learning** | Supervised learning, cross-validation, feature selection, SHAP interpretability |
| **Visualisation** | matplotlib, seaborn, plotly |
| **Software Practice** | Modular src/ structure, docstrings, logging, reproducible notebooks |

---

## Author

**Carl Harper**  
MSc Data Science for Public Policy — Hertie School, Berlin  
[GitHub](https://github.com/YOUR_USERNAME) · [LinkedIn](https://linkedin.com/in/YOUR_PROFILE)

---

## License

MIT License — see [LICENSE](LICENSE)
