# Datathon 2025 - Team ForecastForce

End-to-end machine learning pipeline for predicting average daily transaction amount (`Avg_Trans_Amount`) — the target metric of the Datathon 2025 competition.

---

## Problem Statement

Given customer financial and behavioral data (balance history, product usage, demographics), predict the average daily transaction amount for each customer. Evaluation metric: **RMSE**.

---

## Project Structure

```
Datathon/
├── configs/                  # YAML configuration files
│   ├── base.yaml             # Main pipeline config (paths, columns, CV, models)
│   ├── feature_engineering.yaml
│   ├── model_lgbm.yaml
│   ├── model_xgboost.yaml
│   ├── model_catboost.yaml
│   ├── model_hist_gbdt.yaml
│   └── model_gbdt.yaml
├── data/
│   ├── raw/                  # Original competition data (train.csv, test.csv)
│   ├── processed/            # Cleaned data (Parquet format)
│   └── features/             # Engineered features (Parquet format)
├── outputs/
│   ├── models/               # Saved model artifacts
│   ├── predictions/          # Out-of-fold and test predictions
│   ├── submissions/          # Final submission files
│   └── reports/              # Evaluation reports
├── scripts/                  # Pipeline entry-point scripts
│   ├── run_full_pipeline.py  # Run all stages end-to-end
│   ├── prepare_data.py       # Split raw data into train/test
│   ├── run_cleaning.py       # Data cleaning stage
│   ├── run_features.py       # Feature engineering stage
│   ├── run_training.py       # Model training stage
│   ├── run_evaluate.py       # Evaluation and reporting
│   └── quick_evaluate.py     # Quick CV score check
├── src/
│   ├── data/                 # Data loading, cleaning, validation
│   │   ├── loader.py
│   │   ├── cleaner.py
│   │   ├── validator.py
│   │   └── pipeline.py
│   ├── features/             # Feature engineering modules
│   │   ├── basic.py          # Ratio features, binning, log transforms
│   │   ├── categorical.py    # Frequency & target encoding
│   │   ├── aggregation.py    # Aggregation features
│   │   ├── financial_features.py  # Wealth, behavior, risk features
│   │   └── pipeline.py       # Feature pipeline orchestrator
│   ├── models/               # Model wrappers and trainer
│   │   ├── trainer.py        # K-Fold CV training loop
│   │   ├── lgbm.py
│   │   ├── xgboost.py
│   │   ├── catboost.py
│   │   ├── hist_gbdt.py
│   │   └── sklearn_models.py
│   └── evaluation/           # Metrics and reporting
├── notebooks/                # Exploratory notebooks
├── requirements.txt
├── Dockerfile
└── README.md
```

---

## Pipeline Stages

```
raw/train.csv
raw/test.csv
      |
      v
[1] Data Cleaning         scripts/run_cleaning.py
    - Drop redundant Max_*_Balance columns (corr > 0.97)
    - Smart negative balance handling (overdraft kept as signal)
    - Gentle outlier clipping (P1/P99)
    - Remove duplicates, constant columns
      |
      v
data/processed/train_clean.parquet
data/processed/test_clean.parquet
      |
      v
[2] Feature Engineering   scripts/run_features.py
    - BasicTransformer: ratio features, binning (no log transform)
    - CategoricalEncoder: frequency encoding, 5-fold target encoding
    - FinancialFeatureEngineer:
        Wealth: Total_Assets, Total_Debt, Net_Worth, Debt_to_Asset_Ratio
        Behavior: Activity_Diversity, Is_Active_User
        Product: Total_Products, Has_Savings, Has_Loan, Has_CreditCard
        Risk: Has_Overdraft, Low_Balance_Warning
        Interactions: Wealth_x_Frequency, Tenure_x_Wealth, Overdraft_x_Frequency
      |
      v
data/features/train_features.parquet  (~90 columns)
data/features/test_features.parquet
      |
      v
[3] Model Training        scripts/run_training.py
    - Stratified K-Fold (5 folds) by target quintiles (tail-aware)
    - Models: LightGBM, XGBoost, CatBoost, HistGradientBoosting, GBDT
    - Quantile RMSE monitoring per fold (bottom 20%, middle 60%, top 20%)
    - Optuna hyperparameter tuning (optional)
      |
      v
outputs/models/           (5 fold models per algorithm)
outputs/predictions/      (OOF predictions)
      |
      v
[4] Final Prediction
    - Ensemble average across folds
    - outputs/submissions/submission.csv
```

---

## Quick Start

**1. Install dependencies**

```bash
pip install -r requirements.txt
```

**2. Place raw data**

```
data/raw/train.csv
data/raw/test.csv
data/raw/sample_submission.csv
```

**3. Run full pipeline**

```bash
python scripts/run_full_pipeline.py
```

Or run each stage individually:

```bash
python scripts/run_cleaning.py
python scripts/run_features.py
python scripts/run_training.py
```

**4. Evaluate**

```bash
python scripts/run_evaluate.py
```

---

## Configuration

All pipeline behavior is controlled via `configs/base.yaml`:

| Key | Description |
|-----|-------------|
| `columns.target_col` | Target variable (`Avg_Trans_Amount`) |
| `task.type` | `regression` |
| `task.metric` | `rmse` |
| `feature_engineering.basic.log_transform` | `false` (target is symmetric, skew ~0.13) |
| `feature_engineering.financial.create_interactions` | `true` |
| `cv.n_splits` | `5` |
| `cv.stratify_bins` | `5` (quintile-based stratified folds) |
| `cv.monitor_quantiles` | `true` |
| `models` | List of model configs to train |

Model-specific hyperparameters are in `configs/model_*.yaml`.

---

## Key Design Decisions

- **No log transform on target**: EDA shows `Avg_Trans_Amount` is near-symmetric (skew ~0.13); log transform hurts performance.
- **Stratified K-Fold by quantiles**: Ensures each fold has balanced representation across low, mid, and high spenders, preventing validation score bias.
- **Wealth composites over raw balances**: Replaces highly correlated raw balance columns (r > 0.97) with interpretable composite features.
- **Has_Overdraft as critical signal**: Customers with overdraft history show ~60% lower mean transaction amount.
- **Docker-ready**: `Dockerfile` available for reproducible submission environment.

---

## Dependencies

| Library | Version |
|---------|---------|
| pandas | 2.2.2 |
| numpy | 1.26.4 |
| scikit-learn | 1.5.1 |
| lightgbm | 4.5.0 |
| xgboost | 2.1.1 |
| catboost | 1.2.7 |
| optuna | 3.6.1 |
| shap | 0.45.0 |
| pyarrow | 17.0.0 |

---

## Team

**ForecastForce** — Datathon 2025
