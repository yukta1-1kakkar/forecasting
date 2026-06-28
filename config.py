"""Configuration for the pharmaceutical model selection engine."""

from __future__ import annotations

DATA_PATH = "data/Internal-INI review - Units trending - Final - Rolled up - average of top3.csv"
OUTPUT_DIR = "outputs"

DATE_COLUMN = "year_month"
GEO_COLUMN = "geo"
BRAND_COLUMN = "brand"
ACTUAL_COLUMN = "actual_units"
MODEL_COLUMN = "model"
ACTUAL_MODEL_VALUE = "Actual"

MIN_HISTORY_MONTHS = 24
TEST_PERIODS = 6
SEASON_LENGTH = 12
MAX_PERCENT_METRIC = 100.0

COMPOSITE_WEIGHTS = {
    "MAPE": 0.40,
    "nRMSE": 0.25,
    "Bias %": 0.20,
    "Stability": 0.15,
}

OUTPUT_FILES = {
    "metrics": "model_metrics.csv",
    "rankings": "model_rankings.csv",
    "winners": "winning_models.csv",
    "overall": "overall_model_ranking.csv",
}
