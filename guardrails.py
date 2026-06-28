"""Guardrails for model evaluation inputs and outputs."""

from __future__ import annotations

from datetime import date
from typing import Sequence

import numpy as np

import config


def validate_series(geo: str, brand: str, dates: Sequence[date], actuals: Sequence[float]) -> None:
    if len(actuals) < config.MIN_HISTORY_MONTHS:
        raise ValueError(f"{geo} x {brand} does not meet minimum history.")
    if len(dates) != len(actuals):
        raise ValueError(f"{geo} x {brand} has mismatched dates and actuals.")
    if len(set(dates)) != len(dates):
        raise ValueError(f"{geo} x {brand} has duplicate dates.")
    for previous, current in zip(dates, dates[1:]):
        expected_month = previous.year * 12 + previous.month
        current_month = current.year * 12 + current.month - 1
        if current_month != expected_month:
            raise ValueError(f"{geo} x {brand} has missing months.")
    actual_array = np.asarray(actuals, dtype=float)
    if not np.all(np.isfinite(actual_array)):
        raise ValueError(f"{geo} x {brand} contains NaN or infinite actuals.")
    if np.any(actual_array < 0):
        raise ValueError(f"{geo} x {brand} contains negative actuals.")


def validate_predictions(predictions: Sequence[float]) -> None:
    predicted_array = np.asarray(predictions, dtype=float)
    if not np.all(np.isfinite(predicted_array)):
        raise ValueError("Predictions contain NaN or infinite values.")
    if np.any(predicted_array < 0):
        raise ValueError("Predictions contain negative values.")


def validate_metrics(metrics: dict[str, float]) -> None:
    for key in ("MAPE", "Bias %", "nRMSE", "Stability", "Composite Score"):
        value = metrics.get(key)
        if value is None or not np.isfinite(value):
            raise ValueError(f"Invalid metric value for {key}.")
        if key != "Bias %" and value < 0:
            raise ValueError(f"{key} cannot be negative.")
