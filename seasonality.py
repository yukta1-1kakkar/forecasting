"""Seasonality diagnostics for monthly pharmaceutical series."""

from __future__ import annotations

import numpy as np

import config


def seasonal_strength(values: list[float]) -> float:
    series = np.asarray(values, dtype=float)
    if len(series) < config.SEASON_LENGTH * 2:
        return 0.0
    monthly_means = np.asarray(
        [np.mean(series[offset::config.SEASON_LENGTH]) for offset in range(config.SEASON_LENGTH)]
    )
    centered = series - np.mean(series)
    total_variance = float(np.var(centered))
    if total_variance == 0:
        return 0.0
    return float(min(1.0, np.var(monthly_means) / total_variance))
