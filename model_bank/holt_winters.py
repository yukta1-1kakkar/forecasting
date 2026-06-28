"""Additive Holt-Winters exponential smoothing model."""

from __future__ import annotations

import numpy as np

import config
from model_bank.base_model import BaseForecastModel


class HoltWintersModel(BaseForecastModel):
    name = "Holt Winters"

    def _fit(self, y: np.ndarray) -> None:
        period = config.SEASON_LENGTH
        if len(y) < period * 2:
            self.level = float(y[-1])
            self.trend = self.last_slope(y)
            self.seasonals = self.seasonal_profile(y, period) - float(np.mean(y))
            return
        best_error = float("inf")
        for alpha in (0.2, 0.4, 0.6):
            for beta in (0.1, 0.2):
                for gamma in (0.1, 0.3):
                    level = float(np.mean(y[:period]))
                    trend = float((np.mean(y[period : period * 2]) - np.mean(y[:period])) / period)
                    seasonals = y[:period] - level
                    errors = []
                    for idx, actual in enumerate(y):
                        seasonal = seasonals[idx % period]
                        if idx >= period:
                            errors.append(actual - (level + trend + seasonal))
                        previous_level = level
                        level = alpha * (actual - seasonal) + (1.0 - alpha) * (level + trend)
                        trend = beta * (level - previous_level) + (1.0 - beta) * trend
                        seasonals[idx % period] = gamma * (actual - level) + (1.0 - gamma) * seasonal
                    error = float(np.mean(np.square(errors))) if errors else 0.0
                    if error < best_error:
                        best_error = error
                        self.level = level
                        self.trend = trend
                        self.seasonals = seasonals.copy()

    def _predict(self, horizon: int, future_dates=None) -> np.ndarray:
        return np.asarray(
            [self.level + step * self.trend + self.seasonals[(len(self.y_train) + step - 1) % config.SEASON_LENGTH]
             for step in range(1, horizon + 1)]
        )
