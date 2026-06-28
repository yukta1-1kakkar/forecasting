"""Holt linear exponential smoothing model."""

from __future__ import annotations

import numpy as np

from model_bank.base_model import BaseForecastModel


class HoltLinearModel(BaseForecastModel):
    name = "Holt Linear"

    def _fit(self, y: np.ndarray) -> None:
        best_error = float("inf")
        self.level = float(y[0])
        self.trend = self.last_slope(y, window=min(6, len(y)))
        for alpha in (0.2, 0.4, 0.6, 0.8):
            for beta in (0.1, 0.2, 0.4):
                level = float(y[0])
                trend = float(y[1] - y[0]) if len(y) > 1 else 0.0
                errors = []
                for actual in y[1:]:
                    forecast = level + trend
                    errors.append(actual - forecast)
                    previous_level = level
                    level = alpha * actual + (1.0 - alpha) * (level + trend)
                    trend = beta * (level - previous_level) + (1.0 - beta) * trend
                error = float(np.mean(np.square(errors))) if errors else 0.0
                if error < best_error:
                    best_error = error
                    self.level = level
                    self.trend = trend

    def _predict(self, horizon: int, future_dates=None) -> np.ndarray:
        return np.asarray([self.level + step * self.trend for step in range(1, horizon + 1)])
