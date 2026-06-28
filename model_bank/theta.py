"""Theta forecasting model."""

from __future__ import annotations

import numpy as np

from model_bank.base_model import BaseForecastModel


class ThetaModel(BaseForecastModel):
    name = "Theta"

    def _fit(self, y: np.ndarray) -> None:
        self.train_len = len(y)
        self.coefs = self.linear_fit(y)
        self.last_value = float(y[-1])
        self.slope = float(self.coefs[1])
        self.alpha = 0.3
        level = float(y[0])
        for actual in y[1:]:
            level = self.alpha * actual + (1.0 - self.alpha) * level
        self.level = level

    def _predict(self, horizon: int, future_dates=None) -> np.ndarray:
        ses = np.repeat(self.level, horizon)
        trend = np.asarray([self.last_value + step * self.slope for step in range(1, horizon + 1)])
        return 0.5 * ses + 0.5 * trend
