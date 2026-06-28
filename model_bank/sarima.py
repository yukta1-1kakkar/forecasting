"""Seasonal ARIMA-style monthly model."""

from __future__ import annotations

import numpy as np

import config
from model_bank.base_model import BaseForecastModel


class SARIMAModel(BaseForecastModel):
    name = "SARIMA"

    def _fit(self, y: np.ndarray) -> None:
        self.period = config.SEASON_LENGTH
        self.last_values = y[-self.period :].copy()
        seasonal_diff = y[self.period :] - y[:-self.period] if len(y) > self.period else np.array([])
        self.drift = float(np.mean(seasonal_diff) / self.period) if len(seasonal_diff) else self.last_slope(y)

    def _predict(self, horizon: int, future_dates=None) -> np.ndarray:
        history = list(self.y_train)
        predictions = []
        for step in range(horizon):
            seasonal_base = history[-self.period] if len(history) >= self.period else history[-1]
            value = seasonal_base + (step + 1) * self.drift
            predictions.append(value)
            history.append(value)
        return np.asarray(predictions)
