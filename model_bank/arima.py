"""ARIMA-style autoregressive integrated model."""

from __future__ import annotations

import numpy as np

from model_bank.base_model import BaseForecastModel


class ARIMAModel(BaseForecastModel):
    name = "ARIMA"

    def _fit(self, y: np.ndarray) -> None:
        self.last_value = float(y[-1])
        diff = np.diff(y)
        self.drift = float(np.mean(diff)) if len(diff) else 0.0
        if len(diff) >= 2:
            lag = diff[:-1]
            target = diff[1:]
            denom = float(np.dot(lag, lag))
            self.phi = float(np.dot(lag, target) / denom) if denom > 0 else 0.0
            self.last_diff = float(diff[-1])
        else:
            self.phi = 0.0
            self.last_diff = self.drift

    def _predict(self, horizon: int, future_dates=None) -> np.ndarray:
        values = []
        current = self.last_value
        current_diff = self.last_diff
        for _ in range(horizon):
            current_diff = self.drift + self.phi * (current_diff - self.drift)
            current += current_diff
            values.append(current)
        return np.asarray(values)
