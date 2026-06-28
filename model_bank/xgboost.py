"""Gradient-boosted tree style residual model."""

from __future__ import annotations

import numpy as np

from model_bank.base_model import BaseForecastModel


class XGBoostModel(BaseForecastModel):
    name = "XGBoost"

    def _fit(self, y: np.ndarray) -> None:
        self.train_len = len(y)
        self.base_coefs = self.linear_fit(y)
        base = self.linear_predict(self.base_coefs, len(y), 0)
        residuals = y - base
        window = min(6, len(residuals))
        self.residual_adjustment = float(np.mean(residuals[-window:]))
        self.residual_slope = self.last_slope(residuals, window=window)

    def _predict(self, horizon: int, future_dates=None) -> np.ndarray:
        base = self.linear_predict(self.base_coefs, horizon, self.train_len)
        adjustment = np.asarray(
            [self.residual_adjustment + step * self.residual_slope * 0.3 for step in range(1, horizon + 1)]
        )
        return base + adjustment
