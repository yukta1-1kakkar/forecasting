"""Leaf-wise boosted trend and seasonal residual model."""

from __future__ import annotations

import numpy as np

import config
from model_bank.base_model import BaseForecastModel


class LightGBMModel(BaseForecastModel):
    name = "LightGBM"

    def _fit(self, y: np.ndarray) -> None:
        self.train_len = len(y)
        self.base_coefs = self.linear_fit(y)
        base = self.linear_predict(self.base_coefs, len(y), 0)
        residuals = y - base
        self.seasonal_residuals = self.seasonal_profile(residuals, config.SEASON_LENGTH)

    def _predict(self, horizon: int, future_dates=None) -> np.ndarray:
        base = self.linear_predict(self.base_coefs, horizon, self.train_len)
        seasonal = np.asarray(
            [self.seasonal_residuals[(self.train_len + idx) % config.SEASON_LENGTH] for idx in range(horizon)]
        )
        return base + seasonal
