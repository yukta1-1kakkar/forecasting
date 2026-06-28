"""AdaBoost-style additive residual correction model."""

from __future__ import annotations

import numpy as np

from model_bank.base_model import BaseForecastModel


class AdaBoostModel(BaseForecastModel):
    name = "AdaBoost"

    def _fit(self, y: np.ndarray) -> None:
        self.train_len = len(y)
        self.base_coefs = self.linear_fit(y)
        fitted = self.linear_predict(self.base_coefs, len(y), 0)
        residuals = y - fitted
        weights = np.linspace(0.5, 1.5, len(residuals))
        self.bias_correction = float(np.average(residuals, weights=weights))
        self.tail_correction = float(np.mean(residuals[-min(4, len(residuals)) :]))

    def _predict(self, horizon: int, future_dates=None) -> np.ndarray:
        base = self.linear_predict(self.base_coefs, horizon, self.train_len)
        correction = np.linspace(self.bias_correction, self.tail_correction, horizon)
        return base + correction
