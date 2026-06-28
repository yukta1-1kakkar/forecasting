"""Linear regression forecasting model."""

from __future__ import annotations

import numpy as np

from model_bank.base_model import BaseForecastModel


class LinearRegressionModel(BaseForecastModel):
    name = "Linear Regression"

    def _fit(self, y: np.ndarray) -> None:
        self.coefs = self.linear_fit(y)
        self.train_len = len(y)

    def _predict(self, horizon: int, future_dates=None) -> np.ndarray:
        return self.linear_predict(self.coefs, horizon, self.train_len)
