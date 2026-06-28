"""Linear regression with quarterly seasonality."""

from __future__ import annotations

from datetime import date
from typing import Sequence

import numpy as np

from model_bank.base_model import BaseForecastModel


class LinearRegressionQuarterlyModel(BaseForecastModel):
    name = "Linear Regression + Quarterly"

    @staticmethod
    def _quarter_features(dates: Sequence[date] | None, length: int, start_index: int = 0) -> np.ndarray:
        if dates:
            quarters = [((item.month - 1) // 3) + 1 for item in dates]
        else:
            quarters = [((start_index + idx) % 12) // 3 + 1 for idx in range(length)]
        return np.asarray([[1.0 if q == value else 0.0 for value in (2, 3, 4)] for q in quarters])

    def _fit(self, y: np.ndarray) -> None:
        self.train_len = len(y)
        features = self._quarter_features(self.dates, len(y))
        self.coefs = self.linear_fit(y, features)

    def _predict(self, horizon: int, future_dates: Sequence[date] | None = None) -> np.ndarray:
        features = self._quarter_features(future_dates, horizon, self.train_len)
        return self.linear_predict(self.coefs, horizon, self.train_len, features)
