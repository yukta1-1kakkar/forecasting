"""Prophet-inspired trend and seasonality regression model."""

from __future__ import annotations

from datetime import date
from typing import Sequence

import numpy as np

from model_bank.base_model import BaseForecastModel


class ProphetModel(BaseForecastModel):
    name = "Prophet"

    @staticmethod
    def _features(length: int, start: int = 0) -> np.ndarray:
        t = np.arange(start, start + length, dtype=float)
        yearly = 2.0 * np.pi * t / 12.0
        return np.column_stack([np.sin(yearly), np.cos(yearly), np.sin(2 * yearly), np.cos(2 * yearly)])

    def _fit(self, y: np.ndarray) -> None:
        self.train_len = len(y)
        self.coefs = self.linear_fit(y, self._features(len(y)))

    def _predict(self, horizon: int, future_dates: Sequence[date] | None = None) -> np.ndarray:
        return self.linear_predict(self.coefs, horizon, self.train_len, self._features(horizon, self.train_len))
