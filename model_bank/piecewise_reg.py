"""Piecewise regression model with one data-driven breakpoint."""

from __future__ import annotations

import numpy as np

from model_bank.base_model import BaseForecastModel


class PiecewiseRegressionModel(BaseForecastModel):
    name = "Piecewise Regression"

    def _fit(self, y: np.ndarray) -> None:
        self.train_len = len(y)
        min_segment = max(6, len(y) // 5)
        best_error = float("inf")
        self.breakpoint = len(y) // 2
        self.coefs = self.linear_fit(y)
        for breakpoint in range(min_segment, len(y) - min_segment + 1):
            hinge = np.maximum(0.0, np.arange(len(y), dtype=float) - breakpoint)[:, None]
            coefs = self.linear_fit(y, hinge)
            fitted = self.linear_predict(coefs, len(y), 0, hinge)
            error = float(np.mean(np.square(y - fitted)))
            if error < best_error:
                best_error = error
                self.breakpoint = breakpoint
                self.coefs = coefs

    def _predict(self, horizon: int, future_dates=None) -> np.ndarray:
        t = np.arange(self.train_len, self.train_len + horizon, dtype=float)
        hinge = np.maximum(0.0, t - self.breakpoint)[:, None]
        return self.linear_predict(self.coefs, horizon, self.train_len, hinge)
