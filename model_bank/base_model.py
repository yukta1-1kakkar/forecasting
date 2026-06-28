"""Base forecasting model and shared numerical helpers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import date
from typing import Iterable, Sequence

import numpy as np


class BaseForecastModel(ABC):
    """Common interface for all backtest forecasting models."""

    name = "Base"

    def __init__(self) -> None:
        self.y_train: np.ndarray | None = None
        self.dates: list[date] = []

    def fit(self, y: Sequence[float], dates: Sequence[date] | None = None) -> "BaseForecastModel":
        values = np.asarray(y, dtype=float)
        if values.ndim != 1 or len(values) == 0:
            raise ValueError("Training series must be a non-empty one-dimensional sequence.")
        if not np.all(np.isfinite(values)):
            raise ValueError("Training series contains NaN or infinite values.")
        self.y_train = values
        self.dates = list(dates or [])
        self._fit(values)
        return self

    @abstractmethod
    def _fit(self, y: np.ndarray) -> None:
        """Fit model-specific state."""

    @abstractmethod
    def _predict(self, horizon: int, future_dates: Sequence[date] | None = None) -> np.ndarray:
        """Return model-specific predictions."""

    def predict(self, horizon: int, future_dates: Sequence[date] | None = None) -> np.ndarray:
        if self.y_train is None:
            raise RuntimeError(f"{self.name} must be fitted before prediction.")
        if horizon <= 0:
            raise ValueError("Prediction horizon must be positive.")
        predictions = np.asarray(self._predict(horizon, future_dates), dtype=float)
        if len(predictions) != horizon:
            raise ValueError(f"{self.name} returned {len(predictions)} predictions for horizon {horizon}.")
        return self.non_negative(predictions)

    def fit_predict(
        self,
        y: Sequence[float],
        horizon: int,
        dates: Sequence[date] | None = None,
        future_dates: Sequence[date] | None = None,
    ) -> np.ndarray:
        return self.fit(y, dates).predict(horizon, future_dates)

    @staticmethod
    def non_negative(values: Iterable[float]) -> np.ndarray:
        return np.maximum(np.asarray(list(values), dtype=float), 0.0)

    @staticmethod
    def trend_design(length: int, start: int = 0) -> np.ndarray:
        return np.arange(start, start + length, dtype=float)

    @staticmethod
    def linear_fit(y: np.ndarray, extra: np.ndarray | None = None) -> np.ndarray:
        t = BaseForecastModel.trend_design(len(y))
        columns = [np.ones(len(y)), t]
        if extra is not None:
            columns.extend(extra.T)
        x = np.column_stack(columns)
        return np.linalg.lstsq(x, y, rcond=None)[0]

    @staticmethod
    def linear_predict(coefs: np.ndarray, horizon: int, train_len: int, extra: np.ndarray | None = None) -> np.ndarray:
        t = BaseForecastModel.trend_design(horizon, train_len)
        columns = [np.ones(horizon), t]
        if extra is not None:
            columns.extend(extra.T)
        return np.column_stack(columns) @ coefs

    @staticmethod
    def month_numbers(dates: Sequence[date], fallback_start: int = 1) -> list[int]:
        if dates:
            return [item.month for item in dates]
        return [((fallback_start + idx - 1) % 12) + 1 for idx in range(len(dates))]

    @staticmethod
    def seasonal_profile(y: np.ndarray, period: int = 12) -> np.ndarray:
        if len(y) < period:
            return np.repeat(float(np.mean(y)), period)
        profile = []
        for offset in range(period):
            values = y[offset::period]
            profile.append(float(np.mean(values)) if len(values) else float(np.mean(y)))
        return np.asarray(profile, dtype=float)

    @staticmethod
    def last_slope(y: np.ndarray, window: int = 6) -> float:
        if len(y) < 2:
            return 0.0
        tail = y[-min(window, len(y)) :]
        x = np.arange(len(tail), dtype=float)
        slope = np.linalg.lstsq(np.column_stack([np.ones(len(tail)), x]), tail, rcond=None)[0][1]
        return float(slope)
