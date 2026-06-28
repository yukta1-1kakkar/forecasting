"""Top-K ensemble model built from strong baseline models."""

from __future__ import annotations

import numpy as np

from model_bank.base_model import BaseForecastModel
from model_bank.holt_linear import HoltLinearModel
from model_bank.linear_reg import LinearRegressionModel
from model_bank.prophet import ProphetModel


class TopKEnsembleModel(BaseForecastModel):
    name = "Top-K Ensemble"

    def _fit(self, y: np.ndarray) -> None:
        self.members = [LinearRegressionModel(), HoltLinearModel(), ProphetModel()]
        for member in self.members:
            member.fit(y, self.dates)

    def _predict(self, horizon: int, future_dates=None) -> np.ndarray:
        member_predictions = [member.predict(horizon, future_dates) for member in self.members]
        return np.mean(np.vstack(member_predictions), axis=0)
