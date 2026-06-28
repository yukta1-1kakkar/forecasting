"""Forecasting model bank."""

from model_bank.adaboost import AdaBoostModel
from model_bank.arima import ARIMAModel
from model_bank.base_model import BaseForecastModel
from model_bank.holt_linear import HoltLinearModel
from model_bank.holt_winters import HoltWintersModel
from model_bank.lightgbm import LightGBMModel
from model_bank.linear_reg import LinearRegressionModel
from model_bank.linear_reg_quarterly import LinearRegressionQuarterlyModel
from model_bank.piecewise_reg import PiecewiseRegressionModel
from model_bank.prophet import ProphetModel
from model_bank.sarima import SARIMAModel
from model_bank.theta import ThetaModel
from model_bank.topk_ensemble import TopKEnsembleModel
from model_bank.xgboost import XGBoostModel

MODEL_CLASSES = [
    LinearRegressionModel,
    LinearRegressionQuarterlyModel,
    HoltLinearModel,
    HoltWintersModel,
    ARIMAModel,
    SARIMAModel,
    ProphetModel,
    ThetaModel,
    XGBoostModel,
    LightGBMModel,
    PiecewiseRegressionModel,
    AdaBoostModel,
]

__all__ = [
    "AdaBoostModel",
    "ARIMAModel",
    "BaseForecastModel",
    "HoltLinearModel",
    "HoltWintersModel",
    "LightGBMModel",
    "LinearRegressionModel",
    "LinearRegressionQuarterlyModel",
    "PiecewiseRegressionModel",
    "ProphetModel",
    "SARIMAModel",
    "ThetaModel",
    "TopKEnsembleModel",
    "XGBoostModel",
    "MODEL_CLASSES",
]
