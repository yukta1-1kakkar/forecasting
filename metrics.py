"""Mathematically correct model evaluation metrics."""

from __future__ import annotations

import math

import numpy as np

import config


def _cap_percentage(value: float) -> float:
    return float(min(max(value, 0.0), config.MAX_PERCENT_METRIC))


def _cap_signed_percentage(value: float) -> float:
    return float(max(min(value, config.MAX_PERCENT_METRIC), -config.MAX_PERCENT_METRIC))


def calculate_mape(actual: list[float] | np.ndarray, predicted: list[float] | np.ndarray) -> float:
    actual_array = np.asarray(actual, dtype=float)
    predicted_array = np.asarray(predicted, dtype=float)
    non_zero = np.abs(actual_array) > 0
    if not np.any(non_zero):
        return 0.0 if np.allclose(predicted_array, 0.0) else float("inf")
    percentage_errors = np.abs((actual_array[non_zero] - predicted_array[non_zero]) / actual_array[non_zero])
    capped_errors = np.minimum(percentage_errors * 100.0, config.MAX_PERCENT_METRIC)
    return _cap_percentage(float(np.mean(capped_errors)))


def calculate_bias(actual: list[float] | np.ndarray, predicted: list[float] | np.ndarray) -> float:
    actual_array = np.asarray(actual, dtype=float)
    predicted_array = np.asarray(predicted, dtype=float)
    denominator = float(np.sum(actual_array))
    if denominator == 0:
        return 0.0 if np.allclose(predicted_array, 0.0) else float("inf")
    return _cap_signed_percentage(float(np.sum(predicted_array - actual_array) / denominator * 100.0))


def calculate_nrmse(actual: list[float] | np.ndarray, predicted: list[float] | np.ndarray) -> float:
    actual_array = np.asarray(actual, dtype=float)
    predicted_array = np.asarray(predicted, dtype=float)
    mean_actual = float(np.mean(actual_array))
    if mean_actual == 0:
        return 0.0 if np.allclose(predicted_array, actual_array) else float("inf")
    rmse = math.sqrt(float(np.mean(np.square(predicted_array - actual_array))))
    return _cap_percentage(float(rmse / mean_actual * 100.0))


def calculate_stability(actual: list[float] | np.ndarray, predicted: list[float] | np.ndarray) -> float:
    actual_array = np.asarray(actual, dtype=float)
    predicted_array = np.asarray(predicted, dtype=float)
    non_zero = np.abs(actual_array) > 0
    if not np.any(non_zero):
        return 0.0
    percentage_errors = np.abs((actual_array[non_zero] - predicted_array[non_zero]) / actual_array[non_zero]) * 100.0
    capped_errors = np.minimum(percentage_errors, config.MAX_PERCENT_METRIC)
    return _cap_percentage(float(np.std(capped_errors)))


def calculate_composite_score(mape: float, bias: float, nrmse: float, stability: float) -> float:
    return float(
        config.COMPOSITE_WEIGHTS["MAPE"] * mape
        + config.COMPOSITE_WEIGHTS["nRMSE"] * nrmse
        + config.COMPOSITE_WEIGHTS["Bias %"] * abs(bias)
        + config.COMPOSITE_WEIGHTS["Stability"] * stability
    )


def calculate_metrics(actual: list[float] | np.ndarray, predicted: list[float] | np.ndarray) -> dict[str, float]:
    mape = calculate_mape(actual, predicted)
    bias = calculate_bias(actual, predicted)
    nrmse = calculate_nrmse(actual, predicted)
    stability = calculate_stability(actual, predicted)
    composite = calculate_composite_score(mape, bias, nrmse, stability)
    return {
        "MAPE": mape,
        "Bias %": bias,
        "nRMSE": nrmse,
        "Stability": stability,
        "Composite Score": composite,
    }
