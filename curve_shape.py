"""Curve-shape diagnostics used in winner explanations."""

from __future__ import annotations

import numpy as np


def describe_curve(values: list[float]) -> str:
    series = np.asarray(values, dtype=float)
    if len(series) < 2:
        return "limited movement"
    slope = np.polyfit(np.arange(len(series), dtype=float), series, 1)[0]
    volatility = float(np.std(np.diff(series)) / max(np.mean(series), 1.0))
    if slope > 0 and volatility < 0.05:
        return "stable upward trend"
    if slope < 0 and volatility < 0.05:
        return "stable downward trend"
    if volatility >= 0.05:
        return "volatile demand pattern"
    return "flat demand pattern"
