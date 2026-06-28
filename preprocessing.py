"""Preprocessing and validation for monthly Geo x Brand series."""

from __future__ import annotations

from collections import defaultdict
from datetime import date
from typing import Iterable, TYPE_CHECKING

import numpy as np

import config

if TYPE_CHECKING:
    from data_loader import SalesRecord, TimeSeriesData


def add_months(month: date, count: int) -> date:
    total = month.year * 12 + month.month - 1 + count
    return date(total // 12, total % 12 + 1, 1)


def month_range(start: date, end: date) -> list[date]:
    months = []
    current = start
    while current <= end:
        months.append(current)
        current = add_months(current, 1)
    return months


def _interpolate_missing(values: list[float]) -> list[float]:
    array = np.asarray(values, dtype=float)
    if np.all(np.isnan(array)):
        raise ValueError("A series cannot contain only missing Actual Units.")
    valid = np.where(~np.isnan(array))[0]
    missing = np.where(np.isnan(array))[0]
    if len(missing):
        array[missing] = np.interp(missing, valid, array[valid])
    return [float(item) for item in array]


def preprocess_records(records: Iterable["SalesRecord"]) -> list["TimeSeriesData"]:
    from data_loader import TimeSeriesData

    grouped: dict[tuple[str, str], dict[date, list[float]]] = defaultdict(lambda: defaultdict(list))
    for record in records:
        if not record.geo:
            raise ValueError("Geo cannot be blank.")
        if not record.brand:
            raise ValueError("Brand cannot be blank.")
        grouped[(record.geo, record.brand)][record.month].append(record.actual_units)

    series_list = []
    for (geo, brand), month_values in sorted(grouped.items()):
        first_month = min(month_values)
        last_month = max(month_values)
        dates = month_range(first_month, last_month)
        values = []
        for month in dates:
            raw_values = month_values.get(month, [float("nan")])
            if any(value < 0 for value in raw_values):
                raise ValueError(f"{geo} x {brand} contains negative Actual Units.")
            finite_values = [value for value in raw_values if not np.isnan(value)]
            values.append(float(np.mean(finite_values)) if finite_values else float("nan"))

        actuals = _interpolate_missing(values)
        if len(actuals) < config.MIN_HISTORY_MONTHS:
            print(
                f"{geo} x {brand} has {len(actuals)} monthly observations; "
                f"minimum is {config.MIN_HISTORY_MONTHS}. Skipping series."
            )
            continue
        if any(value < 0 for value in actuals):
            raise ValueError(f"{geo} x {brand} contains negative Actual Units.")
        series_list.append(TimeSeriesData(geo=geo, brand=brand, dates=dates, actuals=actuals))

    if not series_list:
        raise ValueError("Dataset does not contain any valid Geo x Brand series.")
    return series_list
