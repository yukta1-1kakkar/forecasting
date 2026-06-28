"""Dataset loading for monthly pharmaceutical sales series."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import config
from preprocessing import preprocess_records


@dataclass(frozen=True)
class SalesRecord:
    geo: str
    brand: str
    month: date
    actual_units: float


@dataclass(frozen=True)
class TimeSeriesData:
    geo: str
    brand: str
    dates: list[date]
    actuals: list[float]


def _parse_month(value: str) -> date:
    cleaned = value.strip()
    for fmt in ("%Y-%m", "%Y-%m-%d"):
        try:
            parts = cleaned.split("-")
            year = int(parts[0])
            month = int(parts[1])
            return date(year, month, 1)
        except (IndexError, ValueError):
            continue
    raise ValueError(f"Invalid Year_Month value: {value!r}. Expected YYYY-MM or YYYY-MM-DD.")


def _parse_actual(value: str) -> float:
    if value is None or str(value).strip() == "":
        return float("nan")
    return float(str(value).replace(",", "").strip())


def load_dataset(path: str = config.DATA_PATH) -> list[TimeSeriesData]:
    dataset_path = Path(path)
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found at {dataset_path}.")

    with dataset_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {
            config.GEO_COLUMN,
            config.BRAND_COLUMN,
            config.DATE_COLUMN,
            config.ACTUAL_COLUMN,
        }
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")

        records = []
        for row_number, row in enumerate(reader, start=2):
            if not any(str(value or "").strip() for value in row.values()):
                continue
            if str(row.get(config.ACTUAL_COLUMN, "") or "").strip() == "":
                continue
            try:
                records.append(
                    SalesRecord(
                        geo=str(row[config.GEO_COLUMN]).strip(),
                        brand=str(row[config.BRAND_COLUMN]).strip(),
                        month=_parse_month(str(row[config.DATE_COLUMN])),
                        actual_units=_parse_actual(row[config.ACTUAL_COLUMN]),
                    )
                )
            except Exception as exc:
                raise ValueError(f"Invalid dataset row {row_number}: {exc}") from exc

    return preprocess_records(records)
