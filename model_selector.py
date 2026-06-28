"""Model comparison, ranking, winner selection, and explanations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import config
import guardrails
from curve_shape import describe_curve
from metrics import calculate_metrics
from model_bank import MODEL_CLASSES
from seasonality import seasonal_strength


@dataclass(frozen=True)
class SelectionResult:
    metrics_rows: list[dict[str, Any]]
    ranking_rows: list[dict[str, Any]]
    winning_rows: list[dict[str, Any]]
    overall_rows: list[dict[str, Any]]


def _round_metrics(row: dict[str, Any]) -> dict[str, Any]:
    rounded = dict(row)
    for key in ("MAPE", "Bias %", "nRMSE", "Stability", "Composite Score"):
        if key in rounded and isinstance(rounded[key], (float, int)):
            rounded[key] = round(float(rounded[key]), 4)
    return rounded


def _winner_reason(model_name: str, metrics_row: dict[str, Any], history: list[float]) -> str:
    bias = float(metrics_row["Bias %"])
    bias_direction = "overforecasting" if bias > 0 else "underforecasting" if bias < 0 else "neutral bias"
    return (
        f"{model_name} had the lowest composite score with {describe_curve(history)}, "
        f"MAPE {metrics_row['MAPE']:.2f}%, {bias_direction}, and stability "
        f"{metrics_row['Stability']:.2f}."
    )


def _invalid_row(geo: str, brand: str, model_name: str, message: str) -> dict[str, Any]:
    return {
        "Geo": geo,
        "Brand": brand,
        "Model": model_name,
        "MAPE": float("inf"),
        "Bias %": float("inf"),
        "nRMSE": float("inf"),
        "Stability": float("inf"),
        "Composite Score": float("inf"),
        "Status": f"Failed: {message}",
    }


def evaluate_all_models(series_list) -> SelectionResult:
    all_metrics: list[dict[str, Any]] = []
    all_rankings: list[dict[str, Any]] = []
    winners: list[dict[str, Any]] = []

    for series in series_list:
        guardrails.validate_series(series.geo, series.brand, series.dates, series.actuals)
        train_values = series.actuals[:-config.TEST_PERIODS]
        test_values = series.actuals[-config.TEST_PERIODS :]
        train_dates = series.dates[:-config.TEST_PERIODS]
        test_dates = series.dates[-config.TEST_PERIODS :]
        if len(train_values) < config.MIN_HISTORY_MONTHS - config.TEST_PERIODS:
            raise ValueError(f"{series.geo} x {series.brand} does not have enough training history.")

        valid_rows = []
        for model_class in MODEL_CLASSES:
            model = model_class()
            print(f"Training {model.name}...")
            try:
                predictions = model.fit_predict(train_values, config.TEST_PERIODS, train_dates, test_dates)
                guardrails.validate_predictions(predictions)
                metric_values = calculate_metrics(test_values, predictions)
                guardrails.validate_metrics(metric_values)
                row = {
                    "Geo": series.geo,
                    "Brand": series.brand,
                    "Model": model.name,
                    **metric_values,
                    "Status": "Success",
                }
                valid_rows.append(row)
            except Exception as exc:
                row = _invalid_row(series.geo, series.brand, model.name, str(exc))
            all_metrics.append(_round_metrics(row))

        if not valid_rows:
            raise RuntimeError(f"No valid model results for {series.geo} x {series.brand}.")

        ranked = sorted(valid_rows, key=lambda item: (item["Composite Score"], item["MAPE"], abs(item["Bias %"])))
        for rank, row in enumerate(ranked, start=1):
            all_rankings.append(
                _round_metrics(
                    {
                        "Geo": series.geo,
                        "Brand": series.brand,
                        "Rank": rank,
                        "Model": row["Model"],
                        "Composite Score": row["Composite Score"],
                        "MAPE": row["MAPE"],
                        "Bias %": row["Bias %"],
                        "nRMSE": row["nRMSE"],
                        "Stability": row["Stability"],
                    }
                )
            )

        winner = ranked[0]
        winners.append(
            _round_metrics(
                {
                    "Geo": series.geo,
                    "Brand": series.brand,
                    "Winning Model": winner["Model"],
                    "Composite Score": winner["Composite Score"],
                    "MAPE": winner["MAPE"],
                    "Bias %": winner["Bias %"],
                    "nRMSE": winner["nRMSE"],
                    "Stability": winner["Stability"],
                    "Reason Selected": _winner_reason(winner["Model"], winner, series.actuals),
                }
            )
        )

    return SelectionResult(
        metrics_rows=sorted(all_metrics, key=lambda item: (item["Geo"], item["Brand"], item["Model"])),
        ranking_rows=sorted(all_rankings, key=lambda item: (item["Geo"], item["Brand"], item["Rank"])),
        winning_rows=sorted(winners, key=lambda item: (item["Geo"], item["Brand"])),
        overall_rows=_overall_model_ranking(all_metrics, winners),
    )


def _overall_model_ranking(metrics_rows: list[dict[str, Any]], winners: list[dict[str, Any]]) -> list[dict[str, Any]]:
    successful = [row for row in metrics_rows if row["Status"] == "Success"]
    wins: dict[str, int] = {}
    for row in winners:
        wins[row["Winning Model"]] = wins.get(row["Winning Model"], 0) + 1

    overall = []
    for model_name in sorted({row["Model"] for row in successful}):
        model_rows = [row for row in successful if row["Model"] == model_name]
        overall.append(
            _round_metrics(
                {
                    "Model": model_name,
                    "Average Composite Score": sum(row["Composite Score"] for row in model_rows) / len(model_rows),
                    "Average MAPE": sum(row["MAPE"] for row in model_rows) / len(model_rows),
                    "Average Bias": sum(row["Bias %"] for row in model_rows) / len(model_rows),
                    "Average nRMSE": sum(row["nRMSE"] for row in model_rows) / len(model_rows),
                    "Average Stability": sum(row["Stability"] for row in model_rows) / len(model_rows),
                    "Number of Wins": wins.get(model_name, 0),
                }
            )
        )

    ranked = sorted(overall, key=lambda item: item["Average Composite Score"])
    for rank, row in enumerate(ranked, start=1):
        row["Rank"] = rank
    return ranked
