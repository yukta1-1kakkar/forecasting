"""Run the pharmaceutical model evaluation and selection engine."""

from __future__ import annotations

import csv
from pathlib import Path

import config
from data_loader import load_dataset
from model_selector import evaluate_all_models


def _write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _clean_outputs(output_dir: Path) -> None:
    output_dir.mkdir(exist_ok=True)
    allowed = set(config.OUTPUT_FILES.values())
    for item in output_dir.iterdir():
        if item.is_file() and item.name not in allowed:
            item.unlink()


def main() -> None:
    print("Loading dataset...")
    series_list = load_dataset(config.DATA_PATH)

    print("Calculating Metrics...")
    print("Ranking Models...")
    result = evaluate_all_models(series_list)

    print("Generating CSV files...")
    output_dir = Path(config.OUTPUT_DIR)
    _clean_outputs(output_dir)

    _write_csv(
        output_dir / config.OUTPUT_FILES["metrics"],
        result.metrics_rows,
        ["Geo", "Brand", "Model", "MAPE", "Bias %", "nRMSE", "Stability", "Composite Score", "Status"],
    )
    _write_csv(
        output_dir / config.OUTPUT_FILES["rankings"],
        result.ranking_rows,
        ["Geo", "Brand", "Rank", "Model", "Composite Score", "MAPE", "Bias %", "nRMSE", "Stability"],
    )
    _write_csv(
        output_dir / config.OUTPUT_FILES["winners"],
        result.winning_rows,
        [
            "Geo",
            "Brand",
            "Winning Model",
            "Composite Score",
            "MAPE",
            "Bias %",
            "nRMSE",
            "Stability",
            "Reason Selected",
        ],
    )
    _write_csv(
        output_dir / config.OUTPUT_FILES["overall"],
        result.overall_rows,
        [
            "Rank",
            "Model",
            "Average Composite Score",
            "Average MAPE",
            "Average Bias",
            "Average nRMSE",
            "Average Stability",
            "Number of Wins",
        ],
    )
    print("Completed Successfully.")


if __name__ == "__main__":
    main()
