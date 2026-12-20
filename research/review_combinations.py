"""Exploratory fixed-weight combinations of already issued experimental forecasts."""

import argparse
from pathlib import Path

import pandas as pd

from btc_monitor.calendar import Scale
from .compare_targets import KEYS, combined_metrics


def run(folder: Path) -> None:
    results = []
    for scale in Scale:
        for split in ("development", "evaluation"):
            old, selected, benchmark = (
                pd.read_csv(folder / f"{scale.value}-{split}-{name}.csv.gz")
                for name in ("legacy-bands-midpoint", "independent-selected", "empirical-bands-persistence")
            )
            if not old[KEYS].equals(selected[KEYS]) or not old[KEYS].equals(benchmark[KEYS]):
                raise ValueError(f"Invalid comparison cohort: {scale.value}/{split}")
            variants = (("legacy-bands-persistence", old, old),
                        ("selected-benchmark-blend", selected, benchmark),
                        ("legacy-benchmark-blend", old, benchmark))
            for name, left, right in variants:
                rows = left[KEYS].copy()
                for target in ("low", "high"):
                    column = f"forecast_{target}"
                    rows[column] = (left[column] + right[column]) / 2
                    rows[f"raw_{target}"] = rows[column]
                rows["raw_close"] = rows.reference_usd
                rows["forecast_close"] = rows.raw_close.clip(lower=rows.forecast_low, upper=rows.forecast_high)
                results.append(dict(combined_metrics(rows), scale=scale.value, split=split, configuration=name))
                rows.assign(scale=scale.value, split=split, configuration=name).to_csv(
                    folder / f"{scale.value}-{split}-{name}.csv.gz", index=False, compression="gzip")
    pd.DataFrame(results).to_csv(folder / "exploratory-configuration-metrics.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)


if __name__ == "__main__":
    main()
