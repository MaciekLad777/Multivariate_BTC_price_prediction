import numpy as np
import pandas as pd

from .models import Experiment, fit_model


def training_rows(examples: pd.DataFrame, cutoff: pd.Timestamp, history_days: int | None = None) -> pd.DataFrame:
    mask = (examples["origin"] < cutoff) & (examples["target_end"] <= cutoff)
    if history_days is not None:
        mask &= examples["origin"] >= cutoff - pd.Timedelta(days=history_days)
    return examples.loc[mask & examples["label_low"].notna() & examples["label_high"].notna()]


def walk_forward(examples: pd.DataFrame, config: Experiment, start: str, end: str,
                 refit_days: int = 90) -> pd.DataFrame:
    """Refit at each fold boundary and predict each subsequent origin until the next boundary."""
    first, stop = pd.Timestamp(start), pd.Timestamp(end)
    if first >= stop or refit_days < 1:
        raise ValueError("Backtest requires an increasing window and positive refit interval")
    predictions = []
    for left in pd.date_range(first, stop, freq=f"{refit_days}D", inclusive="left"):
        right = min(stop, left + pd.Timedelta(days=refit_days))
        train = training_rows(examples, left, config.history_days)
        test = examples.loc[
            (examples["origin"] >= left) & (examples["origin"] < right)
            & examples["actual_low"].notna() & examples["actual_high"].notna()
        ]
        if test.empty:
            continue
        model = fit_model(train, config)
        keys = ["origin", "lead", "target_start", "target_end", "reference_usd", "actual_low", "actual_high"]
        predictions.append(test[keys].join(model.predict(test)).assign(experiment=config.name, trained_as_of=left))
    if not predictions:
        raise ValueError("No matured forecasts to score in backtest window")
    return pd.concat(predictions, ignore_index=True)


def scores(records: pd.DataFrame, quantile: float) -> pd.DataFrame:
    metrics = records[["lead"]].copy()
    for side, q in (("low", quantile), ("high", 1 - quantile)):
        error = records[f"actual_{side}"] - records[f"forecast_{side}"]
        metrics[f"mae_{side}_usd"] = error.abs()
        metrics[f"relative_pinball_{side}"] = np.maximum(q * error, (q - 1) * error) / records["reference_usd"]
    metrics["full_coverage"] = (
        (records["actual_low"] >= records["forecast_low"]) & (records["actual_high"] <= records["forecast_high"])
    )
    metrics["relative_width"] = (records["forecast_high"] - records["forecast_low"]) / records["reference_usd"]
    grouped = metrics.groupby("lead")
    return grouped.mean().assign(n=grouped.size())
