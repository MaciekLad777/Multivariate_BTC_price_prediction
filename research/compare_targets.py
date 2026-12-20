"""Offline, chronological comparison of independent BTC close, low and high models."""

import argparse
import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import QuantileRegressor, Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from btc_monitor.calendar import Scale
from btc_monitor.cloud import COINS, HISTORY_START, validate_price_history
from btc_monitor.dataset import BTC_FEATURES, make_examples, make_features

TARGETS = ("close", "low", "high")
QUANTILES = {"close": 0.5, "low": 0.1, "high": 0.9}
KEYS = ["origin", "lead", "target_start", "target_end", "reference_usd",
        "actual_close", "actual_low", "actual_high"]
DEV_START = pd.Timestamp("2022-01-01")
TEST_START = pd.Timestamp("2025-01-01")


@dataclass(frozen=True)
class Candidate:
    name: str
    family: str
    groups: tuple[str, ...] = ()
    history_days: int | None = None
    leaf_nodes: int = 15
    min_leaf: int = 40
    learning_rate: float = 0.06
    alpha: float = 0.005
    lead_interaction: bool = False


COMMON = (
    Candidate("empirical", "empirical"),
    Candidate("volatility-scaled", "volatility"),
    Candidate("linear-btc", "quantile"),
    Candidate("linear-market", "quantile", ("eth", "alt")),
    Candidate("linear-lead-interactions", "quantile", ("eth", "alt"), lead_interaction=True),
    Candidate("trees-btc", "trees"),
    Candidate("trees-market", "trees", ("eth", "alt")),
    Candidate("trees-shallow", "trees", leaf_nodes=7, min_leaf=65, learning_rate=0.04),
    Candidate("trees-recent", "trees", ("eth", "alt"), history_days=730, leaf_nodes=7, min_leaf=60),
)
CLOSE_ONLY = (
    Candidate("persistence", "persistence"),
    Candidate("ridge-btc", "ridge", alpha=10),
    Candidate("ridge-market", "ridge", ("eth", "alt"), alpha=30),
    Candidate("extra-trees", "extra-trees", ("eth", "alt"), leaf_nodes=15, min_leaf=60),
    Candidate("mlp-btc-lags", "mlp", ("lag",)),
)
LEGACY_BANDS = {"day": "linear-btc", "week": "trees-market", "month": "trees-shallow"}


def load_inputs(folder: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, str]]:
    prices, hashes = {}, {}
    for coin in COINS:
        path = folder / f"{coin}.csv"
        hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        frame = pd.read_csv(path, index_col="date", parse_dates=["date"])
        if coin == "btc":
            cutoff = frame.index.max() + pd.Timedelta(days=1)
        validate_price_history(frame, HISTORY_START, cutoff, required=coin == "btc")
        prices[coin] = frame.reindex(pd.date_range(HISTORY_START, cutoff, inclusive="left", name="date"))
    alt = pd.DataFrame({
        f"alt_{coin}_return_{days}": prices[coin]["close"].pct_change(days, fill_method=None)
        for coin in ("bnb", "bch", "doge", "avax") for days in (1, 7, 30)
    })
    alt.index += pd.Timedelta(days=1)
    alt.index.name = "available_on"
    return make_features(prices["btc"], prices["eth"], (alt,)), prices["btc"], hashes


def design(rows: pd.DataFrame, candidate: Candidate) -> pd.DataFrame:
    columns = [*BTC_FEATURES, "lead", "days_until_start"]
    for group in candidate.groups:
        if group == "lag":
            columns.extend(f"lag_{lag}_{name}" for lag in (1, 3, 7, 14) for name in BTC_FEATURES)
        else:
            columns.extend(name for name in rows if name.startswith(group + "_"))
    frame = rows[columns].copy()
    if candidate.lead_interaction:
        for name in BTC_FEATURES:
            frame[f"{name}_by_lead"] = rows[name] * rows["lead"]
    return frame


def fit_predict(train: pd.DataFrame, test: pd.DataFrame, target: str, candidate: Candidate) -> np.ndarray:
    label, q = f"label_{target}", QUANTILES[target]
    if train.empty:
        raise ValueError(f"Empty training window for {candidate.name}/{target}")
    if candidate.family == "persistence":
        return test["reference_usd"].to_numpy()
    if candidate.family == "empirical":
        estimate = train.groupby("lead")[label].quantile(q).reindex(test["lead"]).to_numpy()
    elif candidate.family == "volatility":
        scaled = train[label] / train["volatility_30"].clip(lower=0.003)
        estimate = scaled.groupby(train["lead"]).quantile(q).reindex(test["lead"]).to_numpy()
        estimate *= test["volatility_30"].clip(lower=0.003).to_numpy()
    else:
        x = design(train, candidate)
        columns = x.columns[x.nunique(dropna=True) > 1]
        future = design(test, candidate)[columns]
        x = x[columns]
        if candidate.family == "quantile":
            model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                  QuantileRegressor(quantile=q, alpha=candidate.alpha, solver="highs-ipm"))
        elif candidate.family == "trees":
            model = HistGradientBoostingRegressor(loss="quantile", quantile=q, max_iter=110,
                        max_leaf_nodes=candidate.leaf_nodes, min_samples_leaf=candidate.min_leaf,
                        learning_rate=candidate.learning_rate, early_stopping=False, random_state=42)
        elif candidate.family == "ridge":
            model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=candidate.alpha))
        elif candidate.family == "extra-trees":
            model = make_pipeline(SimpleImputer(strategy="median"), ExtraTreesRegressor(n_estimators=80,
                          max_leaf_nodes=40, min_samples_leaf=candidate.min_leaf, n_jobs=2, random_state=42))
        elif candidate.family == "mlp":
            model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                  MLPRegressor(hidden_layer_sizes=(32, 16), alpha=0.05, max_iter=200,
                                               early_stopping=False, random_state=42, learning_rate_init=0.001))
        else:
            raise ValueError(candidate.family)
        model.fit(x, train[label])
        estimate = model.predict(future)
    predictions = np.exp(estimate) * test["reference_usd"].to_numpy()
    if not np.isfinite(predictions).all() or (predictions <= 0).any():
        raise ValueError(f"Invalid output for {candidate.name}/{target}")
    return predictions


def walk(examples: pd.DataFrame, target: str, candidate: Candidate, start: pd.Timestamp,
         end: pd.Timestamp, refit_days: int) -> pd.DataFrame:
    records = []
    for left in pd.date_range(start, end, freq=f"{refit_days}D", inclusive="left"):
        right = min(left + pd.Timedelta(days=refit_days), end)
        train = examples[(examples.origin < left) & (examples.target_end <= left)].dropna(subset=[f"label_{target}"])
        if candidate.history_days is not None:
            train = train[train.origin >= left - pd.Timedelta(days=candidate.history_days)]
        test = examples[(examples.origin >= left) & (examples.origin < right)
                        & (examples.target_end <= end)].dropna(subset=[f"actual_{target}"])
        if test.empty:
            continue
        predicted = fit_predict(train, test, target, candidate)
        records.append(test[KEYS].assign(prediction=predicted, trained_as_of=left))
    if not records:
        raise ValueError("No completed forecast targets")
    return pd.concat(records, ignore_index=True)


def metrics(records: pd.DataFrame, target: str, group_by: str | None = None) -> pd.DataFrame:
    error = records[f"actual_{target}"] - records.prediction
    reference = records.reference_usd
    q = QUANTILES[target]
    score = pd.DataFrame({"mae_usd": error.abs(), "squared_error": error ** 2,
                          "relative_mae": error.abs() / reference,
                          "relative_pinball": np.maximum(q * error, (q - 1) * error) / reference,
                          "n": 1})
    if target == "close":
        change = records.prediction / reference - 1
        movement = records.actual_close / reference - 1
        score["direction_accuracy"] = ((change > 1e-10) == (movement > 1e-10)).where(change.abs() > 1e-10)
        score["direction_calls"] = (change.abs() > 1e-10).astype(float)
        score["mean_abs_predicted_return"] = change.abs()
        score["mean_abs_actual_return"] = movement.abs()
    grouped = score.assign(lead=records.lead).groupby("lead") if group_by == "lead" else score.assign(all=0).groupby("all")
    result = grouped.mean().drop(columns=["n"]).assign(n=grouped.size())
    result["rmse_usd"] = np.sqrt(result.pop("squared_error"))
    return result.reset_index()


def combine(low: pd.DataFrame, high: pd.DataFrame, close: pd.DataFrame | None = None) -> pd.DataFrame:
    if not low[KEYS].equals(high[KEYS]) or (close is not None and not low[KEYS].equals(close[KEYS])):
        raise ValueError("Mismatched forecast origins or targets")
    result = low[KEYS].copy()
    result["raw_low"], result["raw_high"] = low.prediction, high.prediction
    result["forecast_low"] = np.minimum(low.prediction, high.prediction)
    result["forecast_high"] = np.maximum(low.prediction, high.prediction)
    raw_close = (result.forecast_low + result.forecast_high) / 2 if close is None else close.prediction
    result["raw_close"] = raw_close
    result["forecast_close"] = raw_close.clip(lower=result.forecast_low, upper=result.forecast_high)
    return result


def combined_metrics(data: pd.DataFrame) -> dict:
    report = {}
    reference = data.reference_usd
    for target in TARGETS:
        error = data[f"actual_{target}"] - data[f"forecast_{target}"]
        report[f"{target}_relative_mae"] = float((error.abs() / reference).mean())
        q = QUANTILES[target]
        report[f"{target}_relative_pinball"] = float((np.maximum(q * error, (q - 1) * error) / reference).mean())
    report["band_loss"] = report["low_relative_pinball"] + report["high_relative_pinball"]
    report["full_coverage"] = float(((data.actual_low >= data.forecast_low) & (data.actual_high <= data.forecast_high)).mean())
    report["width"] = float(((data.forecast_high - data.forecast_low) / reference).mean())
    report["crossing_rate"] = float((data.raw_low > data.raw_high).mean())
    report["close_clipped"] = float((data.raw_close != data.forecast_close).mean())
    report["raw_close_relative_mae"] = float(((data.raw_close - data.actual_close).abs() / reference).mean())
    change = data.forecast_close / reference - 1
    actual_change = data.actual_close / reference - 1
    calls = change.abs() > 1e-10
    report["direction_calls"] = float(calls.mean())
    report["direction_accuracy"] = float(((change > 0) == (actual_change > 0))[calls].mean()) if calls.any() else None
    ordered = data.sort_values(["origin", "lead"])
    predicted_step = ordered.groupby("origin").forecast_close.pct_change(fill_method=None)
    actual_step = ordered.groupby("origin").actual_close.pct_change(fill_method=None)
    valid = predicted_step.notna() & actual_step.notna()
    report["mean_abs_predicted_step"] = float(predicted_step[valid].abs().mean())
    report["mean_abs_actual_step"] = float(actual_step[valid].abs().mean())
    report["step_direction_accuracy"] = float(((predicted_step > 0) == (actual_step > 0))[valid & (predicted_step.abs() > 1e-10)].mean()) if (valid & (predicted_step.abs() > 1e-10)).any() else None
    report["n"] = len(data)
    return report


def run(folder: Path, output: Path, refit_days: int) -> None:
    output.mkdir(parents=True, exist_ok=True)
    features, btc, hashes = load_inputs(folder)
    end = btc.index.max() + pd.Timedelta(days=1)
    settings = {"data_sha256": hashes, "data_start": str(btc.index.min().date()), "cutoff": str(end.date()),
                "development_start": str(DEV_START.date()), "evaluation_start": str(TEST_START.date()),
                "refit_days": refit_days, "common_candidates": [asdict(c) for c in COMMON],
                "close_candidates": [asdict(c) for c in CLOSE_ONLY], "quantiles": QUANTILES}
    (output / "settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    all_scores, by_lead, combination_scores, winners = [], [], [], {}
    splits = {"development": (DEV_START, TEST_START), "evaluation": (TEST_START, end)}
    for scale in Scale:
        examples = make_examples(features, btc, scale)
        predictions = {}
        winners[scale.value] = {}
        for target in TARGETS:
            candidates = COMMON + (CLOSE_ONLY if target == "close" else ())
            ranking = []
            for candidate in candidates:
                started = perf_counter()
                for split, (start, stop) in splits.items():
                    result = walk(examples, target, candidate, start, stop, refit_days)
                    predictions[(target, candidate.name, split)] = result
                    summary = metrics(result, target).iloc[0].to_dict()
                    forlead = metrics(result, target, "lead")
                    by_lead.append(forlead.assign(scale=scale.value, target=target, candidate=candidate.name, split=split))
                    all_scores.append(dict(summary, scale=scale.value, target=target, candidate=candidate.name, split=split))
                    if split == "development":
                        primary = "relative_mae" if target == "close" else "relative_pinball"
                        ranking.append((summary[primary], candidate.name))
                print(f"{scale.value:5} {target:5} {candidate.name:24} {perf_counter()-started:.1f}s", flush=True)
            winners[scale.value][target] = min(ranking)[1]
        selected = winners[scale.value]
        for split in splits:
            get = lambda target, name: predictions[(target, name, split)]
            selected_rows = combine(get("low", selected["low"]), get("high", selected["high"]), get("close", selected["close"]))
            legacy = LEGACY_BANDS[scale.value]
            legacy_rows = combine(get("low", legacy), get("high", legacy))
            benchmark = combine(get("low", "empirical"), get("high", "empirical"), get("close", "persistence"))
            for name, rows in (("independent-selected", selected_rows), ("legacy-bands-midpoint", legacy_rows),
                               ("empirical-bands-persistence", benchmark)):
                combination_scores.append(dict(combined_metrics(rows), scale=scale.value, split=split, configuration=name))
                rows.assign(scale=scale.value, split=split, configuration=name).to_csv(
                    output / f"{scale.value}-{split}-{name}.csv.gz", index=False, compression="gzip")
        pd.DataFrame(all_scores).to_csv(output / "candidate-metrics.csv", index=False)
        pd.concat(by_lead, ignore_index=True).to_csv(output / "lead-metrics.csv", index=False)
        pd.DataFrame(combination_scores).to_csv(output / "configuration-metrics.csv", index=False)
        (output / "selected-models.json").write_text(json.dumps(winners, indent=2), encoding="utf-8")
        print(f"SELECTED {scale.value}: {selected}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--refit-days", type=int, default=180)
    args = parser.parse_args()
    if args.refit_days < 1:
        parser.error("--refit-days must be positive")
    run(args.data, args.output, args.refit_days)


if __name__ == "__main__":
    main()
