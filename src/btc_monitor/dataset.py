from datetime import timedelta

import numpy as np
import pandas as pd

from .calendar import Scale, targets

BTC_FEATURES = (
    "return_1", "return_3", "return_7", "return_30", "volatility_7", "volatility_30",
    "range_1", "atr_14", "volume_ratio_30", "price_ratio_30",
)


def make_features(btc: pd.DataFrame, eth: pd.DataFrame | None = None,
                  releases: tuple[pd.DataFrame, ...] = ()) -> pd.DataFrame:
    """Index each feature row by the UTC day when it first may be used."""
    close = btc["close"]
    returns = np.log(close).diff()
    last_close = close.shift()
    true_range = pd.concat([
        btc["high"] - btc["low"], (btc["high"] - last_close).abs(), (btc["low"] - last_close).abs()
    ], axis=1).max(axis=1)
    features = pd.DataFrame({
        "reference_usd": close,
        "return_1": returns,
        "return_3": np.log(close).diff(3),
        "return_7": np.log(close).diff(7),
        "return_30": np.log(close).diff(30),
        "volatility_7": returns.rolling(7).std(),
        "volatility_30": returns.rolling(30).std(),
        "range_1": (btc["high"] - btc["low"]) / last_close,
        "atr_14": true_range.rolling(14).mean() / close,
        "volume_ratio_30": btc["volume"] / btc["volume"].rolling(30).median(),
        "price_ratio_30": close / close.rolling(30).mean(),
    })
    if eth is not None:
        eth_close = eth["close"].reindex(btc.index)
        for days in (1, 7, 30):
            features[f"eth_return_{days}"] = np.log(eth_close).diff(days)
            features[f"eth_relative_{days}"] = np.log(eth_close / close).diff(days)
    features.index += pd.Timedelta(days=1)
    features.index.name = "origin"
    # Dates of already mined halving blocks; a historical row never uses a future block.
    cycle_starts = pd.Series(
        pd.to_datetime(["2016-07-10", "2020-05-12", "2024-04-21"]),
        index=pd.to_datetime(["2016-07-10", "2020-05-12", "2024-04-21"]),
    )
    last_halving = cycle_starts.reindex(features.index, method="ffill")
    features["crypto_days_since_halving"] = (features.index - last_halving).dt.days.to_numpy()
    for release in releases:
        # A release printed on a date is eligible at the following midnight.
        # Each column must describe when the value became available, not when it was measured.
        available = pd.DataFrame({
            column: release[column].dropna().reindex(
                features.index, method="ffill", tolerance=pd.Timedelta(days=160 if column.startswith("macro_sep_") else 35),
            )
            for column in release
        })
        features = features.join(available)
    lagged = {
        f"lag_{lag}_{name}": features[name].shift(lag)
        for lag in range(1, 21)
        for name in BTC_FEATURES
    }
    features = features.join(pd.DataFrame(lagged, index=features.index))
    return features.replace([np.inf, -np.inf], np.nan).dropna(subset=list(BTC_FEATURES))


def make_examples(features: pd.DataFrame, btc: pd.DataFrame, scale: Scale) -> pd.DataFrame:
    rows = []
    actuals = {}
    cutoff = btc.index.max().date() + timedelta(days=1)
    for origin in features.index:
        for period in targets(origin.date(), scale):
            bounds = (period.start, period.end)
            if bounds not in actuals:
                actual = btc.loc[pd.Timestamp(period.start):pd.Timestamp(period.end - timedelta(days=1))]
                complete = period.end <= cutoff and len(actual) == (period.end - period.start).days
                actuals[bounds] = (
                    (actual["low"].min(), actual["high"].max(), actual["close"].iloc[-1])
                    if complete else (np.nan, np.nan, np.nan)
                )
            low, high, close = actuals[bounds]
            rows.append((origin, period.lead, pd.Timestamp(period.start), pd.Timestamp(period.end), low, high, close))
    examples = pd.DataFrame(rows, columns=["origin", "lead", "target_start", "target_end", "actual_low", "actual_high", "actual_close"])
    examples = examples.join(features, on="origin", validate="many_to_one")
    examples["days_until_start"] = (examples["target_start"] - examples["origin"]).dt.days
    for side in ("low", "high", "close"):
        examples[f"label_{side}"] = np.log(examples[f"actual_{side}"] / examples["reference_usd"])
    return examples
