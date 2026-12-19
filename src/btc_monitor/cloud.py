"""Cloud workflow backed by CoinLore's free daily market data API."""

import argparse
import hashlib
from datetime import datetime, timezone
from pathlib import Path
from time import sleep

import pandas as pd

from .archive import export_json, import_backtests, publish_run
from .data import atomic_csv, http_session, validate_candles
from .dataset import make_features
from .experiments import run_selection
from .state import active_model_run, activate_model_run, model_run

COINS = {"btc": 90, "eth": 80, "bnb": 2710, "bch": 2321, "doge": 2, "avax": 44883}
API = "https://api.coinlore.net/api/v2/coin/ohlcv/"


def refresh_prices(state: Path, cutoff: pd.Timestamp) -> dict[str, pd.DataFrame]:
    frames = {}
    with http_session() as session:
        for name, coin_id in COINS.items():
            response = session.get(API, params={"coin": coin_id, "limit": 365}, timeout=30)
            response.raise_for_status()
            fresh = pd.DataFrame(response.json()["data"])
            fresh.index = pd.to_datetime(fresh.pop("time"), utc=True).dt.tz_localize(None)
            fresh.index.name = "date"
            fresh = fresh[["low", "high", "open", "close", "volume"]].astype(float)
            fresh = fresh.loc[fresh.index < cutoff].sort_index()
            path = state / f"{name}.csv"
            if path.exists():
                cached = pd.read_csv(path, index_col="date", parse_dates=["date"])
                fresh = pd.concat([cached.loc[cached.index < fresh.index.min()], fresh]).sort_index()
            validate_candles(fresh, fresh.index.min().date(), cutoff.date())
            atomic_csv(fresh, path)
            frames[name] = fresh
            sleep(1.05)
    return frames


def forecast(state: Path, *, retrain: bool = False) -> None:
    cutoff = pd.Timestamp(datetime.now(timezone.utc).date())
    state.mkdir(parents=True, exist_ok=True)
    prices = refresh_prices(state, cutoff)
    btc = prices["btc"]
    # Aggregate source prices and volume use USD, with a conservative one-day availability lag.
    alt = pd.DataFrame({
        f"alt_{asset}_return_{days}": prices[asset]["close"].pct_change(days, fill_method=None)
        for asset in ("bnb", "bch", "doge", "avax") for days in (1, 7, 30)
    })
    alt.index += pd.Timedelta(days=1)
    alt.index.name = "available_on"
    features = make_features(btc, prices["eth"], (alt,))
    trained = retrain or not (state / "active-models.json").exists()
    if trained:
        # The free API initially supplies a year. Expand the evaluation windows as history accumulates.
        first = btc.index.min()
        if (cutoff - first).days < 350:
            raise ValueError("Insufficient history for the three forecast horizons")
        validation_start = max((first + pd.Timedelta(days=140)).to_period("M").start_time,
                               cutoff - pd.Timedelta(days=365*2))
        holdout_start = max(validation_start + pd.DateOffset(months=4), cutoff - pd.Timedelta(days=365))
        run = model_run(state)
        source_hashes = {f"{name}.csv": hashlib.sha256((state / f"{name}.csv").read_bytes()).hexdigest()
                         for name in prices}
        run_selection(features, btc, run, validation_start=str(validation_start.date()),
                      holdout_start=str(holdout_start.date()), holdout_end=str(cutoff.date()),
                      source_hashes=source_hashes, refit_days=90)
        activate_model_run(state, run)
    models = active_model_run(state)
    archive = state / "archive.sqlite3"
    count = publish_run(features, btc, models, archive)
    if count != 14:
        raise ValueError(f"Expected 14 forecasts, got {count}")
    import_backtests(models, archive, replace_existing=trained)
    export_json(archive, state / "public" / "monitor.json", models / "experiment-results.csv")
    print(f"Published {count} forecast targets for {cutoff.date()}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", required=True, type=Path)
    parser.add_argument("--retrain", action="store_true")
    args = parser.parse_args()
    forecast(args.state, retrain=args.retrain)


if __name__ == "__main__":
    main()
