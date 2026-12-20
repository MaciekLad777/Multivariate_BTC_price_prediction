"""Cloud workflow backed by CoinLore's free daily market data API."""

import argparse
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from time import sleep

import pandas as pd

from .archive import export_json, import_backtests, publish_run
from .data import atomic_csv, http_session, validate_candles, validate_candle_values
from .dataset import make_features
from .movement import CONFIGS, MODEL_VERSION, enrich
from .movement_training import run_movement_training, scheduled_cutoff
from .state import active_model_run, activate_model_run, model_run

COINS = {"btc": 90, "eth": 80, "bnb": 2710, "bch": 2321, "doge": 2, "avax": 44883}
SLUGS = {"btc": "bitcoin", "eth": "ethereum", "bnb": "binance-coin", "bch": "bitcoin-cash", "doge": "dogecoin", "avax": "avalanche"}
API = "https://api.coinlore.net/api/v2/coin/ohlcv/"
HISTORY_START = pd.Timestamp("2021-01-01")
VALIDATION_START = "2022-01-01"
HOLDOUT_START = "2023-01-01"
COLUMNS = ["low", "high", "open", "close", "volume"]


def validate_price_history(frame: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp, *, required: bool) -> None:
    if required:
        validate_candles(frame, start.date(), end.date())
        return
    expected = pd.date_range(start, end, inclusive="left")
    if frame.empty or not frame.index.is_unique or not frame.index.isin(expected).all():
        raise ValueError("Invalid dates in auxiliary coin history")
    validate_candle_values(frame)


def historical_prices(session, slug: str, start: pd.Timestamp, end: pd.Timestamp, *, required: bool) -> pd.DataFrame:
    """Download exact OHLCV values from CoinLore's public historical table in yearly slices."""
    pages = []
    cursor = start
    while cursor < end:
        stop = min(end, cursor + pd.DateOffset(years=1))
        url = f"https://www.coinlore.com/coin/{slug}/historical-data/{cursor.value // 10**9}/{stop.value // 10**9}"
        response = session.get(url, timeout=60)
        response.raise_for_status()
        table = re.search(r'<table\b[^>]*\bid="ohlc"[^>]*>.*?<tbody>(.*?)</tbody>', response.text, re.S)
        if table is None:
            raise ValueError(f"Missing CoinLore historical table for {slug}: {cursor.date()}")
        rows = []
        for row in re.findall(r'<tr\b[^>]*>(.*?)</tr>', table.group(1), re.S):
            values = re.findall(r'<td\b[^>]*\bdata-sort="([^"]+)"', row)
            if len(values) != 8:
                raise ValueError(f"Unexpected CoinLore historical row for {slug}: {cursor.date()}")
            timestamp, opening, high, low, close, volume, _, _ = values
            rows.append((pd.to_datetime(int(timestamp), unit="s"), float(low), float(high), float(opening), float(close), float(volume)))
        page = pd.DataFrame(rows, columns=["date", *COLUMNS]).set_index("date").sort_index()
        page = page.loc[(page.index >= cursor) & (page.index < stop)]
        validate_price_history(page, cursor, stop, required=required)
        pages.append(page)
        cursor = stop
        sleep(1.05)
    return pd.concat(pages) if pages else pd.DataFrame(columns=COLUMNS, index=pd.DatetimeIndex([], name="date"))


def refresh_prices(state: Path, cutoff: pd.Timestamp) -> dict[str, pd.DataFrame]:
    frames = {}
    with http_session() as session:
        for name, coin_id in COINS.items():
            response = session.get(API, params={"coin": coin_id, "limit": 365}, timeout=30)
            response.raise_for_status()
            fresh = pd.DataFrame(response.json()["data"])
            fresh.index = pd.to_datetime(fresh.pop("time"), utc=True).dt.tz_localize(None)
            fresh.index.name = "date"
            fresh = fresh[COLUMNS].astype(float)
            fresh = fresh.loc[fresh.index < cutoff].sort_index()
            if fresh.empty:
                raise ValueError(f'No completed candles returned for {name}')
            path = state / f"{name}.csv"
            if path.exists():
                cached = pd.read_csv(path, index_col="date", parse_dates=["date"])
                fresh = pd.concat([cached.loc[~cached.index.isin(fresh.index) & (cached.index < cutoff)], fresh]).sort_index()
            if fresh.index.min() > HISTORY_START:
                history = historical_prices(session, SLUGS[name], HISTORY_START, fresh.index.min(), required=name == "btc")
                fresh = pd.concat([history, fresh]).sort_index()
            if name == 'btc':
                available_cutoff = fresh.index.max() + pd.Timedelta(days=1)
                if cutoff - available_cutoff > pd.Timedelta(days=1):
                    raise ValueError(f'BTC source is stale: latest completed candle {fresh.index.max().date()}')
                if available_cutoff < cutoff:
                    print(f'Latest complete BTC information cutoff: {available_cutoff.date()} (provider lag)', flush=True)
                    cutoff = available_cutoff
            fresh = fresh.loc[fresh.index < cutoff]
            validate_price_history(fresh, HISTORY_START, cutoff, required=name == "btc")
            atomic_csv(fresh, path)
            frames[name] = fresh.reindex(pd.date_range(HISTORY_START, cutoff, inclusive="left", name="date"))
            sleep(1.05)
    return frames


def forecast(state: Path, *, retrain: bool = False) -> None:
    cutoff = pd.Timestamp(datetime.now(timezone.utc).date())
    state.mkdir(parents=True, exist_ok=True)
    prices = refresh_prices(state, cutoff)
    btc = prices["btc"]
    cutoff = btc.index.max() + pd.Timedelta(days=1)
    # Aggregate source prices and volume use USD, with a conservative one-day availability lag.
    alt = pd.DataFrame({
        f"alt_{asset}_return_{days}": prices[asset]["close"].pct_change(days, fill_method=None)
        for asset in ("bnb", "bch", "doge", "avax") for days in (1, 7, 30)
    })
    alt.index += pd.Timedelta(days=1)
    alt.index.name = "available_on"
    features = enrich(make_features(btc, prices["eth"], (alt,)), btc)
    pointer = state / "active-models.json"
    needs_history = not pointer.exists()
    if pointer.exists():
        settings = active_model_run(state) / "experiment-settings.json"
        previous = json.loads(settings.read_text(encoding="utf-8"))
        needs_history = (previous.get('model_version') != MODEL_VERSION or previous.get('holdout_start') != HOLDOUT_START
                         or any(pd.Timestamp(previous['training_cutoff']) < scheduled_cutoff(cutoff, config.refit_days)
                                for config in CONFIGS.values()))
    trained = retrain or needs_history
    if trained:
        run = model_run(state)
        source_hashes = {f"{name}.csv": hashlib.sha256((state / f"{name}.csv").read_bytes()).hexdigest()
                         for name in prices}
        run_movement_training(features, btc, run, holdout_start=HOLDOUT_START, source_hashes=source_hashes)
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
