from datetime import date, timedelta
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

COINBASE = "https://api.exchange.coinbase.com"
CANDLE_COLUMNS = ["date", "low", "high", "open", "close", "volume"]


def http_session() -> requests.Session:
    session = requests.Session()
    retries = Retry(total=4, backoff_factor=1, status_forcelist=(429, 500, 502, 503, 504))
    session.mount("https://", HTTPAdapter(max_retries=retries))
    return session


def fetch_candles(session: requests.Session, product: str, start: date, end: date) -> pd.DataFrame:
    """Get candles in [start, end), slicing requests below the provider limit."""
    rows = []
    cursor = start
    while cursor < end:
        stop = min(end, cursor + timedelta(days=295))
        response = session.get(
            f"{COINBASE}/products/{product}/candles",
            params={"granularity": 86400, "start": f"{cursor}T00:00:00Z", "end": f"{stop}T00:00:00Z"},
            timeout=30,
        )
        response.raise_for_status()
        page = pd.DataFrame(response.json(), columns=CANDLE_COLUMNS)
        page["date"] = pd.to_datetime(page["date"], unit="s")
        rows.append(page.loc[page["date"].between(pd.Timestamp(cursor), pd.Timestamp(stop), inclusive="left")])
        cursor = stop
    if not rows:
        return pd.DataFrame(columns=CANDLE_COLUMNS).set_index("date")
    return pd.concat(rows, ignore_index=True).set_index("date").sort_index()


def validate_candles(frame: pd.DataFrame, start: date, end: date) -> None:
    expected = pd.date_range(start, end, inclusive="left")
    if not frame.index.equals(expected):
        missing = expected.difference(frame.index)
        raise ValueError(f"Incomplete or duplicated candles. Missing UTC dates: {missing[:8].tolist()}")
    validate_candle_values(frame)


def validate_candle_values(frame: pd.DataFrame) -> None:
    prices = frame[["low", "high", "open", "close"]]
    if (
        not np.isfinite(frame.to_numpy(dtype=float)).all()
        or (prices <= 0).any().any()
        or (frame["volume"] < 0).any()
        or (frame["low"] > prices[["open", "close", "high"]].min(axis=1)).any()
        or (frame["high"] < prices[["open", "close", "low"]].max(axis=1)).any()
    ):
        raise ValueError("Invalid OHLCV values")


def atomic_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False, suffix=".tmp") as handle:
        temp = Path(handle.name)
    try:
        frame.to_csv(temp)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def refresh_candles(
    session: requests.Session, product: str, path: Path, start: date, end: date,
) -> pd.DataFrame:
    if start >= end:
        raise ValueError("Start must precede the exclusive cutoff")
    if path.exists():
        cached = pd.read_csv(path, index_col="date", parse_dates=["date"])
        cached = cached.loc[cached.index < pd.Timestamp(end)]
    else:
        cached = pd.DataFrame()
    if cached.empty or cached.index.min().date() > start:
        frame = fetch_candles(session, product, start, end)
    else:
        # Re-fetch three recent candles to absorb upstream corrections.
        resume = max(start, cached.index.max().date() - timedelta(days=2))
        recent = fetch_candles(session, product, resume, end)
        validate_candles(recent, resume, end)
        frame = pd.concat([cached.loc[cached.index < pd.Timestamp(resume)], recent])
        frame = frame.loc[frame.index >= pd.Timestamp(start)]
    validate_candles(frame, start, end)
    atomic_csv(frame, path)
    return frame
