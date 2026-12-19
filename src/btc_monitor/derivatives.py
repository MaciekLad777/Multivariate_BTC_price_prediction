from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import pandas as pd
import requests

from .calendar import move_month
from .data import atomic_csv, http_session

BINANCE = "https://fapi.binance.com"
HISTORY = "https://data.binance.vision/data/futures/um"
DVOL = "https://www.deribit.com/api/v2/public/get_volatility_index_data"


def fetch_archive(session: requests.Session, path: str) -> pd.DataFrame | None:
    response = session.get(f"{HISTORY}/{path}", timeout=20)
    if response.status_code == 404:
        return None
    response.raise_for_status()
    with ZipFile(BytesIO(response.content)) as archive:
        with archive.open(archive.namelist()[0]) as source:
            return pd.read_csv(source)


def historical_interest(day: date) -> tuple[date, float | None]:
    with http_session() as session:
        metrics = fetch_archive(session, f"daily/metrics/BTCUSDT/BTCUSDT-metrics-{day}.zip")
    if metrics is None:
        return day, None
    observed = pd.to_datetime(metrics["create_time"])
    subset = metrics.loc[observed.dt.date == day].sort_values("create_time")
    if subset.empty:
        raise ValueError(f"No valid BTC open interest on {day}")
    return day, float(subset["sum_open_interest"].iloc[-1])


def funding_history(session: requests.Session, start: date, cutoff: date) -> pd.Series:
    records = []
    first = start
    while first < move_month(cutoff, 0):
        label = first.strftime("%Y-%m")
        data = fetch_archive(session, f"monthly/fundingRate/BTCUSDT/BTCUSDT-fundingRate-{label}.zip")
        if data is None:
            # Monthly archives may arrive a few days after month-end.
            break
        records.extend(zip(data["calc_time"], data["last_funding_rate"]))
        first = move_month(first, 1)
    if first < cutoff:
        response = session.get(f"{BINANCE}/fapi/v1/fundingRate", params={
            "symbol": "BTCUSDT", "startTime": pd.Timestamp(first, tz="UTC").value // 1_000_000,
            "endTime": pd.Timestamp(cutoff, tz="UTC").value // 1_000_000 - 1, "limit": 1_000,
        }, timeout=25)
        response.raise_for_status()
        live = response.json()
        if len(live) >= 1_000:
            raise ValueError("Funding API filled its page before covering the missing archive")
        records.extend((item["fundingTime"], item["fundingRate"]) for item in live)
    data = pd.DataFrame(records, columns=["time", "rate"]).drop_duplicates("time")
    data["day"] = pd.to_datetime(data["time"], unit="ms").dt.normalize()
    return data.assign(rate=pd.to_numeric(data["rate"])).groupby("day")["rate"].sum()


def refresh_interest(session: requests.Session, path: Path, start: date, cutoff: date) -> pd.Series:
    cached = (pd.read_csv(path, index_col="date", parse_dates=["date"]) if path.exists()
              else pd.DataFrame(columns=["open_interest"], index=pd.DatetimeIndex([], name="date")))
    # Current API covers recent days; obtain earlier observations from the official daily archives.
    first_recent = max(start, cutoff - timedelta(days=20))
    end_ms = pd.Timestamp(cutoff, tz="UTC").value // 1_000_000
    response = session.get(f"{BINANCE}/futures/data/openInterestHist", params={
        "symbol": "BTCUSDT", "period": "1d", "limit": 30, "endTime": end_ms,
    }, timeout=25)
    response.raise_for_status()
    recent = pd.DataFrame(response.json())
    recent["date"] = pd.to_datetime(recent["timestamp"], unit="ms").dt.normalize()
    recent = recent.set_index("date").loc[pd.Timestamp(first_recent):pd.Timestamp(cutoff - timedelta(days=1))]
    # The daily API timestamp is a snapshot at the start of its day; assign it
    # to the preceding day to match the historical end-of-day convention.
    recent.index -= pd.Timedelta(days=1)
    recent = recent.rename(columns={"sumOpenInterest": "open_interest"})[["open_interest"]].astype(float)
    needed = pd.date_range(start, first_recent - timedelta(days=1), inclusive="left").difference(cached.index)
    with ThreadPoolExecutor(max_workers=10) as pool:
        for day, value in pool.map(historical_interest, [stamp.date() for stamp in needed]):
            cached.loc[pd.Timestamp(day), "open_interest"] = value
    merged = pd.concat([cached, recent]).sort_index(kind="stable")
    merged = merged.loc[~merged.index.duplicated(keep="last")]
    atomic_csv(merged.rename_axis("date"), path)
    return merged["open_interest"].astype(float)


def volatility_history(session: requests.Session, start: date, cutoff: date) -> pd.Series:
    observations = []
    while start < cutoff:
        end = min(cutoff, start + timedelta(days=300))
        response = session.get(DVOL, params={
            "currency": "BTC", "resolution": "1D",
            "start_timestamp": pd.Timestamp(start, tz="UTC").value // 1_000_000,
            "end_timestamp": pd.Timestamp(end, tz="UTC").value // 1_000_000 - 1,
        }, timeout=25)
        response.raise_for_status()
        result = response.json()["result"]
        if result.get("continuation"):
            raise ValueError("Unexpected pagination in Deribit DVOL request")
        observations.extend((row[0], row[4]) for row in result["data"])
        start = end
    frame = pd.DataFrame(observations, columns=["day", "dvol"]).drop_duplicates("day")
    frame["day"] = pd.to_datetime(frame["day"], unit="ms").dt.normalize()
    return frame.set_index("day")["dvol"].astype(float)


def refresh_derivatives(session: requests.Session, path: Path, cutoff: date) -> pd.DataFrame:
    start = date(2024, 1, 1)
    cached = pd.read_csv(path, index_col="available_on", parse_dates=["available_on"]) if path.exists() else None
    refetch = start if cached is None else move_month(max(start, cutoff - timedelta(days=10)), 0)
    interest = refresh_interest(session, path.with_name("open-interest.csv"), start, cutoff)
    funding = funding_history(session, refetch, cutoff)
    dvol = volatility_history(session, refetch, cutoff)
    result = pd.concat([
        dvol.rename("derivatives_dvol"),
        funding.rename("derivatives_funding"),
        interest.pct_change(7, fill_method=None).rename("derivatives_open_interest_7d"),
    ], axis=1).sort_index()
    result.index = pd.DatetimeIndex(result.index + pd.Timedelta(days=2), name="available_on")
    if cached is not None:
        for column in result:
            result[column] = result[column].combine_first(cached[column])
    result = result.loc[:pd.Timestamp(cutoff)]
    for column in result:
        if result[column].dropna().empty or result[column].dropna().index.max().date() < cutoff - timedelta(days=4):
            raise ValueError(f"Stale derivatives series: {column}")
    atomic_csv(result, path)
    return result
