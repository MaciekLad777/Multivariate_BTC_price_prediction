from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, timedelta
from io import StringIO
from pathlib import Path

import pandas as pd
import requests

from .calendar import move_month
from .data import atomic_csv, http_session

FEAR_AND_GREED = "https://api.alternative.me/fng/"
ALFRED = "https://alfred.stlouisfed.org/graph/alfredgraph.csv"
MACRO_SERIES = ("DFF", "DGS10", "VIXCLS", "DTWEXBGS", "CPIAUCSL", "UNRATE", "JTSJOL")


def refresh_sentiment(session: requests.Session, path: Path, cutoff: date) -> pd.DataFrame:
    response = session.get(FEAR_AND_GREED, params={"limit": 0}, timeout=30)
    response.raise_for_status()
    rows = pd.DataFrame(response.json()["data"])
    observed = pd.to_datetime(rows["timestamp"].astype("int64"), unit="s").dt.normalize()
    # Respect the publication day even if a historical payload gives midnight as the timestamp.
    rows = pd.DataFrame({"sentiment_fng": rows["value"].astype(float)})
    rows.index = pd.DatetimeIndex(observed + pd.Timedelta(days=1), name="available_on")
    rows = rows.sort_index().loc[:pd.Timestamp(cutoff)]
    if not rows.index.is_unique or not rows["sentiment_fng"].between(0, 100).all():
        raise ValueError("Invalid Fear & Greed history")
    if rows.empty or rows.index.max().date() < cutoff - timedelta(days=2):
        raise ValueError("Fear & Greed source is stale")
    atomic_csv(rows, path)
    return rows


def macro_vintages(series: str, days: list[date]) -> dict[date, float]:
    # The export accepts parallel lists of series IDs and vintage dates.
    vintages = [day - timedelta(days=1) for day in days]
    with http_session() as session:
        response = session.get(ALFRED, params={
            "id": ",".join(series for _ in days),
            "vintage_date": ",".join(day.isoformat() for day in vintages),
        }, timeout=40)
        response.raise_for_status()
    raw = pd.read_csv(StringIO(response.text), index_col=0, parse_dates=True).sort_index()
    values = {}
    for available, vintage in zip(days, vintages):
        column = f"{series}_{vintage:%Y%m%d}"
        if column not in raw:
            raise ValueError(f"ALFRED missing vintage column {column}")
        observations = pd.to_numeric(raw.loc[:pd.Timestamp(vintage), column], errors="coerce").dropna()
        if observations.empty:
            raise ValueError(f"ALFRED returned no observations for {series} on {vintage}")
        value = observations.iloc[-1]
        if series == "CPIAUCSL":
            previous_year = observations.copy()
            previous_year.index += pd.DateOffset(years=1)
            inflation = (100 * (observations / previous_year - 1)).dropna()
            value = inflation.iloc[-1] if not inflation.empty else float("nan")
        values[available] = float(value)
    return values


def refresh_macro(path: Path, start: date, cutoff: date, series_list: tuple[str, ...] = MACRO_SERIES) -> pd.DataFrame:
    """Fetch one since-published macro snapshot per month, with immutable vintage keys."""
    archive = (pd.read_csv(path, index_col="available_on", parse_dates=["available_on"])
               if path.exists() else pd.DataFrame(index=pd.DatetimeIndex([], name="available_on")))
    wanted = pd.date_range(move_month(start, 0), cutoff, freq="MS")
    missing = wanted.difference(archive.index)
    failures = []
    with ThreadPoolExecutor(max_workers=len(series_list)) as executor:
        for index in range(0, len(missing), 12):
            days = [stamp.date() for stamp in missing[index:index + 12]]
            futures = {executor.submit(macro_vintages, series, days): series for series in series_list}
            values = {}
            for future in as_completed(futures):
                series = futures[future]
                try:
                    values[f"macro_{series.lower()}"] = future.result()
                except (requests.RequestException, ValueError) as error:
                    failures.append(f"{series} {days[0]} through {days[-1]}: {error}")
            if len(values) == len(series_list):
                batch = pd.DataFrame(values)
                batch.index = pd.DatetimeIndex(batch.index, name="available_on")
                archive = pd.concat([archive, batch]).sort_index()
                atomic_csv(archive, path)
                print(f"ALFRED: saved {len(archive)} monthly snapshots", flush=True)
    if failures:
        raise ValueError("ALFRED refresh errors: " + "; ".join(failures[:5]))
    return archive.loc[:pd.Timestamp(cutoff)]

COIN_METRICS = "https://community-api.coinmetrics.io/v4/timeseries/asset-metrics"


def refresh_network(session: requests.Session, path: Path, start: date, cutoff: date) -> pd.DataFrame:
    fields = {"CapMrktCurUSD": "crypto_btc_cap", "HashRate": "crypto_hash_rate",
              "TxCnt": "crypto_tx_count", "AdrActCnt": "crypto_active_addresses"}
    cached = pd.read_csv(path, index_col="available_on", parse_dates=["available_on"]) if path.exists() else None
    if cached is not None:
        cached = cached.loc[:pd.Timestamp(cutoff)]
    start_time = start if cached is None or cached.empty else max(start, cached.index.max().date() - timedelta(days=4))
    url, params = COIN_METRICS, {
        "assets": "btc", "metrics": ",".join(fields), "frequency": "1d",
        "start_time": start_time.isoformat(), "end_time": (cutoff - timedelta(days=1)).isoformat(),
        "page_size": 1000, "sort": "time",
    }
    rows = []
    while url:
        response = session.get(url, params=params, timeout=30)
        response.raise_for_status()
        payload = response.json()
        rows.extend(payload["data"])
        url, params = payload.get("next_page_url"), None
    if not rows:
        raise ValueError("Coin Metrics returned no Bitcoin network history")
    data = pd.DataFrame(rows)
    observed = pd.to_datetime(data["time"], utc=True).dt.tz_localize(None).dt.normalize()
    # Metrics summarize a UTC day; allow a full additional day for posting.
    data = data[list(fields)].rename(columns=fields).apply(pd.to_numeric, errors="coerce")
    data.index = pd.DatetimeIndex(observed + pd.Timedelta(days=2), name="available_on")
    data = pd.concat([cached, data]).sort_index(kind="stable").loc[:pd.Timestamp(cutoff)]
    data = data.loc[~data.index.duplicated(keep="last")]
    if data.empty or data.index.max().date() < cutoff - timedelta(days=3):
        raise ValueError("Coin Metrics source is stale")
    atomic_csv(data, path)
    return data

NASDAQ = "https://api.nasdaq.com/api/quote/COMP/historical"
GOLD = "https://crystalballmarkets.com/markets/data/xauusd-since-1999.csv"


def refresh_market(session: requests.Session, path: Path, cutoff: date) -> pd.DataFrame:
    nasdaq = session.get(NASDAQ, params={
        "assetclass": "index", "fromdate": "2020-01-01",
        "todate": (cutoff - timedelta(days=1)).isoformat(), "limit": 5000,
    }, headers={"User-Agent": "Mozilla/5.0", "Accept": "application/json"}, timeout=30)
    nasdaq.raise_for_status()
    rows = pd.DataFrame(nasdaq.json()["data"]["tradesTable"]["rows"])
    equity = pd.Series(
        rows["close"].str.replace(",", "", regex=False).astype(float).to_numpy(),
        index=pd.to_datetime(rows["date"], format="%m/%d/%Y"),
    )
    gold = session.get(GOLD, timeout=30)
    gold.raise_for_status()
    gold_series = pd.read_csv(StringIO(gold.text), parse_dates=["Date"], index_col="Date")["Rate"]
    signals = []
    for name, series in (("nasdaq", equity), ("gold", gold_series)):
        series = series.sort_index().loc[:pd.Timestamp(cutoff - timedelta(days=1))]
        series = series.loc[~series.index.duplicated(keep="last")]
        if series.empty or series.index.max().date() < cutoff - timedelta(days=9):
            raise ValueError(f"{name} source is stale")
        changes = pd.DataFrame({f"market_{name}_change_{window}": series.pct_change(window) for window in (5, 20)})
        changes.index = pd.DatetimeIndex(changes.index + pd.Timedelta(days=1), name="available_on")
        signals.append(changes)
    data = pd.concat(signals, axis=1).sort_index()
    atomic_csv(data, path)
    return data


def asset_panel(session, assets, metric, start, cutoff):
    url, params = COIN_METRICS, {
        "assets": ",".join(assets), "metrics": metric, "frequency": "1d",
        "start_time": start, "end_time": (cutoff - timedelta(days=1)).isoformat(),
        "page_size": 1000, "sort": "time",
    }
    rows = []
    while url:
        response = session.get(url, params=params, timeout=30)
        response.raise_for_status()
        payload = response.json()
        rows.extend(payload["data"])
        url, params = payload.get("next_page_url"), None
    data = pd.DataFrame(rows)
    data[metric] = pd.to_numeric(data[metric], errors="coerce")
    data["time"] = pd.to_datetime(data["time"], utc=True).dt.tz_localize(None).dt.normalize()
    panel = data.pivot(index="time", columns="asset", values=metric).reindex(columns=list(assets))
    return panel.sort_index().reindex(pd.date_range(panel.index.min(), panel.index.max()))


def refresh_altcoins(session: requests.Session, path: Path, cutoff: date) -> pd.DataFrame:
    assets = ("bnb", "bch", "doge", "avax")
    prices = asset_panel(session, assets, "PriceUSD", "2020-01-01", cutoff)
    output = pd.DataFrame({
        f"alt_{asset}_return_{days}": prices[asset].pct_change(days, fill_method=None)
        for asset in assets for days in (1, 7, 30)
    })
    output.index = pd.DatetimeIndex(output.index + pd.Timedelta(days=2), name="available_on")
    output = output.loc[:pd.Timestamp(cutoff)]
    for column in output:
        if output[column].dropna().empty or output[column].dropna().index.max().date() < cutoff - timedelta(days=3):
            raise ValueError(f"Stale alternative cryptocurrency series: {column}")
    atomic_csv(output, path)
    return output


def refresh_altcoin_basket(session: requests.Session, path: Path, cutoff: date) -> pd.DataFrame:
    assets = ("btc", "bch", "doge", "ltc", "xrp")
    cap = asset_panel(session, assets, "CapMrktCurUSD", "2020-01-01", cutoff)
    basket = cap[list(assets[1:])].sum(axis=1, min_count=4)
    output = pd.DataFrame({"crypto_altcoin_basket": basket, "crypto_btc_to_altcoins": cap["btc"] / basket})
    output.index = pd.DatetimeIndex(output.index + pd.Timedelta(days=2), name="available_on")
    output = output.loc[:pd.Timestamp(cutoff)]
    if output.empty or output.dropna().index.max().date() < cutoff - timedelta(days=3):
        raise ValueError("Coin Metrics altcoin basket is stale")
    atomic_csv(output, path)
    return output

FOMC_ROOT = "https://www.federalreserve.gov/monetarypolicy"


def refresh_fomc(session: requests.Session, path: Path, cutoff: date) -> pd.DataFrame:
    import re
    from html import unescape

    cached = (pd.read_csv(path, index_col="available_on", parse_dates=["available_on"])
              if path.exists() else pd.DataFrame())
    page = session.get(f"{FOMC_ROOT}/fomccalendars.htm", timeout=30)
    page.raise_for_status()
    names = {
        pd.to_datetime(match, format="%Y%m%d").date(): f"fomcprojtabl{match}.htm"
        for match in re.findall(r"fomcprojtabl(\d{8})\.htm", page.text)
    }
    cached_days = set(cached.index.date) if not cached.empty else set()
    rows = []
    for day, name in sorted(names.items()):
        available = day + timedelta(days=1)
        if available > cutoff or available in cached_days:
            continue
        response = session.get(f"{FOMC_ROOT}/{name}", timeout=30)
        response.raise_for_status()
        matches = re.findall(r"<tr\b[^>]*>.*?</tr>", response.content.decode("utf-8"), flags=re.I | re.S)
        for row in matches:
            label = unescape(re.sub(r"<[^>]+>", " ", row))
            if not re.match(r"\s*Federal funds rate\s", label, flags=re.I):
                continue
            values = [unescape(re.sub(r"<[^>]+>", "", cell)).strip()
                      for cell in re.findall(r"<td(?:\s[^>]*)?>(.*?)</td>", row, flags=re.I | re.S)]
            numeric = [float(value) for value in values if re.fullmatch(r"\d+(?:\.\d+)?", value)]
            if len(numeric) < 3:
                raise ValueError(f"Unable to parse federal funds rate medians: {day}")
            rows.append((pd.Timestamp(available), numeric[0], numeric[1], numeric[2]))
            break
        else:
            raise ValueError(f"FOMC projection table missing for {day}")
    newly = pd.DataFrame(rows, columns=["available_on", "macro_sep_current", "macro_sep_next", "macro_sep_year_2"])
    data = pd.concat([cached, newly.set_index("available_on")]).sort_index()
    data.index = pd.DatetimeIndex(data.index, name="available_on")
    if data.empty or data.index.max().date() < cutoff - timedelta(days=160):
        raise ValueError("Federal Reserve projection history is stale")
    atomic_csv(data, path)
    return data
