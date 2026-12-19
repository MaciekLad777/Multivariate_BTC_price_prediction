import argparse
import hashlib
from datetime import date, datetime, timezone
from pathlib import Path

import joblib
import pandas as pd

from .calendar import Scale
from .archive import export_json, import_backtests, publish_run
from .data import http_session, refresh_candles
from .dataset import make_features
from .derivatives import refresh_derivatives
from .experiments import run_selection
from .signals import refresh_altcoin_basket, refresh_altcoins, refresh_fomc, refresh_macro, refresh_market, refresh_network, refresh_sentiment
from .state import activate_model_run, active_model_run, model_run


SOURCE_GROUPS = {
    "sentiment.csv": "sentiment",
    "network.csv": "crypto",
    "altcoin-basket.csv": "crypto",
    "altcoin-prices.csv": "alt",
    "market.csv": "market",
    "derivatives.csv": "derivatives",
    "macro-vintages.csv": "macro",
    "fomc.csv": "macro",
    "philadelphia-fed.csv": "macro",
}


def serving_groups(state: Path) -> set[str]:
    run = active_model_run(state)
    groups = set()
    for scale in Scale:
        model = joblib.load(run / f"model-{scale.value}.joblib")["model"]
        groups.update(model.config.groups)
    return groups


def refresh(state: Path, cutoff: date, include_macro: bool,
            groups: set[str] | None = None) -> None:
    def needed(group: str) -> bool:
        return groups is None or group in groups

    with http_session() as session:
        refresh_candles(session, "BTC-USD", state / "btc-usd.csv", date(2017, 1, 1), cutoff)
        if needed("eth"):
            refresh_candles(session, "ETH-USD", state / "eth-usd.csv", date(2018, 1, 1), cutoff)
        if needed("sentiment"):
            refresh_sentiment(session, state / "sentiment.csv", cutoff)
        if needed("crypto"):
            refresh_network(session, state / "network.csv", date(2017, 1, 1), cutoff)
            refresh_altcoin_basket(session, state / "altcoin-basket.csv", cutoff)
        if needed("alt"):
            refresh_altcoins(session, state / "altcoin-prices.csv", cutoff)
        if needed("market"):
            refresh_market(session, state / "market.csv", cutoff)
        if needed("derivatives"):
            refresh_derivatives(session, state / "derivatives.csv", cutoff)
        if include_macro and needed("macro"):
            refresh_macro(state / "macro-vintages.csv", date(2020, 1, 1), cutoff)
            refresh_fomc(session, state / "fomc.csv", cutoff)
            refresh_macro(
                state / "philadelphia-fed.csv", date(2020, 1, 1), cutoff,
                ("GACDFSA066MSFRBPHI", "GABNDIF066MSFRBPHI"),
            )


def inputs(state: Path, cutoff: date, include_macro: bool, groups: set[str] | None = None):
    btc = pd.read_csv(state / "btc-usd.csv", index_col="date", parse_dates=["date"]).loc[
        lambda frame: frame.index < pd.Timestamp(cutoff)
    ]
    eth = None
    if groups is None or "eth" in groups:
        eth = pd.read_csv(state / "eth-usd.csv", index_col="date", parse_dates=["date"])
    sources = [
        name for name, group in SOURCE_GROUPS.items()
        if (include_macro or group != "macro") and (groups is None or group in groups)
    ]
    releases = tuple(
        pd.read_csv(state / name, index_col="available_on", parse_dates=["available_on"])
        for name in sources
    )
    features = make_features(btc, eth, releases)
    for column in features.columns:
        if column.startswith("crypto_") and column != "crypto_days_since_halving":
            features[column] = features[column].where(features[column] > 0).pct_change(30, fill_method=None)
    if features.index.max() != pd.Timestamp(cutoff):
        raise ValueError(f"No valid BTC feature row at requested cutoff {cutoff}")
    return features, btc


def main():
    parser = argparse.ArgumentParser(description="BTC/USD forecast training and publication")
    parser.add_argument("--state", default=Path("state"), type=Path)
    parser.add_argument("--cutoff", default=datetime.now(timezone.utc).date(), type=date.fromisoformat)
    parser.add_argument("--without-macro", action="store_true")
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("refresh")
    train = actions.add_parser("train")
    train.add_argument("--validation-start", default="2024-01-01")
    train.add_argument("--holdout-start", default="2025-01-01")
    train.add_argument("--holdout-end", default="2026-09-01")
    train.add_argument("--without-gru", action="store_true")
    actions.add_parser("forecast")
    actions.add_parser("export")
    actions.add_parser("daily")
    args = parser.parse_args()
    state = args.state
    archive = state / "archive.sqlite3"
    if args.cutoff > datetime.now(timezone.utc).date():
        parser.error("Cutoff cannot be in the future")
    groups = serving_groups(state) if args.action in ("daily", "forecast") else None
    if groups is not None and args.without_macro and "macro" in groups:
        parser.error("The active models require macroeconomic data")
    if args.action in ("refresh", "daily"):
        if groups is not None:
            print("Refreshing serving inputs: BTC" + (", " + ", ".join(sorted(groups)) if groups else ""), flush=True)
        refresh(state, args.cutoff, not args.without_macro, groups)
    if args.action in ("train", "forecast", "daily"):
        features, btc = inputs(state, args.cutoff, not args.without_macro, groups)
        if args.action == "train":
            source_files = ("btc-usd.csv", "eth-usd.csv", "sentiment.csv", "network.csv", "altcoin-basket.csv", "altcoin-prices.csv", "market.csv", "derivatives.csv")
            if not args.without_macro:
                source_files += ("macro-vintages.csv", "fomc.csv", "philadelphia-fed.csv")
            source_hashes = {name: hashlib.sha256((state / name).read_bytes()).hexdigest() for name in source_files}
            run = model_run(state)
            run_selection(
                features, btc, run, validation_start=args.validation_start,
                holdout_start=args.holdout_start, holdout_end=args.holdout_end,
                include_gru=not args.without_gru, source_hashes=source_hashes,
            )
            activate_model_run(state, run)
        else:
            kind = "live" if args.cutoff == datetime.now(timezone.utc).date() else "replay"
            count = publish_run(features, btc, active_model_run(state), archive, kind=kind)
            print(f"Archived {count} forecast targets for {args.cutoff}")
    if args.action in ("export", "daily"):
        models = active_model_run(state)
        results = models / "experiment-results.csv"
        import_backtests(models, archive)
        export_json(archive, state / "public" / "monitor.json", results if results.exists() else None)


if __name__ == "__main__":
    main()
