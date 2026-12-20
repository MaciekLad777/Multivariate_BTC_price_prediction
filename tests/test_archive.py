import json

import joblib
import pandas as pd
import pytest

from btc_monitor.archive import export_json, publish_run
from btc_monitor.calendar import Scale
from btc_monitor.dataset import make_examples, make_features
from btc_monitor.evaluation import training_rows
from btc_monitor.models import Experiment, fit_model
from test_evaluation import candles


def test_publish_is_idempotent_and_failed_run_keeps_archive(tmp_path):
    btc = candles()
    features = make_features(btc)
    cutoff = features.index.max()
    archive, export = tmp_path / "archive.sqlite3", tmp_path / "monitor.json"
    for scale in Scale:
        examples = make_examples(features, btc, scale)
        model = fit_model(training_rows(examples, cutoff), Experiment("baseline", "baseline"))
        joblib.dump({"model": model, "trained_as_of": str(cutoff.date()), "scale": scale.value},
                    tmp_path / f"model-{scale.value}.joblib")

    assert publish_run(features, btc, tmp_path, archive) == 14
    assert publish_run(features, btc, tmp_path, archive) == 14
    export_json(archive, export)
    snapshot = export.read_bytes()
    body = json.loads(snapshot)
    assert len(body["forecasts"]) == 14
    assert len(body["actuals"]) > 0
    assert body["latest_origin"] == str(cutoff.date())
    assert all(row["kind"] == "live" for row in body["forecasts"])
    assert all(pd.Timestamp(row["target_end"]) <= cutoff for row in body["actuals"])

    (tmp_path / "model-month.joblib").unlink()
    with pytest.raises(FileNotFoundError):
        publish_run(features, btc, tmp_path, archive)
    export_json(archive, export)
    assert export.read_bytes() == snapshot

def test_daily_does_not_replace_export_when_source_refresh_fails(tmp_path, monkeypatch):
    import sys

    from btc_monitor import __main__ as cli

    output = tmp_path / "public" / "monitor.json"
    output.parent.mkdir()
    output.write_text('{"latest_origin":"previous"}')

    def offline(*args):
        raise ConnectionError("simulated source outage")

    def unexpected(*args):
        pytest.fail("A failed refresh must not proceed to prediction or export")

    monkeypatch.setattr(cli, "serving_groups", lambda state: {"eth"})
    monkeypatch.setattr(cli, "refresh", offline)
    monkeypatch.setattr(cli, "inputs", unexpected)
    monkeypatch.setattr(cli, "export_json", unexpected)
    monkeypatch.setattr(sys, "argv", ["btc_monitor", "--state", str(tmp_path), "daily"])
    with pytest.raises(ConnectionError, match="simulated source outage"):
        cli.main()
    assert output.read_text() == '{"latest_origin":"previous"}'

def test_gru_round_trip_uses_saved_weights(tmp_path):
    import joblib

    from btc_monitor.models import fit_model

    pytest.importorskip("tensorflow")
    btc = candles()
    examples = make_examples(make_features(btc), btc, Scale.DAY)
    subset = training_rows(examples, pd.Timestamp("2023-08-01")).tail(256)
    config = Experiment("gru-smoke", "gru", gru_lookback=7, gru_units=4, gru_epochs=1)
    model = fit_model(subset, config)
    future = examples.tail(7)
    before = model.predict(future)
    artifact = tmp_path / "gru.joblib"
    joblib.dump(model, artifact)
    restored = joblib.load(artifact).predict(future)
    pd.testing.assert_frame_equal(before, restored)
    assert (restored["forecast_high"] >= restored["forecast_low"]).all()

def test_daily_refresh_only_uses_selected_model_groups(tmp_path, monkeypatch):
    from datetime import date
    from btc_monitor import __main__ as cli

    requested = []
    monkeypatch.setattr(cli, "refresh_candles", lambda session, symbol, *args: requested.append(symbol))
    monkeypatch.setattr(cli, "refresh_altcoins", lambda *args: requested.append("alt"))
    def unused(*args):
        pytest.fail("A source outside the serving model groups was requested")
    for name in ("refresh_market", "refresh_network", "refresh_altcoin_basket",
                 "refresh_sentiment", "refresh_derivatives", "refresh_macro", "refresh_fomc"):
        monkeypatch.setattr(cli, name, unused)
    cli.refresh(tmp_path, date(2026, 12, 19), True, {"eth", "alt"})
    assert requested == ["BTC-USD", "ETH-USD", "alt"]


def test_export_exposes_winning_benchmark_as_selected_backtest(tmp_path):
    from contextlib import closing
    from btc_monitor.archive import database

    archive = tmp_path / "archive.sqlite3"
    with closing(database(archive)) as conn, conn:
        for scale in ("day", "week"):
            conn.execute("INSERT INTO forecasts (kind, origin, scale, lead, target_start, target_end, lower_usd, upper_usd, model_version, trained_as_of, recorded_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                         ("backtest", "2025-01-01", scale, 1, "2025-01-02", "2025-01-03",
                          100, 110, "benchmark:hash", "2024-12-01", "2025-01-01"))
    metrics = tmp_path / "metrics.csv"
    pd.DataFrame([{"split": "holdout", "scale": "day", "experiment": "benchmark"},
                  {"split": "holdout", "scale": "week", "experiment": "benchmark"},
                  {"split": "holdout", "scale": "week", "experiment": "linear-btc"}]).to_csv(metrics, index=False)
    output = tmp_path / "monitor.json"
    export_json(archive, output, metrics)
    rows = json.loads(output.read_text())["forecasts"]
    assert {(row["scale"], row["model_version"]) for row in rows} == {
        ("day", "benchmark:hash"), ("day", "selected-benchmark:hash"), ("week", "benchmark:hash")}
    with closing(database(archive)) as conn:
        assert conn.execute("SELECT count(*) FROM forecasts").fetchone()[0] == 2


def test_export_uses_latest_live_version_per_issue_and_lead(tmp_path):
    from contextlib import closing
    from btc_monitor.archive import database

    archive = tmp_path / "archive.sqlite3"
    with closing(database(archive)) as conn, conn:
        for version, timestamp, low in (("old", "2026-01-01T01:00:00+00:00", 100),
                                         ("new", "2026-01-01T02:00:00+00:00", 101)):
            conn.execute("INSERT INTO forecasts (kind, origin, scale, lead, target_start, target_end, lower_usd, upper_usd, model_version, trained_as_of, recorded_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                         ("live", "2026-01-01", "day", 1, "2026-01-01", "2026-01-02", low, 110,
                          version, "2026-01-01", timestamp))
    output = tmp_path / "monitor.json"
    export_json(archive, output)
    assert [row["model_version"] for row in json.loads(output.read_text())["forecasts"]] == ["new"]
    with closing(database(archive)) as conn:
        assert conn.execute("SELECT count(*) FROM forecasts").fetchone()[0] == 2


def test_archive_migrates_and_exports_independent_close(tmp_path):
    import sqlite3
    from contextlib import closing
    from btc_monitor.archive import SCHEMA, database, import_backtests

    archive = tmp_path / 'archive.sqlite3'
    with closing(sqlite3.connect(archive)) as conn, conn:
        conn.executescript(SCHEMA)
        conn.execute('INSERT INTO forecasts VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)',
                     ('live', '2025-01-01', 'day', 1, '2025-01-01', '2025-01-02',
                      100, 120, 'old', '2025-01-01', '2025-01-01'))
    pd.DataFrame([{'origin': '2025-01-01', 'scale': 'day', 'lead': 1,
                   'target_start': '2025-01-01', 'target_end': '2025-01-02',
                   'forecast_low': 100, 'forecast_high': 120, 'forecast_close': 107,
                   'experiment': 'ridge-step', 'trained_as_of': '2025-01-01'}]).to_csv(
        tmp_path/'holdout-day-ridge-step.csv', index=False)
    assert import_backtests(tmp_path, archive, replace_existing=True) == 1
    assert import_backtests(tmp_path, archive, replace_existing=True) == 1
    output = tmp_path/'monitor.json'
    export_json(archive, output)
    records = {row['kind']: row for row in json.loads(output.read_text())['forecasts']}
    assert records['live']['midpoint_usd'] == 110
    assert records['backtest']['midpoint_usd'] == records['backtest']['forecast_close_usd'] == 107
    with closing(database(archive)) as conn:
        assert conn.execute('SELECT count(*) FROM forecasts').fetchone()[0] == 2
