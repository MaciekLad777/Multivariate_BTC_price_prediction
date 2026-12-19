from contextlib import closing
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile
import hashlib
import json
import sqlite3

import joblib
import pandas as pd

from .calendar import Scale
from .dataset import make_examples

SCHEMA = """
CREATE TABLE IF NOT EXISTS forecasts (
  kind TEXT NOT NULL CHECK(kind IN ('live', 'backtest', 'replay')),
  origin TEXT NOT NULL,
  scale TEXT NOT NULL,
  lead INTEGER NOT NULL,
  target_start TEXT NOT NULL,
  target_end TEXT NOT NULL,
  lower_usd REAL NOT NULL,
  upper_usd REAL NOT NULL CHECK(upper_usd >= lower_usd),
  model_version TEXT NOT NULL,
  trained_as_of TEXT NOT NULL,
  recorded_at TEXT NOT NULL,
  PRIMARY KEY (kind, origin, scale, lead, model_version)
);
CREATE TABLE IF NOT EXISTS actuals (
  scale TEXT NOT NULL,
  target_start TEXT NOT NULL,
  target_end TEXT NOT NULL,
  lower_usd REAL NOT NULL,
  upper_usd REAL NOT NULL,
  close_usd REAL NOT NULL,
  PRIMARY KEY (scale, target_start, target_end)
);
"""


def database(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA)
    return conn


def publish_run(features: pd.DataFrame, btc: pd.DataFrame, models: Path, archive: Path,
                *, kind: str = "live") -> int:
    if kind not in {"live", "replay"}:
        raise ValueError(f"Unexpected forecast kind: {kind}")
    cutoff = features.index.max()
    recorded = datetime.now(timezone.utc).isoformat()
    forecasts = []
    actuals = []
    for scale in Scale:
        artifact = models / f"model-{scale.value}.joblib"
        payload = artifact.read_bytes()
        from io import BytesIO
        bundle = joblib.load(BytesIO(payload))
        if bundle["scale"] != scale.value or pd.Timestamp(bundle["trained_as_of"]) > cutoff:
            raise ValueError(f"Model metadata incompatible with {scale.value} forecast cutoff")
        version = hashlib.sha256(payload).hexdigest()
        examples = make_examples(features, btc, scale)
        current = examples.loc[examples["origin"] == cutoff]
        bands = current.join(bundle["model"].predict(current))
        for row in bands.itertuples():
            forecasts.append((
                kind, cutoff.date().isoformat(), scale.value, row.lead,
                row.target_start.date().isoformat(), row.target_end.date().isoformat(),
                float(row.forecast_low), float(row.forecast_high), version,
                bundle["trained_as_of"], recorded,
            ))
        completed = examples.dropna(subset=["actual_low", "actual_high"]).drop_duplicates("target_start")
        for row in completed.itertuples():
            last_day = row.target_end - pd.Timedelta(days=1)
            actuals.append((
                scale.value, row.target_start.date().isoformat(), row.target_end.date().isoformat(),
                float(row.actual_low), float(row.actual_high), float(btc.at[last_day, "close"]),
            ))
    with closing(database(archive)) as conn, conn:
        conn.executemany("INSERT OR IGNORE INTO forecasts VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", forecasts)
        conn.executemany(
            """INSERT INTO actuals VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT DO UPDATE SET
               lower_usd=excluded.lower_usd, upper_usd=excluded.upper_usd, close_usd=excluded.close_usd""",
            actuals,
        )
    return len(forecasts)


def export_json(archive: Path, output: Path, results: Path | None = None) -> None:
    with closing(database(archive)) as conn, conn:
        conn.execute("BEGIN")
        forecasts = [dict(row) for row in conn.execute(
            """SELECT *, (lower_usd+upper_usd)/2 AS midpoint_usd FROM forecasts AS f
               WHERE kind != 'live' OR NOT EXISTS (
                 SELECT 1 FROM forecasts AS newer
                 WHERE newer.kind = 'live' AND newer.origin = f.origin
                   AND newer.scale = f.scale AND newer.lead = f.lead
                   AND (newer.recorded_at > f.recorded_at OR
                        (newer.recorded_at = f.recorded_at AND newer.model_version > f.model_version))
               ) ORDER BY origin, scale, lead"""
        )]
        actuals = [dict(row) for row in conn.execute("SELECT * FROM actuals ORDER BY target_start, scale")]
    latest_origin = max((row["origin"] for row in forecasts if row["kind"] == "live"), default=None)
    metrics = [] if results is None else json.loads(pd.read_csv(results).to_json(orient="records"))
    # The report offers distinct selected-model and benchmark views. When the
    # benchmark itself wins selection, expose those same holdout forecasts in
    # both views without duplicating rows in the canonical SQLite archive.
    holdout_models = {}
    for metric in metrics:
        if metric["split"] == "holdout":
            holdout_models.setdefault(metric["scale"], set()).add(metric["experiment"])
    selected_benchmark = [
        dict(row, model_version="selected-" + row["model_version"])
        for row in forecasts
        if row["kind"] == "backtest"
        and row["model_version"].startswith("benchmark:")
        and holdout_models.get(row["scale"]) == {"benchmark"}
    ]
    forecasts.extend(selected_benchmark)
    body = {"schema_version": 1, "currency": "USD", "timezone": "UTC", "latest_origin": latest_origin,
            "forecasts": forecasts, "actuals": actuals, "metrics": metrics}
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, delete=False, suffix=".tmp") as handle:
        temp = Path(handle.name)
    try:
        temp.write_text(json.dumps(body, separators=(",", ":"), allow_nan=False), encoding="utf-8")
        temp.replace(output)
    finally:
        temp.unlink(missing_ok=True)


def import_backtests(models: Path, archive: Path, *, replace_existing: bool = False) -> int:
    records = []
    for path in sorted(models.glob("holdout-*.csv")):
        frame = pd.read_csv(path, dtype={"origin": str, "target_start": str, "target_end": str})
        dataset_version = hashlib.sha256(path.read_bytes()).hexdigest()
        for row in frame.itertuples():
            records.append((
                "backtest", row.origin, row.scale, row.lead, row.target_start, row.target_end,
                float(row.forecast_low), float(row.forecast_high), f"{row.experiment}:{dataset_version}",
                row.trained_as_of, datetime.now(timezone.utc).isoformat(),
            ))
    with closing(database(archive)) as conn, conn:
        if replace_existing:
            conn.execute("DELETE FROM forecasts WHERE kind = 'backtest'")
        conn.executemany("INSERT OR IGNORE INTO forecasts VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", records)
    return len(records)
