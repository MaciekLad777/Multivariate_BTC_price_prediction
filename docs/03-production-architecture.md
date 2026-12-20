# 3. Production architecture and operational validation

[Project overview](../README.md) · [Modeling and experiments](02-modeling-and-experiments.md) · [Next: Power BI and consensus](04-report-and-consensus.md)

A forecasting model becomes useful only when inputs are updated reliably, past editions remain auditable and the latest forecasts are accessible. The production architecture deliberately uses a scheduled cloud batch job, versioned state and an import-mode business intelligence report. Daily prediction does not require persistent server infrastructure or a development machine running at all times.

![Cloud architecture from market data API through the Python pipeline, GitHub Actions and Power BI Service](figures/cloud-architecture.png)

## Runtime pipeline

```mermaid
flowchart TD
  S[GitHub Actions schedule or manual run] --> R[Restore forecast-data branch]
  R --> I[Fetch and validate daily OHLCV]
  I --> F[Build point-in-time features]
  F --> Q{Refit due or new configuration?}
  Q -->|Yes| T[Train selected configs and reconstruct historical editions]
  Q -->|No| M[Load active joblib models]
  T --> M
  M --> P[Predict 14 future periods with 3 estimates per period]
  P --> A[Write forecasts and completed actuals in SQLite]
  A --> X[Export JSON and evaluation metrics]
  X --> V[Check completeness, chronology, uniqueness, coherent bounds]
  V --> G[Commit successful state to forecast-data]
  G --> B[Scheduled Power BI Service refresh]
  B --> U[Live report and historical comparisons]
```

| Stage | Implementation | Decision rationale |
|---|---|---|
| Ingestion | [`cloud.py`](../src/btc_monitor/cloud.py), [`data.py`](../src/btc_monitor/data.py) | One coherent UTC/USD market feed · retries on transient HTTP failures, historical backfill and incremental refresh of cached history |
| Calendar and features | [`calendar.py`](../src/btc_monitor/calendar.py), [`dataset.py`](../src/btc_monitor/dataset.py), [`movement.py`](../src/btc_monitor/movement.py) | Explicit target intervals and availability indexing · feature construction shared by training and inference |
| Training | [`movement_training.py`](../src/btc_monitor/movement_training.py), [`models.py`](../src/btc_monitor/models.py) | Retain fixed selected configurations · separate close and band refit schedules · reuse band models at unchanged fold boundaries |
| Model persistence | [`state.py`](../src/btc_monitor/state.py) | Versioned training run directories, serialized models, settings and input digests. A model pointer is activated after a completed training run |
| Inference | [`movement.py`](../src/btc_monitor/movement.py), [`archive.py`](../src/btc_monitor/archive.py) | Independent close and quantile bands · preserve consistent target keys and ensure coherent price geometry |
| Export and orchestration | [`archive.py`](../src/btc_monitor/archive.py), [cloud workflow](../.github/workflows/cloud.yml) | SQLite canonical records plus public JSON exchange · explicit validation before Git-based publication |
| Presentation | [Power BI source project](../report/README.md) | Scheduled cloud refresh, interactive report with a common data contract and no gateway dependency |

## Model lifecycle and refit policy

Every issue generates 14 target periods (7 daily + 4 weekly + 3 monthly) and an independent price close, low and high for each. The model cutoff is the most recent scheduled fit boundary for its horizon. Daily and monthly close predictors refit every 30 days, weekly close and all bands every 180 days. The cloud workflow additionally requests a rebuild on the first of a month or on manual `--retrain`. The first-of-month rebuild updates the historical archive and repeats the scheduled fit configuration. It does not change model parameters. Forecast generation happens daily using the latest available feature row, even on days when model fitting is not due.

On refitting, the pipeline reconstructs matured historical forecasts for origins from January 2023 using each relevant scheduled fit and only targets complete by its training cutoff. The evaluation code reconstructs price and band predictions with the same model implementation used for inference. Rebuilding the historical record allows the report to compare a current configuration consistently throughout history. Actual live entries are preserved to allow subsequent prospective evaluation. Historical replay entries must not be interpreted as forecasts that were issued at the original date.

Training settings record model version, configuration, cutoff, source digests and core package versions. The archive stores a model-artifact SHA-256 for live entries and hashes of the historical prediction files for backtest entries. This supports tracking model versions and differentiating replays.

## Data model and archive

SQLite is used as an embedded, transactional canonical archive. It provides cheap querying and idempotent retries without an always-running database server. The published Git branch provides durable state between independent hosted runners. A public JSON is generated for Power BI and is a stable integration boundary.

```mermaid
erDiagram
  FORECASTS {
    string kind PK
    date origin PK
    string scale PK
    int lead PK
    string model_version PK
    date target_start
    date target_end
    float lower_usd
    float forecast_close_usd
    float upper_usd
    date trained_as_of
    datetime recorded_at
  }
  ACTUALS {
    string scale PK
    date target_start PK
    date target_end PK
    float lower_usd
    float close_usd
    float upper_usd
  }
  ACTUALS ||--o{ FORECASTS : "matched by scale and target dates"
```

| Forecast kind | Meaning |
|---|---|
| `live` | Issued from a completed market-data cutoff, with the original recording timestamp preserved |
| `backtest` | Reconstructed historical forecasts, generated during training and scored against completed actuals |
| `replay` | Forecast issued through the research-oriented CLI for an explicit historical cutoff |

Repeated live predictions of the same origin, lead and model artifact are idempotent. The canonical archive can retain different model versions. The public export selects the newest live entry for each origin, scale and lead. Completed actual prices are upserted by interval. A legacy archive migration introduces nullable `forecast_close_usd` and preserves earlier live range midpoints. The export retains the existing `midpoint_usd` field as a compatibility alias for the plotted closing price when available. Older live forecasts and benchmark entries retain their original range midpoint. The JSON schema stays compatible with the report's existing Power Query bindings.

`forecast-data` contains daily candle CSVs, SQLite, `active-models.json`, the training run directory including serialized model bundles, model settings and holdout metrics, and `public/monitor.json`. The [public data export](https://github.com/MaciekLad777/Multivariate_BTC_price_prediction/tree/forecast-data/public) can be independently inspected.

## Hosting and operational decisions

GitHub Actions runs on a GitHub-hosted Linux runner. The production repository is public. No commercial API key or persistent VM is required for this data feed. The scheduled job starts at 01:35 UTC. Power BI Service refreshes daily at 04:00 UTC, allowing time for typical forecasting runs and publishing. The repository stores successful forecast outputs, providing a record of daily runs and allowing state recovery from the previous commit. It also incurs Git history growth. Public data retention and artifact sizes should be monitored as the archive expands.

The batch design suits daily forecasts with no sub-day latency requirement. The workflow is serialized with a concurrency group to avoid simultaneous writers, runs automated tests before generation, and validates exported data before committing. Data files and individual export/pointer files use atomic replacement. The successful Git push provides the cross-run publication boundary. A failed data download, training step or validation does not publish partially updated state to the branch. A one-day provider lag uses the last available complete UTC cutoff and records the actual issuance timestamp. If BTC candles are missing inside the expected date range or are more than one day stale, the job fails.

The published report connects anonymously to the stable raw GitHub JSON URL through Power Query. An existing import model and scheduled cloud refresh keep the client-facing report link stable. Docker provides an independently validated runtime for the broader CLI. The live workflow uses hosted Python and does not require a Docker host.

## End-to-end verification

The movement configuration deployment was validated on the December 19, 2026 information cutoff. Historical selected forecasts were generated with the following counts (future runs extend these numbers).

| Horizon | Selected backtest count |
|---|---:|
| 7 days | 10,115 |
| 4 weeks | 5,706 |
| 3 months | 4,111 |
| Total | 19,932 |

Validation verified that every selected forecast starts from January 2023 or later, dates satisfy `trained_as_of ≤ origin ≤ target_start < target_end ≤ cutoff`, each scored target has an observed actual, and `(origin, scale, lead)` is unique per selected backtest. The forecast close is independent of the range midpoint and lies inside the predicted range. The latest live export contains exactly 7/4/3 leads, including the independent closing estimates. Historical and live forecast fields require finite positive values and ordered bounds.

The deployment's [cloud workflow run](https://github.com/MaciekLad777/Multivariate_BTC_price_prediction/actions/runs/50559454037) and [verification workflow run](https://github.com/MaciekLad777/Multivariate_BTC_price_prediction/actions/runs/50559454044) succeeded. The latter ran 19 tests and built and executed the Docker image. Tests cover calendar boundaries, point-in-time feature availability, data-source staleness, training exclusion of future labels, archive migration and idempotency, clipping consistency and serialization. See [`tests/`](../tests/). The existing Power BI Service report was refreshed and all three horizon selectors and an archived January 2023 issue were verified in the service/public report.

### Monitoring and maintenance

Current controls include automated tests, source validation, model/version metadata, deterministic forecast keys and export verification on every cloud run. The report's live issue date exposes stale forecasts. A future improvement is proactive alerting on pipeline failures, explicit data freshness metrics, and prospective forecast quality tracking by deployed model version. Historical performance alone is not a sufficient reason to automatically promote a new model.

[Next: Power BI and historical consensus →](04-report-and-consensus.md)
