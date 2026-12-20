# BTC Forecast Monitor

**End-to-end cryptocurrency time-series forecasting, model evaluation and automated Power BI reporting.**

[Live interactive report](https://app.powerbi.com/view?r=eyJrIjoiYTFiNDFmYmQtZjZkOS00MmUwLWJjYmItMzgwMDQzZmFiYWU0IiwidCI6IjU1MjViMTZiLTI0NTUtNDVhMy04YzhiLTVmYTE4NDcwMGJjYiJ9) · [Daily cloud workflow](https://github.com/MaciekLad777/Multivariate_BTC_price_prediction/actions/workflows/cloud.yml) · [Research and reproducibility](research/README.md)

An independent data science project investigating whether market and technical indicators can predict Bitcoin closing-price movements and price ranges. The project follows the full analytical lifecycle, from acquiring and validating cryptocurrency OHLCV data through exploratory analysis, feature engineering, model comparison, chronological backtesting, production inference and interactive reporting.

![Live model outlook and historical accuracy KPIs](docs/figures/power-bi-kpi-detail.png)

![Published monthly Power BI forecast monitor with comparison history from 2023](docs/figures/power-bi-monthly.png)

## Project at a glance

| Deliverable | Implementation |
|---|---|
| Data engineering | Six cryptocurrencies, daily OHLCV history from 2021, validated UTC timestamps and feature availability |
| Model research | 96 target/model/horizon configurations and 432 additional movement-model configurations, plus benchmarks |
| Production targets | Separate closing price, lower bound and upper bound for 7 days, 4 calendar weeks and 3 calendar months |
| Historical validation | 19,932 reconstructed selected-model forecasts from January 2023 through the December 19, 2026 information cutoff · daily live editions continue accumulating |
| Automation | GitHub Actions, versioned data and fitted models, SQLite archive, public JSON, scheduled Power BI Service refresh |
| Verification | Chronological folds, benchmark comparisons, coherent predicted bounds, automated pipeline tests and Docker smoke test |

## Technical case study

| Stage | What the documentation shows |
|---|---|
| [1. Problem and data engineering](docs/01-data-and-eda.md) | Source selection, data contract, exploratory distributions, market regimes, asset correlation, missing observations and responsible feature availability |
| [2. Modeling and experiments](docs/02-modeling-and-experiments.md) | Targets, volatility-normalized returns, feature groups, chronological protocol, candidate matrices, hyperparameters, evaluation and production model selection |
| [3. Production architecture](docs/03-production-architecture.md) | Independent low/close/high models, scheduling, archive schema, data flow, deployment, validation and failure handling |
| [4. Power BI and historical consensus](docs/04-report-and-consensus.md) | Semantic model, DAX, historical consensus, rolling performance, live decision-support KPIs and validation |
| [5. Reproduce the research](research/README.md) | Immutable source commit and checksums, experiment commands, full machine-readable results, evidence figures and limitations |

## What did the experiments establish?

The initial comparison found that a persistence forecast (last available close) minimized closing-price relative MAE across the three horizons. More flexible models often produced greater error. We therefore evaluated signed returns and changes between successive forecast periods, measuring directional skill alongside price error.

![Historical movement-model trade-off for each forecast horizon](docs/figures/movement-tradeoff.png)

| Horizon | Selected close model | Relative MAE (2025–2026) | Persistence MAE | Balanced direction accuracy |
|---|---|---:|---:|---:|
| 7 days | Ridge, period-to-period returns | 3.31% | 3.17% | 52.95% |
| 4 weeks | Logistic regression, signed return | 7.73% | 7.73% | 53.78% |
| 3 months | Ridge, period-to-period returns | 14.29% | 15.52% | 62.91% |

The monthly configuration reduced relative MAE by approximately 8% versus persistence on this retrospective period. The daily and weekly directional results are weak and vary across years. All directional block-bootstrap intervals include 50%, and the final candidates were selected after reviewing these historical results. Prospective live validation is needed to establish generalization. See the [complete results and selection rationale](docs/02-modeling-and-experiments.md).

## Run the production pipeline

Requires Python 3.11.

```bash
python -m pip install -e '.[test]'
python -m pytest -q
python -m btc_monitor.cloud --state state/cloud
```

Use `--retrain` to rebuild historical predictions and fit the deployed configurations. Production runs on GitHub Actions at 01:35 UTC; Power BI Service refreshes at 04:00 UTC. See [production architecture](docs/03-production-architecture.md) and [report source](report/README.md). Historical research can be reproduced independently using [the research guide](research/README.md).

Market data provided by [CoinLore](https://www.coinlore.com/). The [original notebook project](CRYPTO/README.md) documents the previous development stage, including the original GRU experiments and historical data sources.
