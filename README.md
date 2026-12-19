# BTC Forecast Monitor

[Open the live interactive report](https://app.powerbi.com/view?r=eyJrIjoiYTFiNDFmYmQtZjZkOS00MmUwLWJjYmItMzgwMDQzZmFiYWU0IiwidCI6IjU1MjViMTZiLTI0NTUtNDVhMy04YzhiLTVmYTE4NDcwMGJjYiJ9) · [Daily cloud workflow](https://github.com/MaciekLad777/Multivariate_BTC_price_prediction/actions/workflows/cloud.yml)

A daily BTC/USD range forecasting project with Python model selection and a one-page Power BI report. Each forecast origin issues seven daily, four Monday-start weekly and three calendar-month price ranges. The upper and lower bounds estimate the high and low of each complete UTC period.

## Cloud architecture

The `Cloud forecast monitor` workflow performs market-data ingestion, feature creation, model selection (initially and monthly), inference, archive update and publication on a GitHub-hosted Linux runner. The `forecast-data` branch is persistent state for the application; it stores the accumulating price history, trained models, SQLite archive, and versioned report export. Each successful run commits the current state. Failed runs leave the last successful commit intact.

The production source is [CoinLore](https://www.coinlore.com/cryptocurrency-data-api). It supplies BTC, ETH, BNB, BCH, DOGE and AVAX USD candles. The free daily API provides up to 365 days; the first run also imports exact historical OHLCV values from CoinLore's public historical tables back to January 2021. Subsequent runs retain the history and refresh the recent candles through the API. BTC history must be complete; missing observations for auxiliary coins remain missing. The full research adapters for other sources are retained for experimentation with appropriate licenses.

The candidate comparison includes empirical quantiles, regularized linear quantile regression, histogram gradient boosting, and GRU networks. Initial training uses 2021 history, model selection uses the 2022 validation window, and the out-of-sample walk-forward backtest starts on 2023-01-01 for all three horizons. Historical models are refit every 180 days using only completed targets available at the corresponding cutoff. The report distinguishes reconstructed backtests from forecasts actually issued live. The selected model, benchmark, holdout metrics, source digests and configuration are recorded. The cloud workflow retrains monthly, preserves historical live predictions, and replaces the reconstructed backtest with the latest experiment.

## Run locally

Python 3.11:

```sh
python -m pip install -e '.[test,gru]'
python -m pytest -q
python -m btc_monitor.cloud --state state/cloud
```

Use `--retrain` to run a fresh model comparison. Production is independent of the development computer. The forecasting job is scheduled at 01:35 UTC; Power BI Service refreshes daily at 04:00 UTC using the public Web data source. Failed forecast runs can be rerun in Actions. The deployment uses serialized jobs to avoid competing state updates.

The [Power BI project](report/README.md) consumes the stable cloud export at `https://raw.githubusercontent.com/MaciekLad777/Multivariate_BTC_price_prediction/forecast-data/public/monitor.json`.

Market data provided by [CoinLore](https://www.coinlore.com/).

The [original notebook project](CRYPTO/README.md) documents the previous development stage.
