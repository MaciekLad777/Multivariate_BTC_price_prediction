# BTC Forecast Monitor

[Open the live interactive report](https://app.powerbi.com/view?r=eyJrIjoiYTFiNDFmYmQtZjZkOS00MmUwLWJjYmItMzgwMDQzZmFiYWU0IiwidCI6IjU1MjViMTZiLTI0NTUtNDVhMy04YzhiLTVmYTE4NDcwMGJjYiJ9) · [Daily cloud workflow](https://github.com/MaciekLad777/Multivariate_BTC_price_prediction/actions/workflows/cloud.yml)

A daily BTC/USD forecasting project with Python model comparison and a one-page Power BI report. Each forecast origin issues independent closing-price, low and high forecasts for seven days, four Monday-start weeks and three calendar months.

## Cloud architecture

The `Cloud forecast monitor` workflow performs market-data ingestion, feature creation, scheduled model fitting, inference, archive update and publication on a GitHub-hosted Linux runner. The `forecast-data` branch is persistent state for the application; it stores the accumulating price history, trained models, SQLite archive, and versioned report export. Each successful run commits the current state. Failed runs leave the last successful commit intact.

The production source is [CoinLore](https://www.coinlore.com/cryptocurrency-data-api). It supplies BTC, ETH, BNB, BCH, DOGE and AVAX USD candles. The free daily API provides up to 365 days; the first run also imports exact historical OHLCV values from CoinLore's public historical tables back to January 2021. Subsequent runs retain the history and refresh the recent candles through the API. BTC history must be complete; missing observations for auxiliary coins remain missing. The full research adapters for other sources are retained for experimentation with appropriate licenses.

The movement-model comparison tested regularized regressions, classifiers, tree ensembles, kernel and nearest-neighbor models, multiple history windows and forecast shrinkage. Closing-price forecasts use volatility-normalized signed returns; the day and month models estimate individual period changes and accumulate them into a price trajectory. The weekly model estimates the signed return from the issue date using logistic regression. All three use a 365-day training window and 0.25 return scaling. Daily and monthly close models refit every 30 days; weekly close and range models refit every 180 days. Daily bands use linear quantile regression; weekly and monthly bands combine gradient-boosted quantiles with empirical quantiles in equal weights.

The walk-forward reconstruction starts on 2023-01-01 for all three horizons, using only completed targets available at the corresponding fit cutoff. These configurations were chosen after historical experimentation and need prospective validation. The report distinguishes reconstructed backtests from forecasts actually issued live. The original live snapshots and benchmark are preserved; their central price uses the historical range midpoint. The JSON export includes `forecast_close_usd` and retains `midpoint_usd` as a compatibility alias for the plotted central price. The cloud workflow rebuilds the history on scheduled model updates and publishes a new forecast every day.

## Run locally

Python 3.11:

```sh
python -m pip install -e '.[test,gru]'
python -m pytest -q
python -m btc_monitor.cloud --state state/cloud
```

Use `--retrain` to refit the selected model configuration and reconstruct the history. Production is independent of the development computer. The forecasting job is scheduled at 01:35 UTC; Power BI Service refreshes daily at 04:00 UTC using the public Web data source. Failed forecast runs can be rerun in Actions. The deployment uses serialized jobs to avoid competing state updates.

The [Power BI project](report/README.md) consumes the stable cloud export at `https://raw.githubusercontent.com/MaciekLad777/Multivariate_BTC_price_prediction/forecast-data/public/monitor.json`.

Market data provided by [CoinLore](https://www.coinlore.com/).

The [original notebook project](CRYPTO/README.md) documents the previous development stage.
