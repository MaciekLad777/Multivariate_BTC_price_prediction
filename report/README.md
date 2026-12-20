# Power BI Forecast Monitor

[Open the live interactive report](https://app.powerbi.com/view?r=eyJrIjoiYTFiNDFmYmQtZjZkOS00MmUwLWJjYmItMzgwMDQzZmFiYWU0IiwidCI6IjU1MjViMTZiLTI0NTUtNDVhMy04YzhiLTVmYTE4NDcwMGJjYiJ9). The semantic model refreshes daily at 04:00 UTC in Power BI Service.

Open **BTC Forecast Monitor.pbip** in Power BI Desktop. Its Power Query parameter `ForecastJsonPath` points to the public GitHub forecast JSON export, loaded using the Web connector. Refresh with anonymous credentials. The deployed report uses anonymous authentication for this public source and requires no on-premises gateway.

The single page includes the latest closing-price forecast and range, archived issue-date forecasts, the reconstructed backtest from January 2023, actual BTC USD price ranges, model evaluation and the historical consensus (median of forecast closes). Select Backtest and Full history to view the complete historical comparison. The horizon filter switches between seven days, four weeks and three months. The adjacent heatmap shows the fraction of archived forecast bands covering each sampled price level. Older live predictions and the empirical benchmark retain their range-midpoint central line.

The report also displays directional accuracy, closing-price MAE and MAPE, full range coverage and completed forecast counts. A rolling chart tracks accuracy and coverage through time. Live decision-support indicators summarize terminal return, potential upside/downside, reward-to-risk and agreement across overlapping live forecast editions. See the [definitions, rationale and validation results](../docs/04-report-and-consensus.md#model-performance-and-live-outlook).

The local Desktop cache is excluded from Git. Market data provided by [CoinLore](https://www.coinlore.com/).
