# Power BI Forecast Monitor

Open **BTC Forecast Monitor.pbip** in Power BI Desktop. Its Power Query parameter `ForecastJsonPath` points to the public GitHub forecast JSON export, loaded using the Web connector. Refresh with anonymous credentials. The model and report can be deployed to Power BI Service for independent scheduled refresh.

The single page includes the latest forecast, archived issue-date forecasts, the reconstructed backtest, actual BTC USD price ranges, model evaluation and the historical consensus. The horizon filter switches between seven days, four weeks and three months. The adjacent heatmap shows the fraction of archived forecast bands covering each sampled price level.

The local Desktop cache is excluded from Git. Market data provided by [CoinLore](https://www.coinlore.com/).
