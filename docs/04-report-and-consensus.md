# 4. Power BI report, historical editions and consensus

[Project overview](../README.md) · [Production architecture](03-production-architecture.md) · [Research reproduction](../research/README.md)

[Open the published interactive report](https://app.powerbi.com/view?r=eyJrIjoiYTFiNDFmYmQtZjZkOS00MmUwLWJjYmItMzgwMDQzZmFiYWU0IiwidCI6IjU1MjViMTZiLTI0NTUtNDVhMy04YzhiLTVmYTE4NDcwMGJjYiJ9).

## Design and semantic model

The single-page dashboard lets a reader answer three questions: what is the most recent forecast, what would the model have forecast from a given historical issue date, and how did the forecast consensus track realized prices across the entire available history? A common horizon selector switches all relevant charts, avoiding three independent report pages with inconsistent logic. The dashboard is based on the public forecast export published from GitHub Actions. Its data and visual definitions are versioned in the [PBIP source](../report/README.md), including Power Query (M), TMDL relationships and DAX measures, and PBIR visual definitions.

![Monthly dashboard from the published Power BI report](figures/power-bi-monthly.png)

The data model uses Forecasts and Actuals as separate fact tables joined to a common Target date dimension by target-start date. Data is intentionally kept at forecast-edition granularity, including the target start/end, issue date, lead and version, so an individual forecast can be evaluated when that period closes. Disconnected Horizon, ForecastSource, Edition, Lead, Window and PriceLevel tables support explicit DAX selection/filter logic. Metrics supplies per-lead model evaluation. The report uses measures in Monitor rather than collapsing multiple forecasts into a single stored average at ingestion time.

| Table | Grain / purpose |
|---|---|
| Forecasts | One prediction per kind, issue origin, scale, lead and model version in canonical state · public live export deduplicates newest versions |
| Actuals | One observed OHLC-derived range and close per scale and target period |
| Target | Shared date dimension for actual and forecast x axes |
| Horizon, ForecastSource | Scope selection (day/week/month, live/backtest/benchmark) |
| Edition, Lead, Window | Issue-date comparison, contributing forecast leads, full history or recent range |
| Metrics | Model comparison data by split, scale, experiment and lead |
| PriceLevel | Sample price levels used for agreement visualization |
| Monitor | Context-aware DAX measures |

The Power Query parameter `ForecastJsonPath` points to the [stable JSON export](https://raw.githubusercontent.com/MaciekLad777/Multivariate_BTC_price_prediction/forecast-data/public/monitor.json). The `BTCExport` expression validates currency, schema version and timezone before loading forecast, actual and metrics tables. Import mode provides a complete in-memory snapshot for interaction and requires only a scheduled refresh. [M expressions](../report/BTC%20Forecast%20Monitor.SemanticModel/definition/expressions.tmdl) · [Relationships](../report/BTC%20Forecast%20Monitor.SemanticModel/definition/relationships.tmdl) · [DAX measure definitions](../report/BTC%20Forecast%20Monitor.SemanticModel/definition/tables/Monitor.tmdl).

## Forecast visualization choices

| Visual | Design rationale |
|---|---|
| Latest live forecast | Actual closing price plotted in blue, independent forecast close in orange and estimated lower/upper bounds as distinct dashed lines. A common starting anchor joins realized history and projection |
| Historical issue versus actual close | Compare one archived edition with what happened after its issue date, using the same model outputs and time units. The issue-date selector is central to this view |
| Forecast versus actual lows/highs | Numerical table with realized and forecast ranges to inspect individual periods |
| Holdout selected-model/benchmark table | Shows combined pinball loss, full coverage and width by model, to convey the calibration trade-off rather than a single accuracy metric |
| Historical consensus vs actual close | Summarizes multiple forecast editions for each target period as a median projected close, compared with realized close from 2023 onward |
| Agreement by price level | Heatmap of the proportion of contributing issue dates whose low/high band contains each sampled price level · darker cells signify greater agreement |

The latest model uses `forecast_close_usd` stored in the underlying archive. `midpoint_usd` is the current compatibility alias consumed by the model's existing DAX measures. The report displays the new value as **Forecast close**. Earlier live forecasts and the empirical benchmark retain a range-midpoint central line and are described in the report footer. All price levels are in USD. Actuals for weekly and monthly points are the close and extrema of each full calendar period, even though the x axis uses its start date.

## Historical editions and aggregation

Consider a target day `d`. Its forecast for day `d` may have been issued at several earlier origins `t` with different leads. The same principle holds for complete weeks and months, which can accumulate many more issue dates. Choosing a single forecast from a specific issue date answers an edition-specific question. A historical consolidated chart should also support comparing all eligible editions for each realized target.

```mermaid
flowchart LR
  A[Earlier issue: forecast for target T] --> C[All eligible forecasts for T]
  B[Later issue: forecast for target T] --> C
  E[Lead and source selections] --> C
  C --> D[Median forecast close]
  C --> F[Count of forecast bands covering each price level]
  D --> G[Historical consensus line]
  F --> H[Agreement heatmap]
  I[Observed close for target T] --> G
```

### Consensus close

For a selected scale and forecast source, the consensus central estimate for a period is the **median of all contributing issue-close predictions** after applying the selected lead filter. The median is robust to a single anomalous issue forecast. The display is constrained to realized target periods with scored forecasts. The full history or recent selector sets the historical window. This consensus is reconstructed retrospectively from multiple forecasts. It is not a single prospective prediction known at the earliest issue date, and should not be evaluated as if it were one model run.

### Agreement surface

For target `T` and sampled price level `p`, define

`agreement(T, p) = count_distinct(issue dates with low ≤ p ≤ high) / count_distinct(contributing issue dates)`.

The `Agreement` DAX measure implements distinct issue-date counts with the selected scale, source and lead filters. The matrix applies conditional color categories from light to dark. Higher coverage of a sampled level means more forecast editions include that level in their predicted bands. A broad band may contribute to many price levels, so agreement is neither a probability density nor a confidence level. It visualizes changes in model consensus and dispersion without introducing artificial interpolation. The price-level sampling grid keeps the matrix computationally tractable.

### Raw issued forecasts versus retrospective history

The source selector distinguishes reconstructed backtest editions, preserved live forecasts and the empirical range benchmark. The archive source is explicitly labeled because reconstruction evaluates the selected procedure on older data. It does not establish that the models had been deployed at that time. The historical chart is an overview of forecast tracking, while the issue-date view demonstrates how a particular forecast performed. As live history grows, the same source/lead/edition selectors enable prospective comparison of issued forecasts with actuals.

## Verification

The published report was refreshed after the movement-model deployment. The daily and monthly views display the Ridge model name, the weekly view displays the logistic model name, and the historical issue selector can select January 1, 2023. The model definitions and report visuals were validated locally and the actual rendered report was verified in Power BI Service and the existing public link. [Published report](https://app.powerbi.com/view?r=eyJrIjoiYTFiNDFmYmQtZjZkOS00MmUwLWJjYmItMzgwMDQzZmFiYWU0IiwidCI6IjU1MjViMTZiLTI0NTUtNDVhMy04YzhiLTVmYTE4NDcwMGJjYiJ9).
