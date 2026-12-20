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

## Model performance and live outlook

![Daily model outlook and historical forecast metrics](figures/power-bi-kpi-detail.png)

The first two rows distinguish live horizon forecasts from retrospective evaluation. Each forecast is scored only when its exact target period has a realized close. Four hidden calculated columns join actual close, low and high on `(scale, target_start, target_end)` and the issue reference close on the completed UTC day ending at the forecast origin. This preserves the information available when the forecast was issued and prevents scoring incomplete periods.

| KPI | Definition and rationale |
|---|---|
| Directional accuracy | Fraction of eligible predictions for which the sign of forecast close minus issue reference close matches the sign of realized close minus issue reference close. Measures direction relative to the issue date, rather than balanced step-direction accuracy used in the model experiments |
| Close MAE | Mean absolute closing price error in USD |
| Close MAPE | Mean absolute closing price error divided by realized close, making horizons comparable |
| Full range coverage | Fraction of complete target periods whose realized low and high both lie within the predicted band |
| Completed forecasts | Number of realized forecast rows in the selected horizon, lead and source |
| Rolling performance | Trailing 90, 180 or 365 calendar days for daily, weekly or monthly targets respectively. Directional hit rate and full range coverage are evaluated over the trailing target-start-date window |
| Expected return | Latest terminal forecast close divided by issue reference close, minus one |
| Potential upside / downside | Maximum positive upper-band excursion and negative lower-band excursion across the selected live horizon, expressed as nonnegative magnitudes relative to the issue reference close |
| Upside / downside | Potential upside divided by potential downside, blank when denominator is zero |
| Live forecast agreement | Fraction of overlapping targets issued in the prior seven days for which the direction relative to the latest reference close agrees with the latest forecast for that target |
| Live agreement sample | Number of prior forecast-target comparisons used by the agreement metric |
| Live market outlook | Bullish or bearish only if terminal expected return exceeds the greater of 1% and terminal-lead historical MAPE, historical terminal-lead accuracy exceeds 50%, and agreement is at least 60%. Otherwise neutral, or pending if necessary inputs are absent. These are transparent heuristic thresholds for interpreting model output, not a calibrated trading strategy |

Live indicators always use the latest live issue and the selected horizon. Historical metrics follow the selected forecast source and lead. The archive issue date controls the issue-specific comparison rather than the live decision cards. Metrics are recalculated as new forecast editions and observed periods arrive via the scheduled refresh.

### Verified snapshot (20 December 2026 UTC)

| Horizon | Directional accuracy | MAE | MAPE | Full range coverage | Completed forecasts | Expected return | Agreement | Outlook |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| 7 days | 51.66% | $2,310.58 | 3.54% | 84.51% | 10,115 | +1.63% | 0% (6 comparisons) | Neutral |
| 4 weeks | 57.03% | $5,403.55 | 8.32% | 80.20% | 5,706 | -0.26% | 75% (4 comparisons) | Neutral |
| 3 months | 59.89% | $11,232.50 | 17.00% | 80.69% | 4,111 | -5.11% | 100% (3 comparisons) | Neutral |

Results were queried in the updated Power BI Service semantic model and matched independent Python calculations from the public forecast export, including all three rolling windows. The published page was visually reviewed and all three horizon selections were exercised. The latest refresh completed successfully and the daily 04:00 UTC schedule remains enabled. Early rolling values have fewer observations, overlapping forecasts are correlated, and a high agreement value with a small sample does not establish predictive confidence. The outlook is a model-based interpretation, without an assertion of trading profitability.

| 7-day horizon | 4-week horizon |
|---|---|
| ![Daily dashboard](figures/power-bi-daily.png) | ![Weekly dashboard](figures/power-bi-weekly.png) |

## Verification

The published report was refreshed after the movement-model deployment. The daily and monthly views display the Ridge model name, the weekly view displays the logistic model name, and the historical issue selector can select January 1, 2023. The model definitions and report visuals were validated locally and the actual rendered report was verified in Power BI Service and the existing public link. [Published report](https://app.powerbi.com/view?r=eyJrIjoiYTFiNDFmYmQtZjZkOS00MmUwLWJjYmItMzgwMDQzZmFiYWU0IiwidCI6IjU1MjViMTZiLTI0NTUtNDVhMy04YzhiLTVmYTE4NDcwMGJjYiJ9).
