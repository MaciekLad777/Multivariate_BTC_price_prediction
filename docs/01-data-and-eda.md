# 1. Problem definition, data engineering and exploratory analysis

[Project overview](../README.md) · [Next: Modeling and experiments](02-modeling-and-experiments.md)

## Analytical question and success criteria

Given market observations available before a forecast issue date, estimate the future BTC/USD closing price and the minimum and maximum of each target period. The pipeline must support daily, weekly and monthly uncertainty, preserve the date on which a forecast was issued, and compare the forecast with observations when the period completes. It should be possible to evaluate price errors, directional accuracy and range calibration independently. The intended artifact is an educational cryptocurrency forecasting monitor with transparent model evaluation and automatic updates.

UTC calendar periods enable comparisons between different issue dates for the same realized week or month. The forecast issue is daily. Historical and live editions target seven daily candles, four complete Monday-start weeks or three complete calendar months. Reconstructing forecasts from historical observations before the issue date supports retrospective evaluation, while archived live forecasts provide the evidence needed for future prospective validation.

## Source selection and ingestion

The production pipeline uses [CoinLore](https://www.coinlore.com/) daily aggregate USD OHLCV candles. It brings BTC and five auxiliary assets into the same unit, frequency and timestamp convention with no credential dependency. The public daily API provides recent history (up to 365 days). The historical table provides earlier observations in yearly slices. `cloud.py` stages both, uses exact numeric values from the source, integrates the cached older observations with overlapping fresh candles, and validates data before updating the state. Auxiliary assets represent common crypto-market conditions, while BTC determines the target labels.

| Source or data family | Why evaluated | Current decision |
|---|---|---|
| BTC daily OHLCV | Price levels, realized returns, volatility and traded volume | Required in production |
| ETH, BNB, BCH, DOGE, AVAX daily OHLCV | Concurrent broader market movements and strength relative to BTC | Available to candidate models · ETH and altcoin returns used by selected movement models |
| Sentiment, market indices, network activity, derivatives and macroeconomic releases | Potential exogenous signals | Research adapters in `signals.py`, `derivatives.py` and original notebook code. Excluded from the deployed CoinLore pipeline pending consistent point-in-time availability and comparable evaluation |
| Original Twitter and currency-price datasets | Earlier experimentation with additional feature modalities | Retained under `CRYPTO/` as historical work · the current research uses the immutable CoinLore dataset |

The chosen production source minimizes operational dependencies and makes the data contract reproducible. It also introduces provider concentration and possible historical revisions. Historical data is not a point-in-time database of every revision. The experiment uses a frozen retrospective snapshot. Auxiliary-asset selection is pragmatic and may contain survivor bias. No causal claim is made from the observed correlations.

### Data contract

| Column | Meaning and checks |
|---|---|
| `date` | UTC candle date, unique, increasing and in the requested interval |
| `open`, `close`, `low`, `high` | Finite positive USD prices with `low ≤ open, close ≤ high` |
| `volume` | Nonnegative source-reported market volume |

The cache is refreshed daily. The BTC calendar must be complete with no interior gaps. A missing latest closed day may shift the effective cutoff back one day, but greater staleness fails the run. Auxiliary gaps are aligned to the complete BTC calendar and remain missing. The pipeline never fills missing BTC candles with a made-up price. Features use rolling transformations and, where required, training-fold median imputation. This avoids using future observations to replace missing values. [Validation code](../src/btc_monitor/data.py) · [Cloud ingestion](../src/btc_monitor/cloud.py).

## Frozen dataset audit

The snapshot used for model selection comes from `forecast-data` at [`c4da928`](https://github.com/MaciekLad777/Multivariate_BTC_price_prediction/tree/c4da9283a95ef8fe9aeacdb06ac48882abb1e1a0). It covers January 1, 2021 to December 18, 2026 inclusive. All six file checksums are recorded in [experiment settings](../research/results/target-comparison/settings.json). The research setup verifies those hashes before experiments.

| Asset | Available days | Missing days |
|---|---:|---:|
| BTC | 2,178 | 0 |
| ETH | 2,178 | 0 |
| BNB | 2,177 | 1 |
| BCH | 2,171 | 7 |
| DOGE | 2,176 | 2 |
| AVAX | 2,174 | 4 |

[Data coverage CSV](../research/results/data-analysis/data-coverage.csv) · [Feature missingness CSV](../research/results/data-analysis/feature-coverage.csv).

## Exploratory analysis

This EDA is a descriptive re-analysis of the full frozen snapshot, generated for documentation after the model experiments. It helps explain the problem characteristics. It was not used as a new feature-selection or tuning step. The chronological evaluation protocol is documented separately.

![Price levels, daily log returns and rolling 30-day volatility](figures/market-regimes.png)

A price-level model can show very low error simply by staying close to the latest observation. The log-scale price series is large and nonstationary, daily returns fluctuate around zero, and rolling return volatility varies over time. The dashed marker separates the 2022–2024 development interval from the 2025–2026 later evaluation period. This motivated comparisons in return space and regime-sensitive training windows. Candidate tests determine whether these transformations improve predictive performance.

| Year | Daily log-return standard deviation | Median intraday range / close |
|---|---:|---:|
| 2021 | 4.18% | 5.18% |
| 2022 | 3.38% | 3.41% |
| 2023 | 2.27% | 2.28% |
| 2024 | 2.75% | 3.29% |
| 2025 | 2.18% | 2.73% |
| 2026 through Dec 18 | 2.60% | 2.71% |

![Distribution of daily returns and intraday dispersion by year](figures/return-dispersion.png)

The return distribution has substantial tails, and the typical high–low range changes across years. A single fixed-width price interval is therefore insufficient. Quantile regression and empirical conditional ranges allow us to compare width and coverage explicitly.

![Cross-asset daily log-return correlation matrix](figures/cross-asset-correlations.png)

BTC's contemporaneous daily log-return correlation with ETH is 0.82, with BCH 0.69, BNB 0.67, AVAX 0.63 and DOGE 0.54. These are pairwise correlations over available observations, so they show common risk exposure, not predictive causality. BTC-only and market-feature variants are compared in the next stage because correlated inputs can also introduce redundant information or overfit historical market conditions. No forward-looking market values enter the training design.

The underlying [annual summary](../research/results/data-analysis/annual-market-summary.csv), [correlation matrix](../research/results/data-analysis/cross-asset-return-correlations.csv) and [figure-generation code](../research/build_figures.py) are available for inspection.

## Time alignment and feature construction

All features are indexed by the first UTC day when the input is available. The feature row for an origin is built from the preceding completed candle and older observations. This alignment is enforced before labels are generated.

| Feature family | Transformations | Rationale |
|---|---|---|
| Returns | Log differences over 1, 3, 7, 30 days · technical momentum over 5, 14, 60, 120, 200 days | Comparable relative changes, short and longer trend information |
| Risk and dispersion | Rolling volatility, true range and ATR, 7/30-day volatility ratio | Regime-dependent risk and normalization of returns |
| Position and trend | Close / moving average, drawdown from rolling maximum, candle close position, RSI | Measure trend, recent strength and reversal hypotheses without raw price scale dependence |
| Volume | Current volume / rolling median, 7-day log-volume difference | Relative changes in activity · median reduces sensitivity to spikes |
| Cross-asset signals | ETH return and ETH/BTC relative return · altcoin returns over 1, 7, 30 days | Broader market and relative strength signals |
| Horizon and calendar | Lead, days until target, duration, weekday sine/cosine · historical BTC halving age also available to earlier research | Distinguish forecast distances and forecastable complete periods |
| Lag features | Prior observations of BTC features | Candidate memory representation, including MLP experiment |

The deployed close models use the BTC core, technical indicators, ETH/alt returns and calendar/horizon features. Daily and monthly band models use BTC core features plus horizon fields. The weekly tree band also uses ETH/alt features. The halving-age and lag groups are available for research and are excluded from the final movement design. Linear models and classifiers use median imputation and standardization fitted only on training rows. Histogram gradient boosting supports missing numeric inputs natively. [Dataset source](../src/btc_monitor/dataset.py) · [Technical features and close model](../src/btc_monitor/movement.py) · [Band estimators](../src/btc_monitor/models.py).

[Next: Modeling and experiments →](02-modeling-and-experiments.md)
