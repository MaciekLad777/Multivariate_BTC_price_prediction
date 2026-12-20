# 2. Forecast modeling, validation and model selection

[Project overview](../README.md) · [Data and EDA](01-data-and-eda.md) · [Next: Production architecture](03-production-architecture.md)

## Forecast targets and calendar

At issue time `t`, let `P_ref` be the final close of the preceding complete UTC day. Each target is a half-open date interval `[start, end)`. The realized close is the final candle close in that interval, the realized low is the minimum of candle lows and the realized high is the maximum of candle highs. Using complete intervals makes these targets comparable between different forecasts of the same future period. Each model sees only the issue-time feature row and its horizon metadata.

| Horizon | Quantity | Full target periods | Example when issued June 1 (Monday) |
|---|---:|---|---|
| Daily | 7 | Individual UTC days | June 1–7 |
| Weekly | 4 | Monday-start UTC calendar weeks | June 1, 8, 15, 22 |
| Monthly | 3 | Calendar months, starting on the current month only if issued on day 1 | June, July, August |

A weekly forecast issued midweek starts at the next Monday. A monthly forecast issued midmonth starts at the first day of the next month. Targets begin on or after the origin. Partial future weeks/months are kept out of the model task. [Calendar implementation](../src/btc_monitor/calendar.py).

## Walk-forward protocol and leakage controls

```mermaid
flowchart LR
    A[2021 initial history] --> B[2022–2024 development]
    B --> C[2025–2026 later evaluation]
    C --> D[Deploy fixed candidates]
    D --> E[Prospective live archive]
```

For each historical fold boundary, select rows whose origin precedes that boundary and whose entire target period has ended. Fit the imputer, scaler and estimator on those rows, then issue forecasts for subsequent origins until the next boundary. This prevents a model trained on January data from learning a target whose final February price was unknown at training time. Random row splitting would mix overlapping targets, future regimes and duplicated issue-target paths between training and testing. Every candidate within a horizon is compared on the same eligible dates.

- Development origins: 2022–2024. Later evaluation: 2025–December 2026.
- Original target comparison and first movement comparison refit every 180 days. Adaptive research additionally tested 30-day refits.
- Early and later date ranges were previously used in project development. The later evaluation period is a chronological retrospective comparison, not untouched prospective evidence. Final model configuration choices were influenced by reviewing both periods.
- The production replay starts on January 1, 2023 using the frozen selected configuration and valid historical refit dates. Reconstructed forecasts and actually issued live forecasts are identified separately in the archive.

The 2025–2026 evaluation contains 4,998 daily, 2,782 weekly and 1,918 monthly origin-lead pairs. Only 717 days, 101 weeks and 23 months are distinct target ends. Overlapping forecast windows are correlated, so thousands of forecast pairs do not imply thousands of independent observations. [Training cutoff implementation](../src/btc_monitor/evaluation.py) · [Target generation](../src/btc_monitor/dataset.py).

### Evaluation criteria

| Metric | Definition | Why used |
|---|---|---|
| Relative MAE | mean(`abs(P_pred - P_actual) / P_ref`) | Comparable price error across regimes and scales |
| Balanced direction accuracy | Average of up-recall and down-recall, for the change from the reference close | Prevents an always-up rule appearing skilled in a rising market |
| Step balanced accuracy | Same metric on changes between consecutive projected periods | Measures whether the predicted trajectory anticipates successive movements |
| Return correlation and magnitude | Association with realized returns · mean absolute predicted return or step | Diagnose flat forecasts and excessively large movements |
| Pinball loss | mean(`max(q * e, (q-1) * e) / P_ref`) for `e = actual - predicted` | Penalizes missing low/high quantiles asymmetrically |
| Full coverage | Fraction of periods where the predicted low is below the actual low and predicted high above the actual high | Measures whether the range contains the complete realized price range |
| Relative width | mean(`(pred_high - pred_low) / P_ref`) | Prevents interpreting very broad ranges as intrinsically useful |

Persistence predicts `P_ref` for every horizon and makes no directional call. Its point MAE is the main comparison for close models. The movement CSV's sign implementation mechanically maps a zero prediction to the non-up class. Its reported 50% balanced accuracy is a no-information reference. Empirical quantile bands grouped by lead are the separate benchmark for range calibration. The dashboard's published benchmark row evaluates the range model, not the persistence close benchmark.

## Experiment 1 — separate price close and range estimates

The first architecture used the midpoint of the estimated high and low as the central forecast. However, the average of predicted extrema is a different target from the final closing price. To separate price-level forecasting from range calibration, we train low, close and high targets as log ratios `log(P_target / P_ref)` and recover USD predictions by multiplying `exp(predicted_log_ratio)` by `P_ref`.

The candidate matrix evaluated 14 closing-price configurations and 9 configurations for each band in all three horizons (96 horizon–target–candidate configurations). These included:

| Family | Variants / parameters | Rationale |
|---|---|---|
| Persistence and empirical | last close · historical quantile per lead · volatility-scaled historical quantile | Establish simple benchmarks and test risk normalization |
| Quantile regression | q=0.1/0.5/0.9, L1 alpha=0.005 · BTC-only, BTC+ETH/alt and lead interactions | Transparent regularized conditional estimates and horizon-specific effects |
| Histogram gradient boosting | 110 iterations · typical 15 leaves, 40 minimum leaf samples, learning rate 0.06 · shallow 7 leaves, 65 samples, rate 0.04 · recent 730-day market variant | Nonlinear feature interactions with capacity and window controls |
| Ridge | alpha=10 BTC or alpha=30 market | Regularized linear return regression |
| Extra Trees | 80 trees, bounded leaf complexity | Nonlinear ensemble reference |
| MLP | (32,16) hidden units, alpha=0.05, lagged BTC features | Neural reference for tabular lag representation |

See all exact parameters in [Experiment 1 settings](../research/results/target-comparison/settings.json) and [training code](../research/compare_targets.py). The original project also evaluated GRU models. A separate GRU close experiment was not completed in this phase because TensorFlow could not import in the local environment. The MLP was the new neural candidate.

![All point-forecast candidate MAEs in the initial comparison](figures/close-model-comparison.png)

| Close family | Daily relative MAE | Weekly relative MAE | Monthly relative MAE |
|---|---:|---:|---:|
| Legacy midpoint | 3.246% | 8.424% | 23.674% |
| Persistence | **3.174%** | **7.735%** | **15.518%** |
| Volatility-scaled empirical | 3.182% | 7.750% | 15.702% |
| BTC quantile regression | 3.210% | 7.761% | 18.408% |
| HistGradientBoosting BTC | 3.295% | 8.762% | 23.199% |
| MLP BTC lags | 4.035% | 10.150% | 29.302% |

Persistence also had the lowest relative MAE in the development interval. Actual average absolute changes between consecutive target-period closes were 1.63%, 4.42% and 9.97%, while the legacy midpoint averaged 0.14%, 1.06% and 4.83%. More dynamic-looking estimates were not necessarily more accurate. This negative result motivates Experiment 2: explicitly model signed movement and evaluate both direction and error.

Complete [candidate metrics](../research/results/target-comparison/candidate-metrics.csv), [metrics per lead](../research/results/target-comparison/lead-metrics.csv), and [configuration comparison](../research/results/target-comparison/configuration-metrics.csv) retain the failed and successful candidates.

### Range estimation and the calibration trade-off

The low and high targets use q=0.1 and q=0.9 separately. These quantiles refer to the distribution of period minima and maxima, rather than a symmetric confidence interval for the close. Pairing only the individually best development models did not consistently improve the later evaluation. Empirical and tree estimates had complementary errors, so fixed 50/50 blends of the existing estimates were evaluated as an exploratory analysis on the same historical forecasts. The median of past returns or levels alone is a strong, interpretable baseline. A nonlinear model can also respond to features and regimes. The fixed blend reduces reliance on either estimator's specific assumptions.

![Pinball loss, coverage and width of previous and chosen ranges](figures/band-tradeoff.png)

| Horizon | Legacy loss → chosen loss | Legacy coverage → chosen coverage | Relative width → chosen width |
|---|---:|---:|---:|
| 7 days | 0.01685 → 0.01685 | 85.99% → 85.99% | 14.84% → 14.84% |
| 4 weeks | 0.04327 → 0.04126 | 74.30% → 81.49% | 29.80% → 35.55% |
| 3 months | 0.08321 → 0.07249 | 69.81% → 88.37% | 78.67% → 85.85% |

The weekly and monthly blends improve pinball loss and range coverage at the expense of some width. The daily regression remains because the ensemble comparison did not support changing it. The later-period results are exploratory. New live forecasts are needed before concluding that the blends generalize. [All exploratory range configurations](../research/results/target-comparison/exploratory-configuration-metrics.csv) · [Combination code](../research/review_combinations.py).

## Experiment 2 — signed expected returns and trajectory modeling

Price movement prediction is an independent modeling goal. We compare direct log returns from the issue-time reference with individual changes between successive target closes. For the first period, the step uses the reference close. For each later period, the training label uses the preceding realized period close. Inference accumulates **predicted** steps, with no future actual closes supplied to the model. For a step model, the path at lead `j` is `P_ref * exp(sum(predicted_log_step_1 ... predicted_log_step_j))`.

The normalized training target is `log_return / (sigma_30 * sqrt(duration_days))`, with a volatility floor of 0.005. Normalization helps compare a multi-day move with a one-day move and adapt output magnitude to current risk. The normalized target is clipped to [-8, 8] and predictions to [-4, 4] to control extreme numerical estimates. Predictions are restored to natural return units using the issue-time volatility and duration. Shrinkage (0.25, 0.5, 1.0) is evaluated because noise in expected-return estimates can cause exaggerated price paths. The classifier predicts the probability of positive return, then maps the signed confidence `2p-1` to an estimated magnitude using the median absolute normalized training return. This is a practical point forecast transform, not a fully calibrated conditional return distribution.

### Search space

| Family | Search choices |
|---|---|
| Ridge | alpha 10/100, BTC-only vs market, 365-day window vs expanding history, direct vs step target |
| ElasticNet / Huber | alpha 0.015 with L1 ratio 0.25 · alpha 0.1 robust regression |
| SVR / SVC | SVR C=0.1 or 1, epsilon 0.015 · SVC C=0.1, signed decision-score mapping |
| KNN | 50 or 150 neighbors, distance weighted |
| Histogram gradient boosting | Regression and classification, 7/15 leaves, minimum 100 samples, 85 iterations, rate 0.05 and L2 regularization 1 |
| Extra Trees | 60 trees, depth 7, minimum 50/100 leaf samples |
| Logistic regression | C=0.1 or 0.01, BTC/market features, recent history and step variants |
| Ensembles | Means and medians of all, top-five development, step and classifier groups, three shrink factors |
| Adaptive | Ridge alpha=100 and logistic C=0.01, recent 180/365/730-day windows, direct or step labels, 30-day refit, three shrink factors |

The first movement comparison tested 28 estimator/target/feature configurations × 3 shrink factors × 3 horizons = 252. Four ensemble groups × 2 aggregation methods × 3 shrink factors × 3 horizons = 72. The adaptive stage tested 12 estimator/window/target combinations × 3 shrink factors × 3 horizons = 108. Total **432 additional configurations** plus persistence, always-up, momentum, reversal and historical drift benchmarks. Exact [180-day settings](../research/results/movement-comparison/settings-180d.json) and [30-day settings](../research/results/movement-comparison/settings-30d.json) define the grid, with all evaluation metrics in [first and ensemble comparison](../research/results/movement-comparison/metrics.csv) and [adaptive comparison](../research/results/movement-comparison/adaptive-metrics.csv).

The development-selection rule ranks mean direction and step balanced accuracy, with relative MAE within 5% of persistence, a positive return correlation, nonconstant steps and an up-call rate between 10% and 90%. The original development selections yielded later directional balanced accuracies of 49.75%, 53.78% and 55.14%. The adaptive development selections yielded 51.56%, 51.11% and 44.17%. A shorter fit schedule was not universally better. These are retained in [first-stage selections](../research/results/movement-comparison/selected-metrics.csv) and [adaptive selections](../research/results/movement-comparison/adaptive-selected-metrics.csv).

![Relative price error versus directional balanced accuracy for all movement configurations](figures/movement-tradeoff.png)

### Selected deployment configuration

The final choices made after review of retrospective results balance the goal of producing a signed changing path with price error and directional evidence. This is exploratory model selection, with performance to be assessed prospectively on the live archive.

| Horizon | Close | Lower/upper bands | Close refit | Band refit |
|---|---|---|---|---|
| 7 days | Ridge alpha=100, normalized incremental return | BTC linear quantile regression, q0.1/q0.9 | 30 days | 180 days |
| 4 weeks | Logistic Regression C=0.01, normalized direct return | 50% HGB market q0.1/q0.9 + 50% per-lead empirical | 180 days | 180 days |
| 3 months | Ridge alpha=100, normalized incremental return | 50% shallow HGB BTC q0.1/q0.9 + 50% per-lead empirical | 30 days | 180 days |

All three close configs use a 365-day window and 0.25 shrinkage. Ridge controls variance via L2 regularization when many technical indicators are correlated. Logistic regression makes direction an explicit learning objective and converts confidence to magnitude. Weekly direct returns give a cautious estimate across complete calendar weeks. Daily and monthly step models create coherent paths by accumulating conditional changes. Both band HGB configurations retain the settings from the first experiment. Refit intervals correspond to the tested schedules and are separate for closes and bands.

| Later period | Relative MAE | Persistence MAE | Balanced accuracy (origin) | Balanced accuracy (consecutive steps) | Return correlation |
|---|---:|---:|---:|---:|---:|
| Day | 3.307% | 3.174% | 52.95% | 50.07% | -0.011 |
| Week | 7.733% | 7.735% | 53.78% | 55.68% | 0.099 |
| Month | 14.285% | 15.518% | 62.91% | 57.61% | 0.352 |

The monthly model reduces relative MAE by 7.95% on the later data. It has the strongest result but only 23 distinct completed target months. The daily model generates a nonconstant path with a modest increase in price error and virtually no skill predicting consecutive changes. The weekly model is approximately tied with persistence in MAE. Retaining those comparisons is essential to understanding where the product has limited predictive power.

![Direction accuracy across years and uncertainty accounting for overlapping forecast windows](figures/direction-stability.png)

The block bootstrap resamples issue-date blocks (30 days, 90 days and 180 days, respectively) rather than treating overlapping forecasts as independent. Approximate 95% balanced accuracy intervals are 48.7–57.2%, 44.6–64.1% and 39.9–71.0%. The monthly result has only four 180-day blocks, so uncertainty is substantial. The final choices were informed by the evaluation data and the intervals are descriptive. [Detailed uncertainty CSV](../research/results/movement-comparison/recommended-uncertainty.csv).

![Example forecast paths for two fixed dates. Some forecasts over- or under-estimate the actual movement](figures/forecast-paths.png)

The examples use the first issue dates of 2025 and 2026 rather than chosen high-performing dates. They demonstrate that the model output is materially smoother than realized BTC returns. A point prediction estimates a conditional central path, while the independent bands communicate potential dispersion. Adding arbitrary volatility would distort the forecast.

## Feature-group ablation of the deployed close models

To understand the marginal value of the feature families, a separate documentary sensitivity experiment holds each deployed estimator, training window, refit interval, target representation and shrinkage constant. It removes the additional technical features and cross-asset returns separately, retaining the BTC core and horizon/calendar features in all configurations. Each variant is retrained at every chronological fold and scored on identical origins and targets. This experiment was performed after deployment and therefore should inform prospective evaluation rather than trigger an automatic model replacement.

![Fixed-configuration ablation of BTC technical and cross-asset feature groups](figures/feature-ablation.png)

| Horizon | Feature group | Relative MAE | Direction BA | Step BA |
|---|---|---:|---:|---:|
| Day | BTC core | 3.195% | 47.91% | 48.09% |
| Day | Core + technical | 3.290% | 50.68% | 48.51% |
| Day | Core + market | 3.208% | 50.21% | 48.80% |
| Day | All (deployed) | 3.307% | 52.95% | 50.07% |
| Week | BTC core | 7.730% | 52.28% | 52.22% |
| Week | Core + technical | 7.713% | 56.01% | 56.73% |
| Week | Core + market | 7.760% | 51.52% | 49.27% |
| Week | All (deployed) | 7.733% | 53.78% | 55.68% |
| Month | BTC core | 15.941% | 52.62% | 43.24% |
| Month | Core + technical | 13.889% | 60.85% | 58.67% |
| Month | Core + market | 15.919% | 50.26% | 43.22% |
| Month | All (deployed) | 14.285% | 62.91% | 57.61% |

Technical indicators contribute useful movement information in these historical comparisons. The full daily feature set improves balanced direction accuracy over the core, at higher price error. The technical-only weekly model scores better than the deployed full model on both MAE and directional measures. The monthly technical-only version reduces MAE further and slightly improves step accuracy, while the full version has the highest origin-direction balanced accuracy. Market features alone do not consistently improve the BTC core. These findings emphasize why asset-return correlation alone does not justify inclusion and why a simpler technical-feature challenger is worth monitoring on future data. The all-feature variant reproduces the previously recorded experimental MAE and balanced accuracy for every tested horizon and split.

[Ablation data, both splits](../research/results/movement-comparison/feature-ablation.csv) · [Ablation experiment code](../research/feature_ablation.py).

## Range compatibility and implementation verification

For each forecast enforce low ≤ close ≤ high. In production the two bands are ordered and the close is clipped to the interval only if necessary. The chosen close and band models were combined for 24,766 reconstructed forecasts spanning the development and evaluation periods, with zero close values requiring clipping. The production integration reproduced the experimental close values on the 2025–2026 cohort within floating-point tolerance. [Compatibility results](../research/results/movement-comparison/recommended-band-compatibility.csv) · [Selected forecasts with actuals](../research/results/movement-comparison/recommended-forecasts.csv.gz).

## Limitations and future evaluation

Market regimes, fat tails, overlapping targets, provider revisions and search over many historical configurations can lead to optimism. A directional or price-error advantage may decay when regimes change. No trading performance, guaranteed return, calibrated probability or causal effect is established. The live archive provides a natural prospective test. Future analysis should freeze the model version and decision rule, measure price and band accuracy after target completion, monitor drift and only change model settings after a new documented comparison.

[Next: Production architecture →](03-production-architecture.md)
