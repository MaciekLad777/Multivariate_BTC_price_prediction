# Reproducible BTC forecasting research

[Project overview](../README.md) · [Data and EDA](../docs/01-data-and-eda.md) · [Experiments and decisions](../docs/02-modeling-and-experiments.md)

This directory contains the offline experiments used to choose the production forecasting configuration. The committed result files are the actual saved retrospective results and are intentionally separate from the production cloud state. The original source modules were transferred from the experimental worktree with import paths adapted to reuse the versioned BTC data and calendar functions. The production pipeline can run without this research package or plotting dependencies.

## Evidence index

| File | What it contains |
|---|---|
| [Data coverage](results/data-analysis/data-coverage.csv) | Date availability and missing daily observations per asset |
| [Annual market summary](results/data-analysis/annual-market-summary.csv) | Annual log-return sum and daily volatility, median intraday range |
| [Return correlations](results/data-analysis/cross-asset-return-correlations.csv) | Pairwise contemporaneous daily log-return correlations |
| [Feature coverage](results/data-analysis/feature-coverage.csv) | Missingness of feature columns in the complete retrospective feature frame |
| [Target settings](results/target-comparison/settings.json) | Immutable data checksums, evaluation dates, candidate hyperparameters |
| [Target candidate metrics](results/target-comparison/candidate-metrics.csv) | 192 rows across 96 target/horizon/candidate configurations and two splits |
| [Target lead metrics](results/target-comparison/lead-metrics.csv) | Candidate scores by forecast lead |
| [Target configurations](results/target-comparison/configuration-metrics.csv) | Individual development-selected, legacy and empirical configurations |
| [Exploratory band combinations](results/target-comparison/exploratory-configuration-metrics.csv) | The fixed-weight band mixtures and associated metrics |
| [Movement metrics](results/movement-comparison/metrics.csv) | All model/ensemble comparisons, development and later evaluation, annual slices |
| [Adaptive movement metrics](results/movement-comparison/adaptive-metrics.csv) | Recent-window models with 30-day refits and shrinkage combinations |
| [180-day settings](results/movement-comparison/settings-180d.json) · [30-day settings](results/movement-comparison/settings-30d.json) | Exact movement candidate configurations |
| [First-stage selected metrics](results/movement-comparison/selected-metrics.csv) · [Adaptive selected metrics](results/movement-comparison/adaptive-selected-metrics.csv) | Selection on development, with subsequent chronological evaluation |
| [Recommended forecasts](results/movement-comparison/recommended-forecasts.csv.gz) | 24,766 selected close forecasts matched to range estimates and realized closing prices, with reference prices, issue dates, leads, fit dates and clipping flags |
| [Band compatibility](results/movement-comparison/recommended-band-compatibility.csv) | Close MAE before/after clipping and clipping rates |
| [Recommended uncertainty](results/movement-comparison/recommended-uncertainty.csv) | Block bootstrap intervals for selected deployment candidates |
| [Feature-group ablation](results/movement-comparison/feature-ablation.csv) | Fixed selected model parameters, 4 feature-group variants × 3 horizons × 2 chronological splits |

The recommended configurations were chosen after inspecting both historical evaluation stages. They are frozen for production inference. Final model selection is exploratory, distinct from the original development-only selections. All CSV metrics use fractional units unless otherwise indicated (`0.03` relative MAE corresponds to 3%). Configuration metrics store band loss as lower and upper pinball sum. `balanced_accuracy` refers to direction from the origin reference, and `step_balanced` refers to direction between consecutive targets. Per-year scores separate 2022–2024 and 2025–2026. A zero return from persistence represents a no-direction forecast. Its mechanically computed sign metrics are included as a baseline only.

## 1. Set up the environment and recover the dataset

Run the following from the repository root in Python 3.11. The pinned project dependencies provide the production and evaluation runtime. Matplotlib is required only for producing figures.

```bash
python -m pip install -e '.[test]'
python -m pip install -r research/requirements.txt
git fetch origin forecast-data
python -m research.prepare_snapshot --output state/research-snapshot
```

`prepare_snapshot.py` reads the six immutable CSV blobs at commit [`c4da9283a95ef8fe9aeacdb06ac48882abb1e1a0`](https://github.com/MaciekLad777/Multivariate_BTC_price_prediction/tree/c4da9283a95ef8fe9aeacdb06ac48882abb1e1a0) from Git. It checks SHA-256 against the original experiment configuration, including the CRLF line ending representation of the Windows checkout from which the original experiment read the data. A checksum mismatch fails the process. This avoids comparing a newly downloaded or revised dataset to historical results. The snapshot contains 2,178 BTC candles from January 1, 2021 through December 18, 2026 inclusive. All provider records used by the experiments are public market data. The local `state/` directory is ignored by Git.

## 2. Repeat independent close, low and high experiments

```bash
python -m research.compare_targets --data state/research-snapshot --output state/research-runs/targets --refit-days 180
python -m research.review_combinations --output state/research-runs/targets
```

The first command evaluates all 96 configuration combinations, generates per-target and per-lead scores, creates the legacy, benchmark and selected-model forecast cohorts and records the model choices on development data. The second evaluates the documented fixed-weight combinations on those forecasts. No future target is included in a training fold. Be aware that the full comparison can take several minutes or longer, depending on hardware.

## 3. Repeat movement, ensemble and adaptive experiments

For reproducibility the runs are split by forecast horizon. The `--scale` option enables independent execution and intermediate artifacts for a single horizon. Commands below use Bash or Git Bash.

```bash
for scale in day week month; do
  python -m research.compare_movements --scale "$scale" --data state/research-snapshot --output "state/research-runs/movement/$scale" --refit-days 180
  python -m research.movement_ensembles "state/research-runs/movement/$scale"
  python -m research.compare_movements --adaptive --refit-days 30 --scale "$scale" --data state/research-snapshot --output "state/research-runs/movement/adaptive-$scale"
done

python -m research.summarize_runs --runs state/research-runs/movement --targets state/research-runs/targets --output state/research-runs/summary
python -m research.feature_ablation --data state/research-snapshot --output state/research-runs/summary/feature-ablation.csv
```

`compare_movements` generates a complete forecast history and metrics for every candidate, including the candidate's shrinkage factor, training cutoff, forecast lead and observed price. `movement_ensembles` selects the top five group on development data and evaluates mean/median combinations of the four ensembles. `summarize_runs` reproduces the combined evidence tables, development-only selection, block-bootstrap calculations and deployment-candidate forecasts with empirical/tree/linear band estimates from the first stage. Original saved results are in `research/results/`. Full intermediate candidate forecasts can be regenerated with these commands, so the repository retains the compact metric tables and the full final selected forecast cohort.

The original comparison ran under Python 3.11 with NumPy 1.25.0, pandas 2.3.3, scikit-learn 1.9.1, SciPy 1.11.4 and threadpoolctl 3.8.0. Some model fitting operations are sensitive to BLAS, platform and estimator implementation. Compare numeric results using a reasonable floating-point tolerance. Seeded tree models and block resampling use seed 42. The archived results are preserved for reference even if later versions of the research code improve.

## 4. Generate the analysis figures

```bash
python -m research.build_figures --data state/research-snapshot --output docs/figures
```

Figures use the immutable snapshot and committed `research/results` metrics. The script creates an analysis CSV audit, market regimes, return distribution and cross-asset correlations, first-experiment MAE chart, movement error/direction trade-off, range calibration chart, annual stability with block confidence intervals, and illustrative forecast paths from January 1 in 2025 and 2026. The exported Power BI screenshot and architecture image are documented presentation materials.

## 5. Verify the production pipeline independently

```bash
python -m pytest -q
python -m btc_monitor.cloud --state state/cloud --retrain
```

The cloud command downloads current source data and rebuilds the production configuration. It is not the fixed historical research reproduction. Review the [production architecture](../docs/03-production-architecture.md) for cloud scheduling, archive persistence and tests. The live report's data source is the separate `forecast-data` branch and is not changed by these local commands.
