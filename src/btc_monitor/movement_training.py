"""Reconstruct historical editions and save the selected production models."""

from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
import json

import joblib
import pandas as pd

from .calendar import Scale
from .dataset import make_examples
from .evaluation import scores, training_rows, walk_forward
from .models import Experiment
from .movement import BANDS, CONFIGS, MODEL_VERSION, fit_movement


def scheduled_cutoff(origin: pd.Timestamp, interval: int) -> pd.Timestamp:
    # Keep the experimental fold boundaries on both historical evaluation windows.
    anchor = pd.Timestamp('2025-01-01' if origin >= pd.Timestamp('2025-01-01') else '2022-01-01')
    return anchor + pd.Timedelta(days=((origin - anchor).days // interval) * interval)


def run_movement_training(features: pd.DataFrame, btc: pd.DataFrame, output: Path, *,
                          holdout_start: str, source_hashes: dict[str, str]) -> None:
    cutoff = features.index.max()
    output.mkdir(parents=True, exist_ok=True)
    metrics, winners = [], {}
    for scale, config in CONFIGS.items():
        examples = make_examples(features, btc, scale)
        historical = examples[(examples.origin >= pd.Timestamp(holdout_start)) &
                              (examples.target_end <= cutoff)].dropna(subset=['actual_close']).copy()
        historical['fold'] = historical.origin.map(lambda origin: scheduled_cutoff(origin, config.refit_days))
        models, cached_bands, forecasts = {}, {}, []
        for fold, test in historical.groupby('fold', sort=True):
            band_cutoff = scheduled_cutoff(fold, 180)
            model = fit_movement(examples, scale, fold, band_cutoff, cached_bands.get(band_cutoff))
            models[fold] = model
            cached_bands[band_cutoff] = (model.bands, model.empirical)
            forecasts.append(test[['origin', 'lead', 'target_start', 'target_end', 'reference_usd',
                                   'actual_low', 'actual_high', 'actual_close']].join(model.predict(test)).assign(
                                       experiment=config.name, trained_as_of=fold))
        selected = pd.concat(forecasts, ignore_index=True)
        benchmark = walk_forward(examples, Experiment('benchmark', 'baseline'), holdout_start, str(cutoff.date()), 180)
        benchmark['forecast_close'] = (benchmark.forecast_low + benchmark.forecast_high) / 2
        benchmark = benchmark.merge(examples[['origin', 'lead', 'actual_close']], on=['origin', 'lead'], validate='one_to_one')
        for predicted, split, name in ((selected, 'holdout', config.name), (benchmark, 'benchmark', 'benchmark')):
            predicted.assign(scale=scale.value, kind='backtest').to_csv(output / f'holdout-{scale.value}-{name}.csv', index=False)
            summary = scores(predicted, .1)
            close_error = (predicted.forecast_close - predicted.actual_close).abs() / predicted.reference_usd
            correct_direction = ((predicted.forecast_close > predicted.reference_usd) ==
                                 (predicted.actual_close > predicted.reference_usd))
            summary['relative_mae_close'] = close_error.groupby(predicted.lead).mean()
            summary['direction_accuracy'] = correct_direction.groupby(predicted.lead).mean()
            metrics.append(summary.reset_index().assign(split=split, scale=scale.value, experiment=name))
        live_fold = scheduled_cutoff(cutoff, config.refit_days)
        band_fold = scheduled_cutoff(cutoff, 180)
        live = models.get(live_fold)
        if live is None:
            live = fit_movement(examples, scale, live_fold, band_fold, cached_bands.get(band_fold))
        joblib.dump({'model': live, 'trained_as_of': str(live_fold.date()), 'scale': scale.value},
                    output / f'model-{scale.value}.joblib', compress=3)
        winners[scale.value] = {'close': asdict(config), 'bands': asdict(BANDS[scale]),
                                'empirical_weight': 0 if scale == Scale.DAY else .5}
        print(f'{scale.value}: {len(selected)} historical forecasts; latest fit {live_fold.date()}', flush=True)
    pd.concat(metrics, ignore_index=True).to_csv(output / 'experiment-results.csv', index=False)
    (output / 'selected-models.json').write_text(json.dumps(winners, indent=2), encoding='utf-8')
    (output / 'experiment-settings.json').write_text(json.dumps({
        'model_version': MODEL_VERSION, 'holdout_start': holdout_start, 'holdout_end': str(cutoff.date()),
        'training_cutoff': str(cutoff.date()), 'source_sha256': source_hashes,
        'packages': {name: version(name) for name in ('pandas', 'numpy', 'scikit-learn')},
    }, indent=2), encoding='utf-8')
