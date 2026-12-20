"""Walk-forward comparison of signed returns and period-to-period BTC movements."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, HuberRegressor, LogisticRegression, Ridge
from sklearn.metrics import balanced_accuracy_score
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR, SVC
from threadpoolctl import threadpool_limits

from btc_monitor.calendar import Scale
from .compare_targets import DEV_START, TEST_START, load_inputs
from btc_monitor.dataset import BTC_FEATURES, make_examples


@dataclass(frozen=True)
class Candidate:
    name: str
    family: str
    param: float = 1.0
    recent: int = 0
    step: bool = False
    core: bool = False


CANDIDATES = [
    Candidate('ridge-strong', 'ridge', 100), Candidate('ridge-weak', 'ridge', 10),
    Candidate('ridge-core', 'ridge', 100, core=True), Candidate('ridge-recent', 'ridge', 100, 365),
    Candidate('elastic', 'elastic', .015), Candidate('huber', 'huber', .1),
    Candidate('svr-tight', 'svr', .1), Candidate('svr-wide', 'svr', 1),
    Candidate('knn-50', 'knn', 50), Candidate('knn-150', 'knn', 150),
    Candidate('hgb-7', 'hgb', 7), Candidate('hgb-15', 'hgb', 15),
    Candidate('hgb-recent', 'hgb', 7, 730), Candidate('extra-50', 'extra', 50),
    Candidate('extra-100', 'extra', 100),
    Candidate('logistic-weak', 'logistic', .1), Candidate('logistic-strong', 'logistic', .01),
    Candidate('logistic-recent', 'logistic', .01, 365), Candidate('logistic-core', 'logistic', .01, core=True),
    Candidate('svc', 'svc', .1), Candidate('hgb-class-7', 'hgb-class', 7),
    Candidate('hgb-class-15', 'hgb-class', 15),
    Candidate('step-ridge', 'ridge', 100, step=True), Candidate('step-ridge-recent', 'ridge', 100, 365, True),
    Candidate('step-logistic', 'logistic', .01, step=True), Candidate('step-hgb', 'hgb', 7, step=True),
    Candidate('step-hgb-class', 'hgb-class', 7, step=True),
    Candidate('step-svr', 'svr', .1, step=True),
]


def enrich(features, btc):
    close = btc.close
    log_price = np.log(close)
    returns = log_price.diff()
    extra = pd.DataFrame(index=btc.index)
    for window in (5, 14, 60, 120, 200):
        extra[f'tech_momentum_{window}'] = log_price.diff(window)
        extra[f'tech_ma_{window}'] = close / close.rolling(window).mean() - 1
        extra[f'tech_drawdown_{window}'] = close / close.rolling(window).max() - 1
        extra[f'tech_volatility_{window}'] = returns.rolling(window).std()
    for window in (7, 14, 30):
        gain = returns.clip(lower=0).rolling(window).mean()
        loss = -returns.clip(upper=0).rolling(window).mean()
        extra[f'tech_rsi_{window}'] = gain / (gain + loss)
        extra[f'tech_autocorr_{window}'] = returns.rolling(window).corr(returns.shift())
    extra['tech_candle_position'] = (close - btc.low) / (btc.high - btc.low)
    extra['tech_volume_change'] = np.log(btc.volume).diff(7)
    extra['tech_vol_ratio'] = returns.rolling(7).std() / returns.rolling(30).std()
    extra.index += pd.Timedelta(days=1)
    return features.join(extra).replace([np.inf, -np.inf], np.nan)


def prepare(features, btc, scale):
    rows = make_examples(features, btc, scale).sort_values(['origin', 'lead']).reset_index(drop=True)
    rows['duration'] = (rows.target_end - rows.origin).dt.days
    prior = rows.groupby('origin').actual_close.shift().fillna(rows.reference_usd)
    rows['step_return'] = np.log(rows.actual_close / prior)
    rows['step_days'] = np.where(rows.lead == 1, rows.duration, (rows.target_end - rows.target_start).dt.days)
    rows['weekday_sin'] = np.sin(2 * np.pi * rows.origin.dt.dayofweek / 7)
    rows['weekday_cos'] = np.cos(2 * np.pi * rows.origin.dt.dayofweek / 7)
    return rows


def model_for(candidate):
    family, p = candidate.family, candidate.param
    if family == 'ridge': model = Ridge(alpha=p)
    elif family == 'elastic': model = ElasticNet(alpha=p, l1_ratio=.25, max_iter=3000)
    elif family == 'huber': model = HuberRegressor(alpha=p, max_iter=300)
    elif family == 'svr': model = SVR(C=p, epsilon=.015)
    elif family == 'knn': model = KNeighborsRegressor(n_neighbors=int(p), weights='distance')
    elif family == 'hgb': model = HistGradientBoostingRegressor(max_leaf_nodes=int(p), min_samples_leaf=100, max_iter=85, learning_rate=.05, l2_regularization=1, early_stopping=False, random_state=42)
    elif family == 'extra': model = ExtraTreesRegressor(n_estimators=60, max_depth=7, min_samples_leaf=int(p), random_state=42, n_jobs=2)
    elif family == 'logistic': model = LogisticRegression(C=p, max_iter=500)
    elif family == 'svc': model = SVC(C=p, random_state=42)
    elif family == 'hgb-class': model = HistGradientBoostingClassifier(max_leaf_nodes=int(p), min_samples_leaf=100, max_iter=85, learning_rate=.05, l2_regularization=1, early_stopping=False, random_state=42)
    else: raise ValueError(family)
    return make_pipeline(SimpleImputer(strategy='median', keep_empty_features=True), StandardScaler(), model)


def estimate(train, test, candidate):
    cols = list(BTC_FEATURES) + ['lead', 'duration', 'step_days', 'weekday_sin', 'weekday_cos']
    if not candidate.core:
        cols += [c for c in train if c.startswith(('tech_', 'eth_', 'alt_'))]
    label = 'step_return' if candidate.step else 'label_close'
    duration = 'step_days' if candidate.step else 'duration'
    # Predict volatility-normalized signed returns; restore units using only origin information.
    train_scale = np.sqrt(train[duration]) * train.volatility_30.clip(lower=.005)
    test_scale = np.sqrt(test[duration]) * test.volatility_30.clip(lower=.005)
    normalized = (train[label] / train_scale).clip(-8, 8)
    model = model_for(candidate)
    if candidate.family in ('logistic', 'svc', 'hgb-class'):
        model.fit(train[cols], normalized > 0)
        confidence = (np.tanh(model.decision_function(test[cols])) if candidate.family == 'svc'
                      else 2 * model.predict_proba(test[cols])[:, 1] - 1)
        predicted = confidence * normalized.abs().median()
    else:
        model.fit(train[cols], normalized)
        predicted = model.predict(test[cols])
    result = pd.Series(np.clip(predicted, -4, 4) * test_scale.to_numpy(), index=test.index)
    return result.groupby(test.origin).cumsum() if candidate.step else result


def score(frame, name, scale, split):
    real = frame.actual_close / frame.reference_usd - 1
    pred = np.expm1(frame.predicted_return)
    direction = pred > 0
    valid = real != 0
    ordered = frame.sort_values(['origin', 'lead'])
    predicted_step = ordered.groupby('origin').predicted_return.diff()
    actual_step = ordered.groupby('origin').label_close.diff()
    step_valid = predicted_step.notna() & actual_step.notna()
    return dict(scale=scale, split=split, candidate=name, n=len(frame),
                relative_mae=float((real-pred).abs().mean()), rmse=float(np.sqrt(((real-pred)**2).mean())),
                direction_accuracy=float((direction[valid] == (real[valid]>0)).mean()),
                balanced_accuracy=float(balanced_accuracy_score(real[valid]>0, direction[valid])),
                up_call_rate=float(direction.mean()), mean_abs_return=float(pred.abs().mean()),
                return_correlation=float(pred.corr(real)) if pred.std() > 0 else None,
                step_accuracy=float(((predicted_step>0)==(actual_step>0))[step_valid].mean()),
                step_balanced=float(balanced_accuracy_score(actual_step[step_valid]>0, predicted_step[step_valid]>0)),
                mean_abs_step=float(predicted_step[step_valid].abs().mean()))


def run(data, output, refit_days, scales=tuple(Scale), candidates=CANDIDATES):
    output.mkdir(parents=True, exist_ok=True)
    features, btc, hashes = load_inputs(data)
    features = enrich(features, btc)
    end = btc.index.max() + pd.Timedelta(days=1)
    records, forecasts = [], []
    for scale in scales:
        rows = prepare(features, btc, scale)
        for split, start, stop in [('development', DEV_START, TEST_START), ('evaluation', TEST_START, end)]:
            parts = {}
            for left in pd.date_range(start, stop, freq=f'{refit_days}D', inclusive='left'):
                right = min(left + pd.Timedelta(days=refit_days), stop)
                train = rows[(rows.origin < left) & (rows.target_end <= left)].dropna(subset=['label_close'])
                test = rows[(rows.origin >= left) & (rows.origin < right) & (rows.target_end <= stop)].dropna(subset=['label_close']).copy()
                if test.empty: continue
                base = test[['origin','lead','target_end','reference_usd','actual_close','label_close']]
                estimates = {'persistence': np.zeros(len(test)), 'always-up': .001*np.sqrt(test.duration),
                             'momentum-7': test.return_7/7*np.sqrt(test.duration),
                             'momentum-30': test.return_30/30*np.sqrt(test.duration),
                             'reversal-1': -.25*test.return_1*np.sqrt(test.duration),
                             'historical-drift': train.label_close.groupby(train.lead).mean().reindex(test.lead).to_numpy()}
                for candidate in candidates:
                    window = train if not candidate.recent else train[train.origin >= left - pd.Timedelta(days=candidate.recent)]
                    value = estimate(window, test, candidate)
                    for shrink in (.25, .5, 1):
                        estimates[f'{candidate.name}@{shrink:g}'] = value * shrink
                for name, value in estimates.items():
                    parts.setdefault(name, []).append(base.assign(predicted_return=np.asarray(value), trained_as_of=left))
                print(scale.value, split, left.date(), flush=True)
            for name, frames in parts.items():
                frame = pd.concat(frames, ignore_index=True)
                records.append(score(frame, name, scale.value, split))
                for year, year_data in frame.groupby(frame.origin.dt.year):
                    records.append(score(year_data, name, scale.value, f'{split}-{year}'))
                forecasts.append(frame.assign(scale=scale.value, split=split, candidate=name))
            pd.DataFrame(records).to_csv(output/'metrics.csv', index=False)
            pd.concat(forecasts, ignore_index=True).to_csv(output/'forecasts.csv.gz', index=False, compression={'method':'gzip', 'compresslevel':1})
    (output/'settings.json').write_text(json.dumps({'hashes': hashes, 'end': str(end), 'refit_days': refit_days,
        'candidates': [c.__dict__ for c in candidates], 'shrink': [.25,.5,1]}, indent=2), encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--refit-days', type=int, default=180)
    parser.add_argument('--scale', choices=[s.value for s in Scale])
    parser.add_argument('--adaptive', action='store_true', help='Focused recent-window sensitivity experiment')
    args = parser.parse_args()
    candidates = CANDIDATES
    if args.adaptive:
        candidates = [Candidate(f'adaptive-{family}-{window}{"-step" if step else ""}', family,
                                .01 if family == 'logistic' else 100, window, step)
                      for family in ('logistic','ridge') for window in (180,365,730) for step in (False,True)]
    with threadpool_limits(limits=2):
        run(args.data, args.output, args.refit_days, (Scale(args.scale),) if args.scale else tuple(Scale), candidates)
