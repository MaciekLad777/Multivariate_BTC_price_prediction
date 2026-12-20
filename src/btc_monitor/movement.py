"""Independent closing-price and range forecasting, frozen after model comparison."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .calendar import Scale
from .dataset import BTC_FEATURES
from .models import Experiment, ForecastModel, fit_model

MODEL_VERSION = 'movement-v1'


@dataclass(frozen=True)
class MovementConfig:
    name: str
    family: str
    step: bool
    refit_days: int
    history_days: int = 365
    shrink: float = .25


CONFIGS = {
    Scale.DAY: MovementConfig('ridge-step-30d', 'ridge', True, 30),
    Scale.WEEK: MovementConfig('logistic-return-180d', 'logistic', False, 180),
    Scale.MONTH: MovementConfig('ridge-step-30d', 'ridge', True, 30),
}
BANDS = {
    Scale.DAY: Experiment('linear-btc', 'linear'),
    Scale.WEEK: Experiment('trees-market', 'trees', ('eth', 'alt')),
    Scale.MONTH: Experiment('trees-shallow', 'trees', max_leaf_nodes=7, min_samples_leaf=65, learning_rate=.04),
}


def enrich(features: pd.DataFrame, btc: pd.DataFrame) -> pd.DataFrame:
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


def prepare(rows: pd.DataFrame) -> pd.DataFrame:
    rows = rows.sort_values(['origin', 'lead']).copy()
    rows['duration'] = (rows.target_end - rows.origin).dt.days
    prior = rows.groupby('origin').actual_close.shift().fillna(rows.reference_usd)
    rows['step_return'] = np.log(rows.actual_close / prior)
    rows['step_days'] = np.where(rows.lead == 1, rows.duration, (rows.target_end - rows.target_start).dt.days)
    rows['weekday_sin'] = np.sin(2 * np.pi * rows.origin.dt.dayofweek / 7)
    rows['weekday_cos'] = np.cos(2 * np.pi * rows.origin.dt.dayofweek / 7)
    return rows


@dataclass
class ClosingModel:
    config: MovementConfig
    columns: list[str]
    estimator: object
    typical_magnitude: float

    def predict(self, rows: pd.DataFrame) -> pd.Series:
        duration = 'step_days' if self.config.step else 'duration'
        volatility_scale = np.sqrt(rows[duration]) * rows.volatility_30.clip(lower=.005)
        if self.config.family == 'logistic':
            confidence = 2 * self.estimator.predict_proba(rows[self.columns])[:, 1] - 1
            normalized = confidence * self.typical_magnitude
        else:
            normalized = self.estimator.predict(rows[self.columns])
        predicted = pd.Series(np.clip(normalized, -4, 4) * volatility_scale.to_numpy(), index=rows.index)
        if self.config.step:
            predicted = predicted.groupby(rows.origin).cumsum()
        return np.exp(predicted * self.config.shrink) * rows.reference_usd


def fit_close(rows: pd.DataFrame, config: MovementConfig) -> ClosingModel:
    columns = list(BTC_FEATURES) + ['lead', 'duration', 'step_days', 'weekday_sin', 'weekday_cos']
    columns += [c for c in rows if c.startswith(('tech_', 'eth_', 'alt_'))]
    label = 'step_return' if config.step else 'label_close'
    duration = 'step_days' if config.step else 'duration'
    normalized = (rows[label] / (np.sqrt(rows[duration]) * rows.volatility_30.clip(lower=.005))).clip(-8, 8)
    estimator = LogisticRegression(C=.01, max_iter=500) if config.family == 'logistic' else Ridge(alpha=100)
    model = make_pipeline(SimpleImputer(strategy='median', keep_empty_features=True), StandardScaler(), estimator)
    model.fit(rows[columns], normalized > 0 if config.family == 'logistic' else normalized)
    return ClosingModel(config, columns, model, float(normalized.abs().median()))


@dataclass
class MovementModel:
    closing: ClosingModel
    bands: ForecastModel
    empirical: ForecastModel | None

    def predict(self, rows: pd.DataFrame) -> pd.DataFrame:
        prepared = prepare(rows)
        forecasts = self.bands.predict(prepared)
        if self.empirical is not None:
            forecasts = (forecasts + self.empirical.predict(prepared)) / 2
        close = self.closing.predict(prepared)
        # A coherent central forecast must be inside the two estimated range bounds.
        forecasts['forecast_close'] = close.clip(forecasts.forecast_low, forecasts.forecast_high)
        return forecasts.reindex(rows.index)


def fit_movement(rows: pd.DataFrame, scale: Scale, cutoff: pd.Timestamp,
                 band_cutoff: pd.Timestamp | None = None,
                 band_models: tuple[ForecastModel, ForecastModel | None] | None = None) -> MovementModel:
    config = CONFIGS[scale]
    prepared = prepare(rows)
    train = prepared[(prepared.origin < cutoff) & (prepared.target_end <= cutoff)]
    train = train.dropna(subset=['label_close', 'label_low', 'label_high'])
    recent = train[train.origin >= cutoff - pd.Timedelta(days=config.history_days)]
    closing = fit_close(recent, config)
    if band_models is None:
        bands_until = cutoff if band_cutoff is None else band_cutoff
        band_train = prepared[(prepared.origin < bands_until) & (prepared.target_end <= bands_until)]
        band_train = band_train.dropna(subset=['label_low', 'label_high'])
        bands = fit_model(band_train, BANDS[scale])
        empirical = fit_model(band_train, Experiment('benchmark', 'baseline')) if scale != Scale.DAY else None
    else:
        bands, empirical = band_models
    return MovementModel(closing, bands, empirical)
