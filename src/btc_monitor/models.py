from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import QuantileRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .dataset import BTC_FEATURES
from .gru import GRUBands

LABELS = ["label_low", "label_high"]


@dataclass(frozen=True)
class Experiment:
    name: str
    family: str
    groups: tuple[str, ...] = ()
    lower_quantile: float = 0.1
    max_leaf_nodes: int = 15
    min_samples_leaf: int = 40
    learning_rate: float = 0.06
    history_days: int | None = None
    gru_lookback: int = 14
    gru_units: int = 16
    gru_dropout: float = 0.1
    gru_epochs: int = 5


def columns_for(examples: pd.DataFrame, config: Experiment) -> list[str]:
    return [
        *BTC_FEATURES, "lead", "days_until_start",
        *(column for column in examples if column.startswith(tuple(f"{g}_" for g in config.groups))),
    ]


@dataclass
class ForecastModel:
    config: Experiment
    columns: list[str]
    estimators: list
    baseline: pd.DataFrame | None = None

    def predict(self, rows: pd.DataFrame) -> pd.DataFrame:
        if self.baseline is not None:
            returns = self.baseline.reindex(rows["lead"]).to_numpy()
        elif self.config.family == "gru":
            returns = self.estimators[0].predict(rows)
        else:
            returns = np.column_stack([model.predict(rows[self.columns]) for model in self.estimators])
        bands = np.sort(np.exp(returns) * rows["reference_usd"].to_numpy()[:, None], axis=1)
        return pd.DataFrame(bands, index=rows.index, columns=["forecast_low", "forecast_high"])


def fit_model(rows: pd.DataFrame, config: Experiment) -> ForecastModel:
    if rows.empty or rows[LABELS].isna().any().any():
        raise ValueError("Training requires fully observed targets")
    columns = [
        column for column in columns_for(rows, config)
        if rows[column].nunique(dropna=True) > 1
    ]
    quantiles = [config.lower_quantile, 1 - config.lower_quantile]
    if config.family == "baseline":
        groups = rows.groupby("lead")
        baseline = pd.concat([groups[label].quantile(q) for label, q in zip(LABELS, quantiles)], axis=1)
        return ForecastModel(config, columns, [], baseline)
    if config.family == "gru":
        model = GRUBands(columns, config.gru_lookback, config.gru_units,
                         config.gru_dropout, config.gru_epochs, config.lower_quantile)
        model.fit(rows, rows[LABELS])
        return ForecastModel(config, columns, [model])
    models = []
    for label, quantile in zip(LABELS, quantiles):
        if config.family == "linear":
            model = make_pipeline(
                SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(),
                QuantileRegressor(quantile=quantile, alpha=0.005, solver="highs-ipm"),
            )
        elif config.family == "trees":
            model = HistGradientBoostingRegressor(
                loss="quantile", quantile=quantile, max_iter=110,
                max_leaf_nodes=config.max_leaf_nodes, min_samples_leaf=config.min_samples_leaf,
                learning_rate=config.learning_rate, early_stopping=False, random_state=42,
            )
        else:
            raise ValueError(f"Unknown model family: {config.family}")
        models.append(model.fit(rows[columns], rows[label]))
    return ForecastModel(config, columns, models)
