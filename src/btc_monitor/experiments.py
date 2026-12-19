from dataclasses import asdict, replace
from pathlib import Path
import json
from importlib.metadata import version

import joblib
import pandas as pd

from .calendar import HORIZONS, Scale
from .dataset import make_examples
from .evaluation import scores, training_rows, walk_forward
from .models import Experiment, fit_model


def experiments(available: set[str], include_gru: bool) -> list[Experiment]:
    base = Experiment("trees-btc", "trees")
    matrix = [
        Experiment("benchmark", "baseline"),
        Experiment("linear-btc", "linear"),
        base,
        replace(base, name="trees-narrower", lower_quantile=0.2),
        replace(base, name="trees-shallow", max_leaf_nodes=7, min_samples_leaf=65, learning_rate=0.04),
        replace(base, name="trees-recent", history_days=1_095),
    ]
    ordered = tuple(sorted(available))
    if ordered:
        matrix.append(replace(base, name="trees-all", groups=ordered))
        for group in ordered:
            matrix.append(replace(base, name=f"trees-only-{group}", groups=(group,)))
        if len(ordered) > 2:
            for group in ordered:
                matrix.append(replace(base, name=f"trees-without-{group}", groups=tuple(g for g in ordered if g != group)))
    if include_gru:
        matrix.extend([
            Experiment("gru-btc", "gru"),
            Experiment("gru-short", "gru", gru_lookback=7, gru_units=12, gru_dropout=0.0),
            Experiment("gru-long", "gru", gru_lookback=21, gru_units=24, gru_dropout=0.2),
        ])
    return matrix


def run_selection(
    features: pd.DataFrame, btc: pd.DataFrame, output: Path, *,
    validation_start: str, holdout_start: str, holdout_end: str,
    include_gru: bool = True, refit_days: int = 180, scales: tuple[Scale, ...] = tuple(Scale),
    source_hashes: dict[str, str] | None = None,
):
    if not validation_start < holdout_start < holdout_end:
        raise ValueError("Expected validation start < holdout start < holdout end")
    output.mkdir(parents=True, exist_ok=True)
    available = {group for group in ("eth", "alt", "crypto", "sentiment", "market", "macro", "derivatives") if any(
        name.startswith(f"{group}_") for name in features.columns
    )}
    configs = experiments(available, include_gru)
    (output / "experiment-settings.json").write_text(json.dumps({
        "candidates": [asdict(config) for config in configs],
        "validation_start": validation_start, "holdout_start": holdout_start,
        "holdout_end": holdout_end, "refit_days": refit_days,
        "selection_quantile": 0.1,
        "training_cutoff": str(features.index.max().date()),
        "source_sha256": source_hashes or {},
        "packages": {name: version(name) for name in (
            ("pandas", "numpy", "scikit-learn", "tensorflow") if include_gru else ("pandas", "numpy", "scikit-learn")
        )},
    }, indent=2), encoding="utf-8")
    metrics = []
    winners = {}
    cutoff = features.index.max()
    for scale in scales:
        examples = make_examples(features, btc, scale)
        validation = examples.loc[examples["target_end"] <= pd.Timestamp(holdout_start)]
        ranking = []
        for config in configs:
            predicted = walk_forward(validation, config, validation_start, holdout_start, refit_days)
            summary = scores(predicted, 0.1)
            if list(summary.index) != list(range(1, HORIZONS[scale] + 1)) or summary.isna().any().any():
                raise ValueError(f"Validation lacks complete predictions for {scale.value}: {config.name}")
            objective = summary[["relative_pinball_low", "relative_pinball_high"]].mean().sum()
            ranking.append((objective, config))
            metrics.append(summary.reset_index().assign(
                split="validation", scale=scale.value, experiment=config.name,
            ))
            print(f"{scale.value}: {config.name}: {objective:.6f}", flush=True)

        _, winner = min(ranking, key=lambda row: (row[0], row[1].name))
        winners[scale.value] = winner
        for config in dict.fromkeys((configs[0], winner)):
            predicted = walk_forward(examples, config, holdout_start, holdout_end, refit_days)
            predicted.assign(scale=scale.value, kind="backtest").to_csv(
                output / f"holdout-{scale.value}-{config.name}.csv", index=False,
            )
            metrics.append(scores(predicted, 0.1).reset_index().assign(
                split="holdout", scale=scale.value, experiment=config.name,
            ))

        fitted = fit_model(training_rows(examples, cutoff, winner.history_days), winner)
        joblib.dump({"model": fitted, "trained_as_of": cutoff.date().isoformat(),
                     "scale": scale.value}, output / f"model-{scale.value}.joblib", compress=3)
        pd.concat(metrics, ignore_index=True).to_csv(output / "experiment-results.csv", index=False)
        (output / "selected-models.json").write_text(
            json.dumps({key: asdict(value) for key, value in winners.items()}, indent=2), encoding="utf-8",
        )
    return winners
