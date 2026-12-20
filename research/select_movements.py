"""Select movement models on development data and report later-period diagnostics."""

import argparse
from pathlib import Path

import pandas as pd
import numpy as np


def select(metrics):
    selected = []
    for scale, group in metrics.groupby('scale'):
        dev = group[group.split == 'development'].copy()
        benchmark = dev.loc[dev.candidate == 'persistence', 'relative_mae'].iloc[0]
        # Explicit tradeoff: directional skill, sequence movement and limited price error.
        candidates = dev[dev.candidate.str.contains('@')].copy()
        candidates['movement_score'] = (candidates.balanced_accuracy + candidates.step_balanced) / 2
        eligible = candidates[(candidates.relative_mae <= benchmark * 1.05) &
                              (candidates.up_call_rate.between(.1, .9)) &
                              (candidates.mean_abs_step > 0) & (candidates.return_correlation > 0)]
        if eligible.empty:
            eligible = candidates[candidates.up_call_rate.between(.1, .9)]
        if eligible.empty:
            eligible = candidates
        winner = eligible.sort_values(['movement_score', 'relative_mae'], ascending=[False, True]).iloc[0]
        selected.append(dict(scale=scale, candidate=winner.candidate,
                             development_guardrail=bool(winner.relative_mae <= benchmark*1.05)))
    return pd.DataFrame(selected)


def diagnostics(forecasts, selections):
    rows = forecasts.merge(selections, on=['scale', 'candidate'])
    rng = np.random.default_rng(42)
    reports = []
    for scale, group in rows[rows.split == 'evaluation'].groupby('scale'):
        group = group.copy()
        change = group.actual_close / group.reference_usd - 1
        predicted = np.expm1(group.predicted_return)
        group['up'] = (change > 0).astype(int)
        group['down'] = (change < 0).astype(int)
        group['correct_up'] = group.up * (predicted > 0)
        group['correct_down'] = group.down * (predicted < 0)
        group['error_delta'] = (change - predicted).abs() - change.abs()
        group['count'] = 1
        columns = ['up', 'down', 'correct_up', 'correct_down', 'error_delta', 'count']
        block_days = {'day':30, 'week':90, 'month':180}[scale]
        block = (pd.to_datetime(group.origin) - pd.Timestamp('2025-01-01')).dt.days // block_days
        blocks = group.groupby(block)[columns].sum().to_numpy()
        sample = blocks[rng.integers(0, len(blocks), size=(2000, len(blocks)))].sum(axis=1)
        balanced = .5 * (sample[:,2] / sample[:,0] + sample[:,3] / sample[:,1])
        delta = sample[:,4] / sample[:,5]
        reports.append(dict(scale=scale, candidate=group.candidate.iloc[0], blocks=len(blocks),
                            block_days=block_days, balanced_low=np.nanquantile(balanced,.025),
                            balanced_high=np.nanquantile(balanced,.975),
                            mae_delta_low=np.quantile(delta,.025), mae_delta_high=np.quantile(delta,.975)))
    return pd.DataFrame(reports)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    metrics = pd.read_csv(args.output/'metrics.csv')
    selections = select(metrics)
    selections.to_csv(args.output/'selected.csv', index=False)
    result = metrics.merge(selections, on=['scale','candidate'])
    result.to_csv(args.output/'selected-metrics.csv', index=False)
    forecasts = pd.read_csv(args.output/'forecasts.csv.gz')
    diagnostics(forecasts, selections).to_csv(args.output/'uncertainty.csv', index=False)
    print(result[['scale','split','candidate','relative_mae','balanced_accuracy','step_balanced','direction_accuracy','return_correlation','mean_abs_step','up_call_rate']].to_string(index=False))
