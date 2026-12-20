"""Combine candidate forecasts without refitting on evaluation outcomes."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .compare_movements import score


def run(folder):
    metrics = pd.read_csv(folder/'metrics.csv')
    forecasts = pd.read_csv(folder/'forecasts.csv.gz')
    scale = forecasts.scale.iloc[0]
    dev = metrics[(metrics.split=='development') & metrics.candidate.str.endswith('@1')].copy()
    dev['movement'] = (dev.balanced_accuracy + dev.step_balanced)/2
    top = dev.sort_values('movement', ascending=False).candidate.head(5).tolist()
    keys = ['origin','lead','target_end','reference_usd','actual_close','label_close','trained_as_of']
    base = forecasts[forecasts.candidate.str.endswith('@1')]
    groups = {'ensemble-all': base.candidate.unique().tolist(), 'ensemble-top5':top,
              'ensemble-step':[c for c in base.candidate.unique() if c.startswith('step-')],
              'ensemble-classifiers':[c for c in base.candidate.unique() if 'logistic' in c or 'svc' in c or 'class' in c]}
    out, scores = [], []
    for split, data in base.groupby('split'):
        pivot = data.pivot(index=keys, columns='candidate', values='predicted_return')
        for name, candidates in groups.items():
            for method in ('median','mean'):
                aggregate = getattr(pivot[candidates], method)(axis=1)
                for shrink in (.25,.5,1):
                    candidate = f'{name}-{method}@{shrink:g}'
                    frame = aggregate.mul(shrink).rename('predicted_return').reset_index()
                    frame['origin'] = pd.to_datetime(frame.origin)
                    scores.append(score(frame, candidate, scale, split))
                    for year, year_data in frame.groupby(frame.origin.dt.year):
                        scores.append(score(year_data,candidate,scale,f'{split}-{year}'))
                    out.append(frame.assign(candidate=candidate,scale=scale,split=split))
    pd.DataFrame(scores).to_csv(folder/'ensemble-metrics.csv',index=False)
    pd.concat(out,ignore_index=True).to_csv(folder/'ensemble-forecasts.csv.gz',index=False,compression={'method':'gzip','compresslevel':1})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    run(parser.parse_args().folder)
