"""Retrospective feature-group sensitivity of the frozen deployment estimators."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from btc_monitor.calendar import Scale
from .compare_movements import Candidate, enrich, estimate, prepare, score
from .compare_targets import DEV_START, TEST_START, load_inputs

GROUPS = {'btc-core': (), 'btc-technical': ('tech_',), 'btc-market': ('eth_', 'alt_'),
          'all': ('tech_', 'eth_', 'alt_')}


def run(data: Path, output: Path) -> None:
    features, btc, _ = load_inputs(data)
    features = enrich(features, btc)
    end = btc.index.max() + pd.Timedelta(days=1)
    results = []
    for scale in Scale:
        candidate = (Candidate('selected-logistic', 'logistic', .01, 365) if scale == Scale.WEEK
                     else Candidate('selected-ridge-step', 'ridge', 100, 365, True))
        interval = 180 if scale == Scale.WEEK else 30
        rows = prepare(features, btc, scale)
        for split, start, stop in [('development', DEV_START, TEST_START), ('evaluation', TEST_START, end)]:
            parts = {name: [] for name in GROUPS}
            for left in pd.date_range(start, stop, freq=f'{interval}D', inclusive='left'):
                right = min(left + pd.Timedelta(days=interval), stop)
                train = rows[(rows.origin < left) & (rows.target_end <= left) &
                             (rows.origin >= left - pd.Timedelta(days=365))].dropna(subset=['label_close'])
                test = rows[(rows.origin >= left) & (rows.origin < right) &
                            (rows.target_end <= stop)].dropna(subset=['label_close'])
                if test.empty:
                    continue
                base = test[['origin','lead','target_end','reference_usd','actual_close','label_close']]
                for name, prefixes in GROUPS.items():
                    excluded = [c for c in rows if c.startswith(('tech_','eth_','alt_')) and not c.startswith(prefixes)]
                    pred = estimate(train.drop(columns=excluded), test.drop(columns=excluded), candidate)
                    parts[name].append(base.assign(predicted_return=np.asarray(pred)*.25))
            for name, frames in parts.items():
                frame = pd.concat(frames, ignore_index=True)
                results.append(score(frame, name, scale.value, split))
            print(f'{scale.value}: {split} complete', flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(output, index=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        run(args.data, args.output)
