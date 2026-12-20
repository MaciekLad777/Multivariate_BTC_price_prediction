"""Recreate the comparison tables and evaluate the frozen deployment choices."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .select_movements import diagnostics, select

SCALES = ('day', 'week', 'month')
CHOICES = {'day': ('adaptive-day', 'adaptive-ridge-365-step@0.25', 'legacy-bands-persistence'),
           'week': ('week', 'logistic-recent@0.25', 'legacy-benchmark-blend'),
           'month': ('adaptive-month', 'adaptive-ridge-365-step@0.25', 'legacy-benchmark-blend')}


def summarize(root: Path, targets: Path, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    main = pd.concat([pd.read_csv(root/s/'metrics.csv') for s in SCALES], ignore_index=True)
    ensembles = pd.concat([pd.read_csv(root/s/'ensemble-metrics.csv') for s in SCALES], ignore_index=True)
    adaptive = pd.concat([pd.read_csv(root/f'adaptive-{s}'/'metrics.csv') for s in SCALES], ignore_index=True)
    pd.concat([main, ensembles], ignore_index=True).to_csv(output/'metrics.csv', index=False)
    adaptive.to_csv(output/'adaptive-metrics.csv', index=False)
    for prefix, metrics, folders in (('', main, SCALES), ('adaptive-', adaptive, tuple(f'adaptive-{s}' for s in SCALES))):
        selection = select(metrics)
        selection.to_csv(output/f'{prefix}selected.csv',index=False)
        metrics.merge(selection,on=['scale','candidate']).to_csv(output/f'{prefix}selected-metrics.csv',index=False)
        forecasts = pd.concat([pd.read_csv(root/f/'forecasts.csv.gz') for f in folders],ignore_index=True)
        diagnostics(forecasts, selection).to_csv(output/f'{prefix}uncertainty.csv',index=False)

    selected, compatibility, forecasts, selection = [], [], [], []
    keys=['origin','lead','target_end']
    for scale,(folder,candidate,band) in CHOICES.items():
        frame=pd.read_csv(root/folder/'forecasts.csv.gz')
        frame=frame[frame.candidate==candidate].copy()
        if frame.empty or frame.duplicated(['origin','lead','split']).any():
            raise ValueError(f'Invalid candidate forecast cohort: {scale}')
        forecasts.append(frame); selection.append(dict(scale=scale,candidate=candidate))
        for split, group in frame.groupby('split'):
            bounds=pd.read_csv(targets/f'{scale}-{split}-{band}.csv.gz')
            merged=group.merge(bounds[keys+['forecast_low','forecast_high']],on=keys,validate='one_to_one')
            if len(merged)!=len(group):
                raise ValueError(f'Missing bands for {scale}/{split}')
            merged['forecast_close']=merged.reference_usd*np.exp(merged.predicted_return)
            merged['clipped_close']=merged.forecast_close.clip(merged.forecast_low,merged.forecast_high)
            merged['was_clipped']=merged.forecast_close!=merged.clipped_close
            compatibility.append(dict(scale=scale,split=split,candidate=candidate,clip_rate=merged.was_clipped.mean(),
                mae_before=((merged.actual_close-merged.forecast_close).abs()/merged.reference_usd).mean(),
                mae_after=((merged.actual_close-merged.clipped_close).abs()/merged.reference_usd).mean()))
            selected.append(merged)
    pd.DataFrame(compatibility).to_csv(output/'recommended-band-compatibility.csv',index=False)
    pd.concat(selected,ignore_index=True).to_csv(output/'recommended-forecasts.csv.gz',index=False,compression='gzip')
    diagnostics(pd.concat(forecasts,ignore_index=True),pd.DataFrame(selection)).to_csv(output/'recommended-uncertainty.csv',index=False)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs',type=Path,required=True)
    parser.add_argument('--targets',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(); summarize(args.runs,args.targets,args.output)
