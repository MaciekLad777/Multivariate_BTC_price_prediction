"""Render evidence figures from the pinned OHLCV snapshot and recorded experiments."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from btc_monitor.movement import enrich
from .compare_targets import load_inputs

ROOT = Path(__file__).resolve().parents[1]
SCALES = ['day', 'week', 'month']
LABELS = ['7 days', '4 weeks', '3 months']
NAMES = {'day': 'adaptive-ridge-365-step@0.25', 'week': 'logistic-recent@0.25',
         'month': 'adaptive-ridge-365-step@0.25'}
BLUE = '#173B5E'
ORANGE = '#DF8C19'
TEAL = '#168B86'
plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.titleweight': 'bold', 'figure.facecolor': 'white'})


def finish(fig, filename, output):
    fig.tight_layout(rect=(0, 0, 1, .95))
    fig.savefig(output / filename, dpi=175, bbox_inches='tight')
    plt.close(fig)


def data_figures(data, output, evidence):
    features, btc, _ = load_inputs(data)
    features = enrich(features, btc)
    closes = pd.DataFrame({p.stem.upper(): pd.read_csv(p, index_col='date', parse_dates=['date']).close
                           for p in sorted(data.glob('*.csv'))}).sort_index()
    returns = np.log(closes).diff()
    daily = returns.BTC.dropna()
    range_pct = (btc.high - btc.low) / btc.close * 100
    annual = pd.DataFrame({'return': daily, 'range_pct': range_pct}).groupby(lambda d: d.year).agg(
        observations=('return','count'), log_return=('return','sum'), daily_volatility=('return','std'),
        median_range_pct=('range_pct','median'))
    annual.to_csv(evidence / 'annual-market-summary.csv')
    coverage = pd.DataFrame({'available_days': closes.count(), 'missing_days': closes.isna().sum(),
                             'first_date': closes.apply(lambda col: col.first_valid_index()),
                             'last_date': closes.apply(lambda col: col.last_valid_index())})
    coverage.to_csv(evidence / 'data-coverage.csv')
    features.isna().mean().sort_values(ascending=False).rename('missing_fraction').to_csv(evidence / 'feature-coverage.csv')

    fig, axs = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
    axs[0].plot(btc.index, btc.close, color=BLUE); axs[0].set_ylabel('BTC close (USD)'); axs[0].set_yscale('log')
    axs[1].plot(daily.index, daily*100, color=BLUE, alpha=.7, lw=.7); axs[1].axhline(0,color='gray',lw=.8); axs[1].set_ylabel('Daily log return (%)')
    axs[2].plot(daily.rolling(30).std()*100,color=ORANGE); axs[2].set_ylabel('30-day daily volatility (%)'); axs[2].set_xlabel('UTC candle date')
    for ax in axs:
        ax.axvline(pd.Timestamp('2025-01-01'),color=TEAL,ls='--',lw=1.2); ax.grid(alpha=.15)
    fig.suptitle('BTC market regimes | 2021–2026 frozen data',fontweight='bold',fontsize=17)
    finish(fig,'market-regimes.png',output)

    corr = returns.corr(min_periods=100)
    corr.to_csv(evidence / 'cross-asset-return-correlations.csv')
    fig, ax = plt.subplots(figsize=(7,5.7)); matrix=ax.imshow(corr,cmap='RdBu_r',vmin=-1,vmax=1)
    ax.set_xticks(range(len(corr)),corr.columns); ax.set_yticks(range(len(corr)),corr.index)
    for i in range(len(corr)):
        for j in range(len(corr)):
            v=corr.iloc[i,j]; ax.text(j,i,f'{v:.2f}',ha='center',va='center',color='white' if abs(v)>.65 else BLUE)
    fig.colorbar(matrix,ax=ax,label='Pearson correlation'); fig.suptitle('Cross-asset daily log-return correlation',fontsize=16,fontweight='bold')
    finish(fig,'cross-asset-correlations.png',output)

    fig, axs=plt.subplots(1,2,figsize=(11,4.2)); axs[0].hist(daily*100,bins=70,color=TEAL,alpha=.85)
    axs[0].axvline(daily.median()*100,color=BLUE,ls='--'); axs[0].set(xlabel='Daily log return (%)',ylabel='Days',title='Return distribution')
    axs[1].boxplot([range_pct[range_pct.index.year==year].dropna() for year in annual.index],labels=annual.index,showfliers=False)
    axs[1].set(xlabel='UTC year',ylabel='Intraday high–low / close (%)',title='Observed daily range by year')
    fig.suptitle('Return tails and changing intraday dispersion',fontsize=16,fontweight='bold'); finish(fig,'return-dispersion.png',output)


def model_figures(output):
    source = ROOT / 'research/results'
    target = pd.read_csv(source/'target-comparison/candidate-metrics.csv')
    close = target[(target.target=='close') & (target.split=='evaluation')]
    order=close[close.scale=='day'].sort_values('relative_mae').candidate.tolist()
    fig,axs=plt.subplots(1,3,figsize=(13,6),sharey=True)
    for ax,scale,label in zip(axs,SCALES,LABELS):
        x=close[close.scale==scale].set_index('candidate').loc[order]
        ax.barh(order,x.relative_mae*100,color=[TEAL if model=='persistence' else BLUE for model in order]); ax.invert_yaxis(); ax.set(title=label,xlabel='Relative MAE (%)'); ax.grid(axis='x',alpha=.15)
    fig.suptitle('First experiment | point forecast accuracy, 2025–2026',fontsize=16,fontweight='bold'); finish(fig,'close-model-comparison.png',output)

    results=source/'movement-comparison'
    original=pd.read_csv(results/'metrics.csv'); adaptive=pd.read_csv(results/'adaptive-metrics.csv')
    combined=pd.concat([original,adaptive[adaptive.candidate.str.startswith('adaptive-')]],ignore_index=True)
    fig,axs=plt.subplots(1,3,figsize=(12,4),sharey=True)
    for ax,scale,label in zip(axs,SCALES,LABELS):
        x=combined[(combined.scale==scale)&(combined.split=='evaluation')].copy()
        baseline=x[x.candidate=='persistence'].iloc[0].relative_mae
        x=x[x.candidate.str.contains('@')]; ax.scatter(x.relative_mae*100,x.balanced_accuracy*100,s=14,alpha=.35,color=BLUE)
        winner=x[x.candidate==NAMES[scale]].iloc[0]; ax.scatter(winner.relative_mae*100,winner.balanced_accuracy*100,s=95,marker='*',color=ORANGE,zorder=3,label='Deployed candidate')
        ax.axvline(baseline*100,ls='--',color=TEAL,label='Persistence MAE'); ax.axhline(50,ls=':',color='gray'); ax.set(title=label,xlabel='Relative MAE (%)'); ax.grid(alpha=.15)
    axs[0].set_ylabel('Balanced direction accuracy (%)'); axs[-1].legend(fontsize=8,loc='best')
    fig.suptitle('Movement model trade-off | later historical evaluation',fontsize=16,fontweight='bold'); finish(fig,'movement-tradeoff.png',output)

    legacy=pd.read_csv(source/'target-comparison/configuration-metrics.csv'); blends=pd.read_csv(source/'target-comparison/exploratory-configuration-metrics.csv')
    fig,axs=plt.subplots(1,3,figsize=(12,4)); measures=[('band_loss','Combined pinball loss',1),('full_coverage','Full range coverage (%)',100),('width','Relative width (%)',100)]
    for ax,(metric,title,factor) in zip(axs,measures):
        before=[]; after=[]
        for scale in SCALES:
            old=legacy[(legacy.scale==scale)&(legacy.split=='evaluation')&(legacy.configuration=='legacy-bands-midpoint')].iloc[0]
            new=blends[(blends.scale==scale)&(blends.split=='evaluation')&(blends.configuration==('legacy-bands-persistence' if scale=='day' else 'legacy-benchmark-blend'))].iloc[0]
            before.append(old[metric]*factor); after.append(new[metric]*factor)
        x=np.arange(3); ax.bar(x-.18,before,.36,color=BLUE,label='Legacy'); ax.bar(x+.18,after,.36,color=ORANGE,label='Chosen'); ax.set_xticks(x,LABELS,rotation=10); ax.set_title(title); ax.grid(axis='y',alpha=.15)
    axs[0].legend(fontsize=9); fig.suptitle('Range calibration | coverage, width and loss must be considered together',fontsize=15,fontweight='bold'); finish(fig,'band-tradeoff.png',output)

    intervals=pd.read_csv(results/'recommended-uncertainty.csv').set_index('scale')
    fig,axs=plt.subplots(1,2,figsize=(11,4.5)); points=[]; low=[]; high=[]
    for scale,label in zip(SCALES,LABELS):
        x=combined[(combined.scale==scale)&(combined.candidate==NAMES[scale])]
        seq=x[x.split.str.match(r'(development|evaluation)-20\d\d')].copy(); seq['year']=seq.split.str[-4:].astype(int); seq=seq.sort_values('year')
        axs[0].plot(seq.year,seq.balanced_accuracy*100,'o-',label=label)
        point=x[x.split=='evaluation'].iloc[0].balanced_accuracy*100; points.append(point); low.append(point-intervals.loc[scale,'balanced_low']*100); high.append(intervals.loc[scale,'balanced_high']*100-point)
    axs[0].axhline(50,ls=':',color='gray'); axs[0].axvline(2024.5,ls='--',color='gray'); axs[0].set(xlabel='Year',ylabel='Balanced accuracy (%)',title='Selected candidates across years'); axs[0].set_xticks(range(2022,2027)); axs[0].legend(fontsize=9)
    axs[1].errorbar(points,np.arange(3),xerr=[low,high],fmt='o',color=BLUE,capsize=5); axs[1].axvline(50,ls=':',color='gray'); axs[1].set_yticks(range(3),LABELS); axs[1].set(xlabel='Balanced accuracy (%)',title='Later-period block bootstrap intervals'); axs[1].grid(alpha=.15)
    fig.suptitle('Directional stability and statistical uncertainty',fontsize=16,fontweight='bold'); finish(fig,'direction-stability.png',output)

    paths=pd.read_csv(results/'recommended-forecasts.csv.gz'); fig,axs=plt.subplots(2,3,figsize=(12,6))
    for i,origin in enumerate(('2025-01-01','2026-01-01')):
        for j,(scale,label) in enumerate(zip(SCALES,LABELS)):
            x=paths[(paths.scale==scale)&(paths.origin==origin)].sort_values('lead'); ax=axs[i,j]
            ax.axhline(0,color='gray',ls='--',label='Persistence')
            ax.plot([0,*x.lead],[0,*((x.actual_close/x.reference_usd-1)*100)],'o-',color=BLUE,label='Actual close')
            ax.plot([0,*x.lead],[0,*((x.forecast_close/x.reference_usd-1)*100)],'o-',color=TEAL,label='Forecast close')
            ax.set(title=f'{label} | {origin}',xlabel='Forecast lead',ylabel='Price change (%)'); ax.set_xticks(range(len(x)+1)); ax.grid(alpha=.15)
    handles,labels=axs[0,0].get_legend_handles_labels(); fig.legend(handles,labels,ncol=3,loc='lower center',frameon=False)
    fig.suptitle('Forecast trajectories from two fixed historical issue dates',fontsize=16,fontweight='bold'); fig.tight_layout(rect=(0,.06,1,.95)); fig.savefig(output/'forecast-paths.png',dpi=175,bbox_inches='tight'); plt.close(fig)

    ablation=pd.read_csv(results/'feature-ablation.csv'); ablation=ablation[ablation.split=='evaluation']
    fig,axs=plt.subplots(1,2,figsize=(11,4.2)); names=['btc-core','btc-technical','btc-market','all']; colors=[BLUE,'#5683A5',TEAL,ORANGE]
    for ax,metric,title in zip(axs,('relative_mae','balanced_accuracy'),('Relative MAE (%)','Balanced direction accuracy (%)')):
        for i,(name,color) in enumerate(zip(names,colors)):
            x=ablation[ablation.candidate==name].set_index('scale').loc[SCALES]; ax.bar(np.arange(3)+(i-1.5)*.19,x[metric]*100,.19,label=name,color=color)
        ax.set_xticks(range(3),LABELS); ax.set_title(title); ax.grid(axis='y',alpha=.15)
    axs[1].axhline(50,color='gray',ls=':',lw=1); axs[0].legend(fontsize=8,loc='best')
    fig.suptitle('Fixed-config feature-group sensitivity | 2025–2026',fontsize=16,fontweight='bold'); finish(fig,'feature-ablation.png',output)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=ROOT/'state/research-snapshot')
    parser.add_argument('--output',type=Path,default=ROOT/'docs/figures')
    args=parser.parse_args(); args.output.mkdir(parents=True,exist_ok=True)
    evidence=ROOT/'research/results/data-analysis'; evidence.mkdir(parents=True,exist_ok=True)
    data_figures(args.data,args.output,evidence); model_figures(args.output)
