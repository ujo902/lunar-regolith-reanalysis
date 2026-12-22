"""Descriptive matched-reactor analysis of provisional Figure 8 digitization."""
from pathlib import Path
import numpy as np
import pandas as pd
import common as C

src = Path(C.DATA)/'expanded'/'zhang2026_fig8_digitized.csv'
d = pd.read_csv(src)
keys = ['temperature_C','time_min']
p = d.pivot(index=keys, columns='reactor', values='reduction_degree_pct').reset_index()
p.columns.name = None
p = p.rename(columns={'fixed':'fixed_pct','fluidized':'fluidized_pct'})
p['matched'] = p.fixed_pct.notna() & p.fluidized_pct.notna()
p['gain_percentage_points'] = p.fluidized_pct-p.fixed_pct
p['enhancement_factor'] = p.fluidized_pct/p.fixed_pct.where(p.fixed_pct>0)
# Oxygen-equivalent yield on initial simulant mass basis, using authors' nominal ilmenite normalization.
ceiling = 9.9*15.999/(55.845+47.867+3*15.999)
for r in ['fixed','fluidized']:
    p[r+'_O_equivalent_wt_pct'] = ceiling*p[r+'_pct']/100
# Illustrative rounding sensitivity only, not a confidence interval.
p['gain_rounding_low_pp'] = p.gain_percentage_points-1
p['gain_rounding_high_pp'] = p.gain_percentage_points+1
p.to_csv(Path(C.TABLES)/'reactor_matched_comparison.csv',index=False)
# Time to reach thresholds: interpolate only between observed markers.
def crossing(s,target):
    s=s.sort_values('time_min'); t=s.time_min.to_numpy(); y=s.reduction_degree_pct.to_numpy()
    if y[0]>=target: return np.nan, 'at or before first marker'
    for j in range(1,len(y)):
        if y[j]>=target and y[j-1]<target:
            return t[j-1]+(target-y[j-1])*(t[j]-t[j-1])/(y[j]-y[j-1]), 'interpolated within observed range'
    return np.nan,'not reached within visible range'
rows=[]
for T in sorted(d.temperature_C.unique()):
    for target in [10,25,50,75,90]:
        row={'temperature_C':T,'target_pct':target}
        for r in ['fixed','fluidized']:
            s=d[(d.temperature_C==T)&(d.reactor==r)]
            row[r+'_time_min'],row[r+'_status']=crossing(s,target)
        a,b=row['fixed_time_min'],row['fluidized_time_min']
        row['time_saving_min']=a-b
        row['time_saving_pct']=100*(a-b)/a if np.isfinite(a) and a>0 else np.nan
        rows.append(row)
th=pd.DataFrame(rows); th.to_csv(Path(C.TABLES)/'reactor_threshold_times.csv',index=False)
end=p[p.time_min.eq(200)].copy(); end.to_csv(Path(C.TABLES)/'reactor_200min_comparison.csv',index=False)
plt=C.style(); fig,ax=plt.subplots(1,3,figsize=(7,2.9))
colors=plt.cm.viridis(np.linspace(.08,.88,5))
for i,T in enumerate(sorted(d.temperature_C.unique())):
    for j,r in enumerate(['fixed','fluidized']):
        s=d[(d.temperature_C==T)&(d.reactor==r)].sort_values('time_min')
        ax[j].plot(s.time_min,s.reduction_degree_pct,'o-',ms=2.5,color=colors[i],label=f'{T} °C')
    s=p[(p.temperature_C==T)&p.matched]
    ax[2].plot(s.time_min,s.gain_percentage_points,'o-',ms=2.5,color=colors[i])
for j,title in enumerate(['Fixed bed','Fluidized bed','Matched gain']):
    C.panel_title(ax[j],'abc'[j],title); ax[j].set_xlabel('Time (min)'); ax[j].set_xlim(0,205)
    ax[j].set_ylabel('Nominal reduction (%)' if j<2 else 'Gain (percentage points)')
    if j<2: ax[j].set_ylim(0,105)
ax[0].legend(fontsize=5.8,loc='upper left'); ax[2].axhline(0,color=C.COL['muted'],lw=.7,ls='--')
fig.tight_layout(); C.save(fig,'fig8_reactor_effect'); plt.close(fig)
print('Nominal ilmenite oxygen inventory (wt%):',round(ceiling,4))
print('Matched pairs:',int(p.matched.sum()))
print(end[['temperature_C','fixed_pct','fluidized_pct','gain_percentage_points','enhancement_factor']].round(3).to_string(index=False))
print('\nThreshold times with both reactors observed:')
print(th.dropna(subset=['time_saving_min']).round(2).to_string(index=False))
