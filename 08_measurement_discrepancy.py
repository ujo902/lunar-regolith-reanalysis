"""Paired endpoint comparison. Run from the project code directory or root."""
from pathlib import Path
import numpy as np
import pandas as pd
import common as C

src = Path(C.DATA) / 'expanded' / 'expanded_regolith_source_records.csv'
d = pd.read_csv(src)
d = d[d.study.isin(['Gibson 1994', 'Zhang 2026'])].copy()
keys = ['study','split_or_run','temperature_C','unit']
fields = ['value','quality_flag','reported_uncertainty']
a = d[d.endpoint.eq('solid mass loss')][keys+fields].rename(columns={'value':'mass_loss','quality_flag':'mass_flag','reported_uncertainty':'mass_uncertainty'})
b = d[d.endpoint.eq('water-derived oxygen')][keys+fields].rename(columns={'value':'water_oxygen','quality_flag':'water_flag','reported_uncertainty':'water_uncertainty'})
p = a.merge(b,on=keys,how='outer',validate='one_to_one')
p['complete_pair'] = p.mass_loss.notna() & p.water_oxygen.notna() & p.mass_loss.gt(0)
p['flagged_mass_loss'] = p.mass_flag.eq('anomalously high')
p['difference'] = p.mass_loss-p.water_oxygen
p['relative_discrepancy_pct'] = 100*p.difference/p.mass_loss.where(p.complete_pair)
p['agreement_pct'] = 100*p.water_oxygen/p.mass_loss.where(p.complete_pair)
p.to_csv(Path(C.TABLES)/'measurement_discrepancy_pairs.csv',index=False)
v=p[p.complete_pair].copy()
g=v[v.study.eq('Gibson 1994')].copy(); z=v[v.study.eq('Zhang 2026')].sort_values('temperature_C').copy()
rows=[]
for label,s in [('Gibson all complete pairs',g),('Gibson excluding flagged',g[~g.flagged_mass_loss]),('Zhang calibration pairs',z)]:
    rows.append(dict(scope=label,n_pairs=len(s),unit=s.unit.iloc[0],mean_signed_difference=s.difference.mean(),mean_absolute_difference=s.difference.abs().mean(),mean_absolute_relative_discrepancy_pct=s.relative_discrepancy_pct.abs().mean(),mean_agreement_pct=s.agreement_pct.mean()))
summary=pd.DataFrame(rows)
summary.to_csv(Path(C.TABLES)/'measurement_discrepancy_summary.csv',index=False)
plt=C.style()
fig,ax=plt.subplots(1,2,figsize=(7,3.1))
for flagged,s in g.groupby('flagged_mass_loss'):
    ax[0].scatter(s.mass_loss,s.water_oxygen,marker='x' if flagged else 'o',color=C.COL['accent'] if flagged else C.COL['lunar'],label='Flagged mass loss' if flagged else 'Other complete pairs',zorder=3)
    for r in s.itertuples():
        ax[0].annotate(r.split_or_run,(r.mass_loss,r.water_oxygen),xytext=(3,5),textcoords='offset points',fontsize=6.2)
ax[0].plot([0,7.5],[0,7.5],'--',color=C.COL['muted'],lw=1,label='1:1 agreement')
ax[0].set(xlim=(0,7.5),ylim=(0,7.5),xlabel='Solid mass loss (wt%)',ylabel='Water-derived oxygen (wt%)')
ax[0].legend(loc='upper left',fontsize=6.2)
C.panel_title(ax[0],'a','Lunar basalt 70035')
ax[1].plot(z.temperature_C,z.agreement_pct,'o-',color=C.COL['lunar'])
ax[1].axhline(100,ls='--',color=C.COL['muted'],lw=1,label='1:1 agreement')
for r in z.itertuples():
    ax[1].annotate(f'{r.agreement_pct:.1f}%',(r.temperature_C,r.agreement_pct),xytext=(0,6),textcoords='offset points',ha='center',fontsize=6.2)
ax[1].set(xlim=(610,1090),ylim=(0,110),xlabel='Temperature (°C)',ylabel='Measurement agreement (%)')
ax[1].legend(loc='lower right',fontsize=6.2)
C.panel_title(ax[1],'b','CUG-1B calibration')
fig.tight_layout(); C.save(fig,'fig7_measurement_discrepancy'); plt.close(fig)
print(v[['study','split_or_run','difference','agreement_pct','flagged_mass_loss']].round(4).to_string(index=False))
print('\n'+summary.round(4).to_string(index=False))
print('\nComplete pairs:',len(v),'| Incomplete pairs:',len(p)-len(v))
