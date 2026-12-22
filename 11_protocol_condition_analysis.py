"""Within-study condition sensitivity; no pooling of incompatible endpoints."""
from pathlib import Path
import numpy as np
import pandas as pd
import common as C

src = pd.read_csv(Path(C.DATA)/'expanded/expanded_regolith_source_records.csv')
a = src[(src.study=='Allen 1994') & (src.endpoint=='solid mass loss')].copy()
# Compare the common 180-minute endpoint, even for the 210-minute run.
a = a[a.measurement_time_min.eq(180)].copy()
a['conditional_FeII_inventory_wt'] = a.FeO_wt*15.999/71.844
a['apparent_inventory_ratio_pct'] = 100*a.value/a.conditional_FeII_inventory_wt
# Common temperature span for both materials.
rows=[]
for material,g in a.groupby('material_family'):
    z=g.set_index('temperature_C').value
    lo,hi=z.loc[900],z.loc[1050]
    rows.append(dict(material_family=material,endpoint='solid mass loss',temperature_low_C=900,temperature_high_C=1050,low_wt=lo,high_wt=hi,gain_wt=hi-lo,relative_gain_pct=100*(hi/lo-1)))
s=pd.DataFrame(rows)
g=src[(src.study=='Gibson 1994') & (src.endpoint=='water-derived oxygen') & src.value.notna()].copy()
g['conditional_FeII_inventory_wt']=g.FeO_wt*15.999/71.844
g['apparent_inventory_ratio_pct']=100*g.value/g.conditional_FeII_inventory_wt
# Matched nominal pressure or temperature subsets; sample mass and duration are not controlled.
g['comparison_set']=np.select([g.pressure_psia.eq(14.7),g.temperature_C.eq(1000)],['pressure_14.7_psia','temperature_1000C'],default='other')
for name,df in [('protocol_allen_temperature',a),('protocol_allen_summary',s),('protocol_gibson_conditions',g)]:
    df.to_csv(Path(C.TABLES)/(name+'.csv'),index=False)
plt=C.style()
fig,ax=plt.subplots(1,3,figsize=(7,2.7))
for material,group in a.groupby('material_family'):
    group=group.sort_values('temperature_C')
    ax[0].plot(group.temperature_C,group.value,'o-',label=str(material),ms=4)
ax[0].set(xlabel='Temperature (°C)',ylabel='Mass loss at 180 min (wt%)',title='a  Allen: lunar materials'); ax[0].legend(title='Apollo sample',fontsize=6)
for j,(mask,col,label,title) in enumerate([(g.pressure_psia.eq(14.7),'temperature_C','Temperature (°C)','b  Gibson: 14.7 psia'),(g.temperature_C.eq(1000),'pressure_psia','Pressure (psia)','c  Gibson: 1000 °C')],1):
    d=g[mask]
    ax[j].scatter(d[col],d.value,s=20,color=C.COL['accent'])
    for _,r in d.iterrows(): ax[j].annotate(r.split_or_run,(r[col],r.value),xytext=(3,4),textcoords='offset points',fontsize=6)
    ax[j].set(xlabel=label,ylabel='Water-derived oxygen (wt%)',title=title,ylim=(2.5,5.0)); ax[j].margins(x=.2)
fig.tight_layout(); C.save(fig,'fig9_protocol_conditions'); plt.close(fig)
print(s.to_string(index=False)); print(g[['split_or_run','temperature_C','pressure_psia','value','apparent_inventory_ratio_pct']].to_string(index=False))
