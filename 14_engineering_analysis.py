"""Conditional feedstock throughput; no energy or plant sizing claims."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent.parent
T=ROOT/'outputs/tables'; F=ROOT/'outputs/figures'
F.mkdir(parents=True,exist_ok=True)
def read(name): return pd.read_csv(T/name)
def mass(y):
    y=np.asarray(y,dtype=float)
    return np.divide(100.,y,out=np.full(y.shape,np.nan),where=y>0)
s=read('stoichiometric_parent_summary.csv')[['base_material','O2_yield_wt']].copy()
s['kg_feed_per_kg_O']=mass(s.O2_yield_wt)
s.to_csv(T/'engineering_feedstock_requirements.csv',index=False)
d=read('uncertainty_scenarios.csv'); n=read('uncertainty_omission.csv'); rows=[]
for model,g in d.groupby('model'):
    nominal=n.loc[(n.model==model)&(n.omitted_material=='none'),'predicted_O_wt'].iloc[0]
    for label,h in [('restricted',g[g.f_target<1]),('all',g)]:
        lo=h.predicted_O_wt.min(); hi=h.predicted_O_wt.max()
        rows.append(dict(model=model,scenario=label,n=len(h),yield_min=lo,yield_max=hi,nominal_yield=nominal,feed_min=100/hi,feed_max=100/lo,feed_nominal=100/nominal))
u=pd.DataFrame(rows);u.to_csv(T/'engineering_change5_requirements.csv',index=False)
r=read('reactor_200min_comparison.csv').copy()
for bed in ['fixed','fluidized']:
    r[bed+'_kg_feed_per_kg_O']=mass(r[bed+'_O_equivalent_wt_pct'])
r['feed_saving_pct']=100*(1-r.fluidized_kg_feed_per_kg_O/r.fixed_kg_feed_per_kg_O)
r.to_csv(T/'engineering_reactor_requirements.csv',index=False)
fig,ax=plt.subplots(1,2,figsize=(9,3.7))
for i,row in u.iterrows():
    ax[0].plot([row.feed_min,row.feed_max],[i,i],'-o',color='tab:blue' if row.model=='M3' else 'tab:orange');ax[0].plot(row.feed_nominal,i,'kD',ms=4)
ax[0].set_yticks(range(len(u)),[f'{m} {q}' for m,q in zip(u.model,u.scenario)]);ax[0].invert_yaxis();ax[0].set_xlabel('Feedstock (kg per kg O)');ax[0].set_title('(a) Chang\'E-5 scenarios')
for bed in ['fixed','fluidized']:
    ax[1].plot(r.temperature_C,r[bed+'_kg_feed_per_kg_O'],'o-',label=bed.capitalize())
ax[1].set_yscale('log');ax[1].set_xlabel('Temperature (°C)');ax[1].set_ylabel('Feedstock (kg per kg O-equivalent)');ax[1].set_title('(b) Reactor comparison, 200 min');ax[1].legend()
fig.tight_layout()
for ext in ['png','pdf','svg']: fig.savefig(F/f'fig12_engineering_implications.{ext}',dpi=350,bbox_inches='tight')
plt.close(fig)
print(s.round(3).to_string(index=False));print(u.round(3).to_string(index=False));print(r[['temperature_C','fixed_kg_feed_per_kg_O','fluidized_kg_feed_per_kg_O','feed_saving_pct']].round(3).to_string(index=False))
