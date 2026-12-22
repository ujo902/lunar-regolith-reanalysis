"""Two-oxide training-domain diagnostics; distances in wt%-coordinate units.
No cross-protocol data are used for fitting. No statistical inference from three lunar groups.
"""
import numpy as np
import pandas as pd
import common as C
from scipy.spatial import ConvexHull

rec, par = C.load_records()
F,T,I,N = C.descriptors(rec,par)
X = np.column_stack([F,T]); lunar = rec.origin.eq('lunar').to_numpy()
train = X[~lunar]; a = train[0]; b = train[-1]; v = b-a
assert np.allclose(a,par.loc['NU-LHT-2M',['FeO_wt','TiO2_wt']].astype(float))
assert np.allclose(b,par.loc['ilmenite',['FeO_wt','TiO2_wt']].astype(float))
assert np.allclose(
	v[0] * (train-a)[:, 1] - v[1] * (train-a)[:, 0],
	0, atol=1e-8
)
# Alternative scale: each oxide divided by terrestrial endmember range.
scale = np.abs(v)

def diagnostics(p, scale):
    q=(p-a)/scale; u=v/scale
    z=float(q@u/(u@u)); line=a+z*v; seg=a+np.clip(z,0,1)*v
    return z, np.linalg.norm((p-line)/scale), np.linalg.norm((p-seg)/scale), np.linalg.norm((train-p)/scale,axis=1).min()

# All-material hull is a descriptive diagnostic, not a validation fold.
hull=ConvexHull(np.unique(X,axis=0))
models={m:C.transfer_predictions(m,rec,par) for m in ['M1','M3','M6']}
lr=rec.loc[lunar].copy()
for m,p in models.items(): lr[m]=p
rows=[]
for name in [*lr.base_material.unique(),'Chang\'E-5 soil']:
    p=par.loc[name,['FeO_wt','TiO2_wt']].to_numpy(dtype=float)
    z,d,ds,dn=diagnostics(p,np.ones(2)); _,sd,ss,sn=diagnostics(p,scale)
    sub=lr[lr.base_material.eq(name)]
    row=dict(material=name,FeO_wt=p[0],TiO2_wt=p[1],projection_fraction=z,line_distance=d,segment_distance=ds,nearest_training_distance=dn,scaled_line_distance=sd,scaled_segment_distance=ss,scaled_nearest_distance=sn,outside_terrestrial_segment=bool(ds>1e-8),outside_full_training_hull=bool(np.any(hull.equations[:,:2]@p+hull.equations[:,2]>1e-8)),observed_yield=sub.O2_yield_wt.mean())
    for m in models:
        row[m+'_transfer_prediction']=sub[m].mean()
        row[m+'_absolute_error']=abs(sub[m].mean()-row['observed_yield'])
    rows.append(row)
df=pd.DataFrame(rows)
df.to_csv(f'{C.TABLES}/domain_diagnostics.csv',index=False)
pd.DataFrame(train,columns=['FeO_wt','TiO2_wt']).to_csv(f'{C.TABLES}/domain_training_coordinates.csv',index=False)
plt=C.style(); fig,ax=plt.subplots(1,2,figsize=(7,3.1))
ax[0].plot(train[:,0],train[:,1],'o--',color=C.COL['muted'],label='Terrestrial mixtures',ms=4)
for _,r in df.iterrows():
    p=np.array([r.FeO_wt,r.TiO2_wt]); foot=a+r.projection_fraction*v
    color=C.COL['accent'] if pd.isna(r.observed_yield) else C.COL['lunar']
    ax[0].plot([p[0],foot[0]],[p[1],foot[1]],':',color=color,lw=.9)
    ax[0].scatter(*p,color=color,s=24,zorder=4)
ax[0].scatter([],[],color=C.COL['lunar'],label='Lunar test materials'); ax[0].scatter([],[],color=C.COL['accent'],label="Chang'E-5")
ax[0].set(xlabel='FeO (wt%)',ylabel='TiO$_2$ (wt%)',aspect='equal'); ax[0].legend(loc='upper left',fontsize=6)
C.panel_title(ax[0],'a','Terrestrial training geometry')
labels=df.material.replace({'10084':'Apollo 10084','60500':'Apollo 60500',"Chang'E-5 soil":"Chang'E-5"})
y=np.arange(len(df)); ax[1].barh(y-.17,df.line_distance,.32,label='Mixing line',color=C.COL['lunar']); ax[1].barh(y+.17,df.nearest_training_distance,.32,label='Nearest training point',color=C.COL['light']); ax[1].set_yticks(y,labels); ax[1].invert_yaxis(); ax[1].set_xlabel('Distance (wt%-coordinate units)'); ax[1].legend(); C.panel_title(ax[1],'b','Chemical-domain distance')
fig.tight_layout(); C.save(fig,'fig10_domain_analysis'); plt.close(fig)
print(df.round(4).to_string(index=False))
