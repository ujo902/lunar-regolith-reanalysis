"""Deterministic Chang'E-5 scenario sensitivity, not predictive intervals."""
import numpy as np
import pandas as pd
import common as C
rec, par = C.load_records()
ce = par.loc["Chang'E-5 soil"]
models = ['M3','M4']
omissions = ['none','NWA 12592','10084','60500']
rows=[]
# Target-specific measured allocation range from Li et al. Rietveld aliquots.
flo, fmean, fhi = np.array([4.3,4.5,4.6])*0.5265/ce.TiO2_wt
for model in models:
    for omit in omissions:
        r=rec if omit=='none' else rec.loc[rec.base_material.ne(omit)].reset_index(drop=True)
        for ft in [.25,.5,.75,1.]:
            for fl in [.25,.5,.75,1.]:
                fit=C.fit_full(model,r,par,ft,fl)
                for target in [flo,fmean,fhi,1.]:
                    y=float(C.predict_new(model,fit,ce.FeO_wt,ce.TiO2_wt,target,[True])[0])
                    rows.append(dict(model=model,omitted_material=omit,f_terrestrial=ft,f_lunar_training=fl,f_target=target,predicted_O_wt=y,A=fit.t[0],B=fit.t[1],w_shared_or_terrestrial=fit.t[2],w_lunar=fit.t[3] if model=='M4' else np.nan))
df=pd.DataFrame(rows)
df.to_csv(f'{C.TABLES}/uncertainty_scenarios.csv',index=False)
nom=df[df.f_terrestrial.eq(1)&df.f_lunar_training.eq(1)&df.f_target.eq(1)].copy()
nom.to_csv(f'{C.TABLES}/uncertainty_omission.csv',index=False)
summary=[]
for model in models:
    d=df[df.model.eq(model)]
    masks={'nominal allocation, omission only':d.f_terrestrial.eq(1)&d.f_lunar_training.eq(1)&d.f_target.eq(1), 'allocation only, no omission':d.omitted_material.eq('none')&d.f_target.ne(1), 'allocation and omission':d.f_target.ne(1)}
    for name,mask in masks.items():
        y=d.loc[mask,'predicted_O_wt']
        summary.append(dict(model=model,scenario=name,n=len(y),minimum=y.min(),maximum=y.max(),span=y.max()-y.min()))
s=pd.DataFrame(summary);s.to_csv(f'{C.TABLES}/uncertainty_summary.csv',index=False)
plt=C.style();fig,ax=plt.subplots(1,2,figsize=(7,3.1))
for j,m in enumerate(models):
    d=nom[nom.model.eq(m)].set_index('omitted_material').loc[omissions]
    ax[0].plot(np.arange(4),d.predicted_O_wt,'o-',label=m)
ax[0].set_xticks(range(4),['None','NWA 12592','Apollo 10084','Apollo 60500'],rotation=30,ha='right');ax[0].set_ylabel('Scenario oxygen yield (wt%)');ax[0].legend();C.panel_title(ax[0],'a','Material omission')
for j,row in s.iterrows():
    ax[1].plot([row.minimum,row.maximum],[j,j],'-o',lw=1.6,color=C.COL['lunar'] if row.model=='M3' else C.COL['accent'],ms=3)
ax[1].set_yticks(range(len(s)),[m+' '+n for m,n in zip(s.model,['omission','allocation','combined']*2)]);ax[1].invert_yaxis();ax[1].set_xlabel('Scenario oxygen yield (wt%)');C.panel_title(ax[1],'b','Sensitivity ranges')
fig.tight_layout();C.save(fig,'fig11_uncertainty_analysis');plt.close(fig)
print(nom[['model','omitted_material','predicted_O_wt']].round(4).to_string(index=False));print(s.round(4).to_string(index=False));print('Deterministic scenarios:',len(df))
