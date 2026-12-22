"""Conditional Fe(II)-inventory models; original static protocol only."""
import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear
import common as C
rec, par = C.load_records()
F,T,I,N = C.descriptors(rec,par)
y = rec.O2_yield_wt.to_numpy(); lunar = rec.origin.eq('lunar').to_numpy(); g=rec.composition_group.to_numpy()
k=15.999/71.844
names=['M1','M3','M6','P1','P2']
def fit_predict(name,tr,te):
    if name in ('P1','P2'):
        X=k*(F[:,None] if name=='P1' else np.c_[I,N])
        fit=lsq_linear(X[tr],y[tr],bounds=(0,1))
        return X[te]@fit.x,fit.x
    X=C.design(name,F,T,I,N,lunar)
    fit=C.make(name)().fit(X[tr],y[tr])
    return fit.predict(X[te]),None
rows=[]; preds=[]; coeff=[]
for name in names:
    p=np.zeros(len(y))
    for grp in np.unique(g):
        te=g==grp; p[te],a=fit_predict(name,~te,te)
        if a is not None: coeff.append(dict(model=name,fit='holdout_'+str(grp),alpha_bulk_or_ilm=a[0],alpha_other=a[1] if len(a)>1 else np.nan))
    q,a=fit_predict(name,~lunar,lunar)
    l=pd.DataFrame({'material':rec.loc[lunar,'base_material'].values,'y':y[lunar],'p':q}).groupby('material').mean()
    rows.append(dict(model=name,**C.metrics(rec,p),transfer_MAE_lunar=float(abs(l.p-l.y).mean()),transfer_MAE_records=float(abs(q-y[lunar]).mean())))
    for j,i in enumerate(np.where(lunar)[0]): preds.append(dict(model=name,test='terrestrial_to_lunar',record_id=rec.record_id.iloc[i],measured=y[i],predicted=q[j]))
    for i in range(len(y)): preds.append(dict(model=name,test='composition_holdout',record_id=rec.record_id.iloc[i],measured=y[i],predicted=p[i]))
    if a is not None:
        coeff.append(dict(model=name,fit='terrestrial_only',alpha_bulk_or_ilm=a[0],alpha_other=a[1] if len(a)>1 else np.nan))
        _,a=fit_predict(name,np.ones(len(y),bool),np.ones(len(y),bool))
        coeff.append(dict(model=name,fit='all_records',alpha_bulk_or_ilm=a[0],alpha_other=a[1] if len(a)>1 else np.nan))
summary=pd.DataFrame(rows)
summary.to_csv(f'{C.TABLES}/physical_model_performance.csv',index=False)
pd.DataFrame(preds).to_csv(f'{C.TABLES}/physical_model_predictions.csv',index=False)
pd.DataFrame(coeff).to_csv(f'{C.TABLES}/physical_model_coefficients.csv',index=False)
print(summary.round(4).to_string(index=False)); print(pd.DataFrame(coeff).query("fit == 'all_records'").to_string(index=False))
