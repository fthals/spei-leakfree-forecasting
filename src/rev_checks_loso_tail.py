"""Revision checks: leave-one-station-out table (Table 7) and severe-drought scores without the
pairs in which both target and issue-time SPEI are at the truncation limit (Section 3.9)."""
import numpy as np, pandas as pd, rev_load as R, stats_rev as S, events_rev as E
pd.set_option('display.width',250)
rec=R.add_multimodel(R.load(),[m for m in R.MODELS13 if m!='Persistence'])
NM={17030:'Samsun',17056:'Tekirdağ',17100:'Iğdır',17128:'Ankara',17220:'İzmir',17270:'Şanlıurfa',17300:'Antalya'}
out={}
# ---- 1. LOSO
A=pd.read_csv('results_rev/anchor_sel_p1.csv')
t=S.table(rec,['Persistence','Clim-Acc','iTransformer','TimeXer'])
rows=[]
for ex in [None]+list(NM)+[(17300,17270)]:
    exs=() if ex is None else (ex if isinstance(ex,tuple) else (ex,))
    g=t[~t.Code.isin(exs)].groupby('Model').SS.mean(); a=A[~A.code.isin(exs)].groupby('Model').SS.mean()
    lab='none' if ex is None else ('Antalya and Şanlıurfa' if isinstance(ex,tuple) else NM[ex])
    rows.append(dict(excluded=lab,TimeXer=g['TimeXer'],iTransformer=g['iTransformer'],ClimAcc=g['Clim-Acc'],d=g['TimeXer']-g['Clim-Acc'],TXS=a['TimeXer|S'],dS=a['TimeXer|S']-a['Clim-Acc']))
L=pd.DataFrame(rows); L.to_csv('results_rev/loso.csv',index=False); print(L.round(3).to_string())
# ---- 2. tail checks
rows=[]
from dataset import leakfree_spei
from spei import SPEI_CLIP
for (c,k,h),d in rec.items():
    te=R.year_of(d['tgt'])>=2015
    y=d['y'][te]; per=d['Persistence'][te]
    both=(y<=-2.999)&(per<=-2.999)
    for m in ['Persistence','Clim-Acc','iTransformer','TimeXer','ANFIS-GA-MV']:
        f=R.ens(d,m)[te]; e=f-y
        rows.append(dict(Model=m,n_both=both.sum(),sse_both=np.sum(e[both]**2),n_rest_out=0,
            sev=(y<=-1.5)&~both, ))
# simpler: compute RMSE severe excluding both-clipped
res=[]
for m in ['Persistence','Clim-Acc','iTransformer','TimeXer','ANFIS-GA-MV']:
    n=se=b=nb=seb=0
    for (c,k,h),d in rec.items():
        te=R.year_of(d['tgt'])>=2015; y=d['y'][te]; per=d['Persistence'][te]; f=R.ens(d,m)[te]
        both=(y<=-2.999)&(per<=-2.999); sev=(y<=-1.5)
        s1=sev&~both; n+=s1.sum(); se+=np.sum((f-y)[s1]**2); b+=np.sum((f-y)[s1])
        nb+=both.sum(); seb+=np.sum((f-y)[both]**2)
    res.append(dict(Model=m,n_both=nb,RMSE_both=np.sqrt(seb/max(nb,1)),n_sev_rest=n,RMSE_sev_rest=np.sqrt(se/n),bias_sev_rest=b/n))
T=pd.DataFrame(res); T.to_csv('results_rev/tail_both.csv',index=False); print(T.round(3).to_string())
