"""Index checks: decomposition of the full-record calibration shift into PET heat-index and distribution
components (Section 3.1), effect of the T >= 26.5 C Thornthwaite formula, and truncation counts (Table S2)."""
import os; os.makedirs('results_rev', exist_ok=True)
import sys, os
import numpy as np, pandas as pd
from spei import spei, thornthwaite, accumulate, _standardize
from dataset import load_station, STATIONS
from scipy import stats
lat=STATIONS.set_index('Station').Latitude; name=STATIONS.set_index('Station').Name
rows=[];trunc=[];hot=[]
FLOOR=stats.norm.ppf(1e-10)
for code in STATIONS.Station:
    d=load_station(code); m=d.Month.values; y=d.Year.values
    ref=y<=2004; test=y>=2015; full=np.ones_like(ref)
    # PET variants
    pet_tr=thornthwaite(d['T'],m,lat[code],ref,False); pet_fu=thornthwaite(d['T'],m,lat[code],full,False)
    pet_hot=thornthwaite(d['T'],m,lat[code],ref,True)
    hotfrac=(np.where(d['T']<0,0,d['T'])>=26.5).mean()
    for k in (3,6,12):
        D_tr=accumulate(d.P-pet_tr,k); D_fu=accumulate(d.P-pet_fu,k); D_hot=accumulate(d.P-pet_hot,k)
        z_lf=np.clip(_standardize(D_tr,m,ref,'spei'),-3,3)
        z_full=np.clip(_standardize(D_fu,m,full,'spei'),-3,3)
        z_pet=np.clip(_standardize(D_fu,m,ref,'spei'),-3,3)   # full-record PET, train-only distribution
        z_dist=np.clip(_standardize(D_tr,m,full,'spei'),-3,3) # train-only PET, full distribution
        tt=test&~np.isnan(z_lf)
        rows.append(dict(station=name[code],k=k,total=np.mean(z_full[tt]-z_lf[tt]),
            pet_only=np.mean(z_pet[tt]-z_lf[tt]),dist_only=np.mean(z_dist[tt]-z_lf[tt])))
        z_h=np.clip(_standardize(D_hot,m,ref,'spei'),-3,3)
        hot.append(dict(station=name[code],k=k,hot_frac_all=hotfrac,
            hot_frac_test=(np.where(d['T'][test]<0,0,d['T'][test])>=26.5).mean(),
            mean_diff_test=np.mean(z_h[tt]-z_lf[tt]),mad_test=np.mean(np.abs(z_h[tt]-z_lf[tt])),
            r_test=np.corrcoef(z_h[tt],z_lf[tt])[0,1],
            sev_lf=np.mean(z_lf[tt]<=-1.5),sev_hot=np.mean(z_h[tt]<=-1.5)))
        zr=_standardize(D_tr,m,ref,'spei')
        for per,msk in (('train',y<=2004),('val',(y>2004)&(y<=2014)),('test',test)):
            v=zr[msk&~np.isnan(zr)]
            trunc.append(dict(station=name[code],k=k,period=per,n=len(v),
              finite_low=int(((v<-3)&(v>FLOOR+1e-6)).sum()),floor_low=int((v<=FLOOR+1e-6).sum()),
              finite_high=int(((v>3)&(v<-FLOOR-1e-6)).sum()),floor_high=int((v>=-FLOOR-1e-6).sum())))
pd.set_option('display.width',200)
R=pd.DataFrame(rows); print(R.round(3).to_string()); print('max total',R.total.abs().max())
H=pd.DataFrame(hot); print(H.round(3).to_string())
T=pd.DataFrame(trunc); print(T.to_string()); print(T.groupby('period')[['n','finite_low','floor_low','finite_high','floor_high']].sum())
R.to_csv('results_rev/pet_decomp.csv',index=False);H.to_csv('results_rev/hot_sens.csv',index=False);T.to_csv('results_rev/trunc_counts.csv',index=False)
