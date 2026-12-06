"""Revision checks: Diebold-Mariano tests with bandwidth k+h-1 (Table S12) and severe-drought
scores without the targets whose untruncated SPEI is below -6 (Section 3.9).
Usage: python3 rev_checks_dm_tail.py [path to the SPEI_CLIP=0 copy of src, default ../src_noclip]
"""
import os, sys
NOCLIP = sys.argv[1] if len(sys.argv) > 1 else "../src_noclip"
import numpy as np, pandas as pd, rev_load as R, stats_rev as S
from scipy import stats
rec=R.load()
# DM with scale-dependent bandwidth L = k + h - 1
def dm(e1,e2,h,L):
    d=e1**2-e2**2; n=len(d); db=d.mean(); g=[np.sum((d[j:]-db)*(d[:n-j]-db))/n for j in range(L+1)]
    v=(g[0]+2*sum((1-j/(L+1))*g[j] for j in range(1,L+1)))/n
    s=db/np.sqrt(max(v,1e-12))*np.sqrt((n+1-2*h+h*(h-1)/n)/n); return s,2*stats.t.sf(abs(s),n-1)
for a,b in [('TimeXer','Persistence'),('iTransformer','Persistence'),('Clim-Acc','Persistence'),('TimeXer','Clim-Acc'),('TimeXer','iTransformer')]:
    r=[]
    for (c,k,h),d in rec.items():
        te=R.year_of(d['tgt'])>=2015; y=d['y'][te]
        s,p=dm(R.ens(d,a)[te]-y,R.ens(d,b)[te]-y,h,k+h-1); r.append((s,p))
    r=np.array(r); ph=S.holm(r[:,1]); pb=S.bh(r[:,1])
    print(a,b,'raw',int(((r[:,0]<0)&(r[:,1]<.05)).sum()),'/',int(((r[:,0]>0)&(r[:,1]<.05)).sum()),'holm',int(((r[:,0]<0)&(ph<.05)).sum()),'/',int(((r[:,0]>0)&(ph<.05)).sum()),'bh',int(((r[:,0]<0)&(pb<.05)).sum()),'/',int(((r[:,0]>0)&(pb<.05)).sum()))
# out-of-support exclusion: months whose unclipped SPEI <= -6 (from noclip extra files)
import glob,re
oos=set()
for f in glob.glob(os.path.join(NOCLIP, 'results_extra/preds/*_EXTRA.npz')):
    c,k,h=map(int,re.findall(r'(\d+)_k(\d+)_h(\d+)',f)[0]); z=np.load(f)
    for t,v in zip(z['t']+h,z['level']):
        if np.isfinite(v) and v<-6: oos.add((c,k,int(t)))
print('out-of-support target months', sorted(oos))
for m in ['Persistence','Clim-Acc','iTransformer','TimeXer']:
    se=b=n=0
    for (c,k,h),d in rec.items():
        te=(R.year_of(d['tgt'])>=2015)&np.array([(c,k,int(t)) not in oos for t in d['tgt']])
        y=d['y'][te]; sev=y<=-1.5; f=R.ens(d,m)[te]
        se+=np.sum((f-y)[sev]**2); b+=np.sum((f-y)[sev]); n+=sev.sum()
    print('excl OOS',m,'severe RMSE',round(np.sqrt(se/n),3),'bias',round(b/n,3),'n',n)
