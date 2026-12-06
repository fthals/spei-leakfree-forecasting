"""Drought onsets and terminations by scale and lead (Table S13), calibrated thresholds per task
(Table S14), advance warnings with a cluster bootstrap and the symmetric onset rule (Section 3.8)."""
import numpy as np, pandas as pd, rev_load as R, events_rev as E
rec=R.load()
M=['Persistence','Clim-Acc','iTransformer','TimeXer']
def fc_trans_sym(f, idx, tau, minrun):
    s=f<=tau; on=[]; off=[]
    for i in range(1,len(f)):
        if idx[i]!=idx[i-1]+1: continue
        if s[i] and not s[i-1] and all(s[i:i+minrun]) and i+minrun<=len(f): on.append(idx[i])
        if (not s[i]) and s[i-1]: off.append(idx[i])
    return on, off
def run(grid, minrun=1):
    rows=[]; taus=[]
    for (c,k,h),d in sorted(rec.items()):
        yr=R.year_of(d['tgt']); va=(yr>2004)&(yr<=2014); te=yr>=2015; y=d['y']; idx=d['tgt']
        oon,oterm=E.obs_events(y[te],idx[te])
        for m in M:
            f=R.ens(d,m); tau=float(grid[int(np.argmax([E.csi(y[va]<=-1,f[va]<=g) for g in grid]))])
            taus.append(dict(code=c,k=k,h=h,Model=m,tau=tau))
            fon,foff=fc_trans_sym(f[te],idx[te],tau,minrun)
            # matching with issue-date info
            fl=list(fon); hits=0; adv=0; lags=[]
            for o in oon:
                cand=[x for x in fl if abs(x-o)<=E.W]
                if cand:
                    x=min(cand,key=lambda x:(abs(x-o),x)); fl.remove(x); hits+=1; lags.append(x-o)
                    if x-h < o: adv+=1   # forecast issued before observed onset
            b=E.match(oterm,foff)
            rows.append(dict(code=c,k=k,h=h,Model=m,n_on=len(oon),on_hit=hits,on_adv=adv,on_false=len(fl),lag=lags,n_te=len(oterm),te_hit=b[0],te_false=b[2]))
    return pd.DataFrame(rows), pd.DataFrame(taus)
G0=E.GRID
ev,ta=run(G0)
g=ev.groupby(['Model','k','h'])[['n_on','on_hit','on_adv','on_false','n_te','te_hit','te_false']].sum()
g['on_POD']=g.on_hit/g.n_on; g['on_FAR']=g.on_false/(g.on_hit+g.on_false); g['adv_share']=g.on_adv/g.n_on; g['te_POD']=g.te_hit/g.n_te; g['te_FAR']=g.te_false/(g.te_hit+g.te_false)
g['lag']=ev.groupby(['Model','k','h']).lag.apply(lambda x: np.mean(sum(x,[])) if sum(x,[]) else np.nan)
g.to_csv('results_rev/events_scale_lead.csv'); ta.to_csv('results_rev/thresholds_task.csv',index=False)
pd.set_option('display.width',250)
gl=ev.groupby(['Model','h'])[['n_on','on_hit','on_adv','on_false']].sum(); gl['POD']=gl.on_hit/gl.n_on; gl['ADV']=gl.on_adv/gl.n_on; gl['FAR']=gl.on_false/(gl.on_hit+gl.on_false); print(gl.round(3).to_string())
# paired cluster bootstrap (21 station-scale clusters) for TimeXer - Persistence onset POD and advance share, per lead
rng=np.random.default_rng(0)
for h in (1,3,6):
    sub=ev[ev.h==h]; cl=sorted(set(zip(sub.code,sub.k)))
    def stat(sel):
        r={}
        for m in ('TimeXer','Persistence'):
            s=pd.concat([sub[(sub.code==c)&(sub.k==k)&(sub.Model==m)] for c,k in sel])
            r[m]=(s.on_hit.sum()/s.n_on.sum(), s.on_adv.sum()/s.n_on.sum())
        return r['TimeXer'][0]-r['Persistence'][0], r['TimeXer'][1]-r['Persistence'][1]
    est=stat(cl); bs=np.array([stat([cl[i] for i in rng.integers(0,len(cl),len(cl))]) for _ in range(1000)])
    print('lead',h,'POD diff',round(est[0],3),np.round(np.percentile(bs[:,0],[2.5,97.5]),3),'ADV diff',round(est[1],3),np.round(np.percentile(bs[:,1],[2.5,97.5]),3))
# symmetric rule
ev2,_=run(G0,minrun=2)
g2=ev2.groupby(['Model','h'])[['n_on','on_hit','on_false']].sum(); g2['POD']=g2.on_hit/g2.n_on; g2['FAR']=g2.on_false/(g2.on_hit+g2.on_false); print('SYM min2'); print(g2.round(3).to_string())
# extended grid
G1=np.round(np.arange(-2.0,0.501,0.05),2)
ev3,ta3=run(G1)
print('grid to +0.5: share at upper edge', ta3.groupby('Model').tau.apply(lambda x:(x>=0.499).mean()).round(2).to_dict(), 'share >0', ta3.groupby('Model').tau.apply(lambda x:(x>0).mean()).round(2).to_dict())
g3=ev3.groupby(['Model','h'])[['n_on','on_hit','on_false']].sum(); g3['POD']=g3.on_hit/g3.n_on; g3['FAR']=g3.on_false/(g3.on_hit+g3.on_false); print(g3.round(3).to_string())
