"""Revision checks: leave-one-station-out skill differences, evaluation restricted to forecasts
issued from January 2015, and exclusion of the Izmir targets whose window contains December 2015."""
import numpy as np, pandas as pd, rev_load as R, stats_rev as S
rec=R.load()
M=['Persistence','Clim-Acc','Ridge','ANFIS-GA-MV','iTransformer','TimeXer']
names={17030:'Samsun',17056:'Tekirdag',17100:'Igdir',17128:'Ankara',17220:'Izmir',17270:'Sanliurfa',17300:'Antalya'}
def ss_table(rec, sel=None):
    rows=[]
    for key,d in rec.items():
        te=R.year_of(d['tgt'])>=2015
        if sel is not None: te=te & sel(key,d)
        y=d['y'][te]; mp=np.mean((d['Persistence'][te]-y)**2)
        for m in M: rows.append(dict(key=key,code=key[0],Model=m,SS=1-np.mean((R.ens(d,m)[te]-y)**2)/mp))
    return pd.DataFrame(rows)
# 1 LOSO
t=ss_table(rec)
print('ALL', t.groupby('Model').SS.mean()[M].round(3).to_dict())
for c in names:
    g=t[t.code!=c].groupby('Model').SS.mean(); print('without',names[c], round(g['TimeXer'],3), round(g['Clim-Acc'],3), 'diff', round(g['TimeXer']-g['Clim-Acc'],3), 'iTr', round(g['iTransformer'],3))
g=t[~t.code.isin([17300,17270])].groupby('Model').SS.mean(); print('without Antalya+Sanliurfa', round(g['TimeXer']-g['Clim-Acc'],3))
p=t.pivot_table(index='key',columns='Model',values='SS'); print('TimeXer>Clim tasks', int((p.TimeXer>p['Clim-Acc']).sum()))
# 2 issue-time restriction: keep targets whose issue month t=tgt-h >= Jan 2015
t2=ss_table(rec, lambda key,d: (d['tgt']-key[2]) >= (2015-1950)*12)
print('issue>=2015', t2.groupby('Model').SS.mean()[M].round(3).to_dict())
# 3 Izmir Dec2015 exclusion: drop Izmir targets whose window contains Dec 2015
dec15=(2015-1950)*12+11
t3=ss_table(rec, lambda key,d: ~((key[0]==17220)&(d['tgt']>=dec15)&(d['tgt']-key[1]+1<=dec15)))
print('excl Izmir Dec15 windows', t3.groupby('Model').SS.mean()[M].round(3).to_dict())
