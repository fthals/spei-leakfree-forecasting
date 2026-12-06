"""Absolute homogeneity tests (Pettitt, SNHT, Buishand; 20,000 Monte Carlo replicates) on annual P and T (Table S9)."""
import os; os.makedirs('results_rev', exist_ok=True)
import sys, os
import numpy as np, pandas as pd, pyhomogeneity as hg
from dataset import load_station, STATIONS
name = STATIONS.set_index('Station').Name
rows = []
for code in STATIONS.Station:
    d = load_station(code)
    ann = d.groupby('Year').agg(P=('P', 'sum'), T=('T', 'mean'))
    for v in ('P', 'T'):
        x = ann[v].values; yrs = ann.index.values
        r = dict(Station=name[code], Var=v)
        for tname, fn in (('Pettitt', hg.pettitt_test), ('SNHT', hg.snht_test), ('Buishand', hg.buishand_range_test)):
            res = fn(x, alpha=0.05, sim=20000)
            r[f'{tname}_p'] = res.p; r[f'{tname}_year'] = int(yrs[int(res.cp)]) if res.h else None
            if res.h:
                cp = int(res.cp); r[f'{tname}_shift'] = round(x[cp:].mean() - x[:cp].mean(), 2)
        n = len(x); r['vonNeumann_N'] = np.sum(np.diff(x) ** 2) / np.sum((x - x.mean()) ** 2)
        rows.append(r)
R = pd.DataFrame(rows); pd.set_option('display.width', 250)
print(R.round(3).to_string()); R.to_csv('results_rev/homogeneity.csv', index=False)
# detrended T (warming trend is a known climate signal, not an inhomogeneity)
rows = []
for code in STATIONS.Station:
    d = load_station(code); ann = d.groupby('Year')['T'].mean(); yrs = ann.index.values
    x = ann.values - np.polyval(np.polyfit(yrs, ann.values, 1), yrs)
    res = hg.pettitt_test(x, sim=20000); res2 = hg.snht_test(x, sim=20000)
    rows.append(dict(Station=name[code], Pettitt_p=res.p, Pettitt_year=int(yrs[int(res.cp)]) if res.h else None, SNHT_p=res2.p, SNHT_year=int(yrs[int(res2.cp)]) if res2.h else None))
print(pd.DataFrame(rows).round(3).to_string())
