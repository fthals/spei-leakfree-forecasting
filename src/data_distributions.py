"""SPEI with alternative distributions (log-logistic, Pearson III, GEV; L-moment fits) in the test period (Table S10)."""
import os; os.makedirs('results_rev', exist_ok=True)
import sys, os
import numpy as np, pandas as pd
from scipy import stats
from spei import thornthwaite, accumulate, _standardize
from dataset import load_station, STATIONS
lat = STATIONS.set_index('Station').Latitude; name = STATIONS.set_index('Station').Name
FLOOR = stats.norm.ppf(1e-10)
rows = []
for code in STATIONS.Station:
    d = load_station(code); m = d.Month.values; y = d.Year.values; ref = y <= 2004; te = y >= 2015
    D = (d.P - thornthwaite(d['T'], m, lat[code], ref, False)).values
    for k in (3, 6, 12):
        A = accumulate(D, k); Z = {}
        for dist in ('glo', 'pe3', 'gev'):
            os.environ['SPEI_DIST'] = dist; Z[dist] = _standardize(A, m, ref, 'spei')
        for dist, z in Z.items():
            tr = z[ref & ~np.isnan(z)]; tt = z[te]
            zc = np.clip(z, -3, 3); gc = np.clip(Z['glo'], -3, 3)
            rows.append(dict(Station=name[code], k=k, dist=dist,
                             sw_p=stats.shapiro(tr).pvalue, skew=stats.skew(tr), sd_tr=tr.std(),
                             floor_test=int((tt <= FLOOR + 1e-6).sum()), below3_test=int((tt < -3).sum()),
                             mean_test=np.mean(zc[te]), diff_vs_glo=np.mean(zc[te] - gc[te]),
                             r_vs_glo=np.corrcoef(zc[te], gc[te])[0, 1], drought_test=np.mean(zc[te] <= -1)))
R = pd.DataFrame(rows); R.to_csv('results_rev/dist_index.csv', index=False)
pd.set_option('display.width', 200)
print(R.groupby('dist')[['sw_p', 'skew', 'sd_tr', 'floor_test', 'below3_test', 'mean_test', 'diff_vs_glo', 'r_vs_glo', 'drought_test']].agg(['mean']).round(3))
print(R.groupby('dist').sw_p.apply(lambda s: int((s < 0.05).sum())), R.groupby('dist')[['floor_test', 'below3_test']].sum())
print(R.pivot_table(index=['Station', 'k'], columns='dist', values=['diff_vs_glo', 'drought_test', 'floor_test']).round(2).to_string())
