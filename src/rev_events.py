import numpy as np, pandas as pd, rev_load as R, events_rev as E
pd.set_option("display.width", 250)
EVM = ["Persistence", "Clim-Acc", "Ridge", "LSTM", "ANFIS-GA", "LSTM-MV", "PatchTST", "iTransformer", "TimeXer", "ANFIS-GA-MV", "Ensemble"]
rec = R.add_multimodel(R.load(), [m for m in R.MODELS13 if m != "Persistence"])
ev, taus = E.run(rec, EVM); ev.to_pickle("results_rev/events.pkl"); taus.to_csv("results_rev/thresholds.csv", index=False)
s = E.summarise(ev); s.to_csv("results_rev/events_summary.csv"); print(s.round(3).to_string())
t = taus.groupby("Model").tau
print(pd.DataFrame({"median": t.median(), "min": t.min(), "max": t.max(), "at_upper": t.apply(lambda x: (x >= -0.001).mean()), "at_lower": t.apply(lambda x: (x <= -1.999).mean())}).round(2).to_string())
rows = []
for (m, h), g in ev.groupby(["Model", "Lead"]):
    q = g[["on_hit", "on_miss", "on_false", "te_hit", "te_miss", "te_false", "TP", "FN", "FP"]].sum()
    n = q.on_hit + q.on_miss; nf = q.on_hit + q.on_false; nt = q.te_hit + q.te_miss
    lag = sum(g.on_lag, [])
    lo, hi = E.wilson(q.on_hit, n); flo, fhi = E.wilson(q.on_false, nf)
    rows.append(dict(Model=m, Lead=h, n_on=n, on_POD=q.on_hit / n, lo=lo, hi=hi, on_FAR=q.on_false / nf, flo=flo, fhi=fhi,
                     false_on=q.on_false, lag=np.mean(lag), abslag=np.mean(np.abs(lag)), n_te=nt, te_POD=q.te_hit / nt,
                     te_FAR=q.te_false / (q.te_hit + q.te_false), CSI=q.TP / (q.TP + q.FN + q.FP)))
L = pd.DataFrame(rows); L.to_csv("results_rev/events_lead.csv", index=False)
print(L[L.Model.isin(["Persistence", "Clim-Acc", "Ridge", "iTransformer", "TimeXer", "ANFIS-GA-MV"])].round(2).to_string())
k = E.summarise(ev, ("Model", "k")); print(k.loc[["Persistence", "Clim-Acc", "TimeXer"], ["n_onsets", "on_POD", "on_FAR", "te_POD", "CSI"]].round(2).to_string())
