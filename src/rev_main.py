"""All revision numbers for the main experiment (seed-ensemble forecast product). Writes results_rev/*.csv"""
import os, json, numpy as np, pandas as pd
import rev_load as R, stats_rev as S, events_rev as E
from analysis import friedman
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
OUT = "results_rev"; os.makedirs(OUT, exist_ok=True)
M13 = R.MODELS13
LEARN = [m for m in M13 if m != "Persistence"]
ALL = M13 + R.EXTRA + ["Ensemble"]
rec = R.add_multimodel(R.load(), LEARN)
print("tasks", len(rec))

te = S.table(rec, ALL, "test"); te.to_csv(f"{OUT}/test_metrics.csv", index=False)
tr = S.table(rec, ALL, "train"); tr.to_csv(f"{OUT}/train_metrics.csv", index=False)
va = S.table(rec, ALL, "val"); va.to_csv(f"{OUT}/val_metrics.csv", index=False)
fr13, pw13 = friedman(te, "RMSE", M13)
fr, pw = friedman(te, "RMSE", ALL)
ov = te.groupby("Model")[["RMSE", "MAE", "RSR", "NSE", "R", "SS"]].mean()
ov["rank13"] = fr13["ranks"]; ov["rank_all"] = fr["ranks"]
ov["n_tasks_SS_pos"] = te.groupby("Model").SS.apply(lambda s: int((s > 0).sum()))
ov = ov.sort_values("rank_all"); ov.to_csv(f"{OUT}/overall.csv"); print(ov.round(3).to_string())
print("Friedman13", fr13["stat"], fr13["p"], fr13["cd"]); print("FriedmanAll", fr["stat"], fr["p"], fr["cd"])
pw.to_csv(f"{OUT}/wilcoxon_all.csv", index=False); pw13.to_csv(f"{OUT}/wilcoxon_13.csv", index=False)
def W(a, b):
    r = pw[((pw.A == a) & (pw.B == b)) | ((pw.A == b) & (pw.B == a))].iloc[0]; return round(r.p_holm, 4)
for a, b in [("TimeXer", "iTransformer"), ("TimeXer", "Clim-Acc"), ("iTransformer", "Clim-Acc"), ("TimeXer", "Ensemble"),
             ("Ensemble", "Clim-Acc"), ("ANFIS-GA-MV", "ANFIS-GA"), ("ANFIS-GA-MV", "Ridge"), ("Ridge", "Clim-Acc"),
             ("LSTM", "Persistence"), ("ANFIS-GA", "Persistence"), ("ANFIS-SA", "ANFIS-GA"), ("ANFIS-GA", "ANFIS-HB"),
             ("ANFIS-GA-MV", "ANFIS-HB-MV"), ("ANFIS-GA-MV", "PatchTST"), ("ANFIS-GA-MV", "LSTM-MV")]:
    print("Wilcoxon-Holm", a, b, W(a, b))

trs = tr.groupby("Model")[["RMSE", "RSR", "NSE", "SS"]].mean().add_suffix("_train")
tes = te.groupby("Model")[["RMSE", "RSR", "NSE", "SS"]].mean().add_suffix("_test")
tt = trs.join(tes).loc[ov.index]; tt.to_csv(f"{OUT}/train_vs_test.csv"); print(tt.round(3).to_string())

sl = te.groupby(["k", "Lead", "Model"]).SS.mean().unstack(); sl.to_csv(f"{OUT}/scale_lead_SS.csv")
nse = te.groupby(["k", "Lead", "Model"]).NSE.mean().unstack(); nse.to_csv(f"{OUT}/scale_lead_NSE.csv")
st = te.groupby(["Station", "Model"]).SS.mean().unstack(); st.to_csv(f"{OUT}/station_SS.csv")
show = ["Persistence", "Clim-Acc", "Ridge", "ANFIS-GA", "ANFIS-GA-MV", "LSTM-MV", "PatchTST", "iTransformer", "TimeXer", "Ensemble"]
print(sl[show].round(3).to_string()); print(st[show].round(3).to_string()); print(nse[show].round(3).to_string())

pairs = [("TimeXer", "iTransformer"), ("TimeXer", "Clim-Acc"), ("iTransformer", "Clim-Acc"), ("TimeXer", "Ridge"),
         ("Ensemble", "TimeXer"), ("ANFIS-GA-MV", "ANFIS-GA"), ("ANFIS-GA-MV", "Ridge"), ("Clim-Acc", "Ridge"), ("LSTM", "Persistence")]
bmods = ["Persistence"] + [m for m in ALL if m != "Persistence"]
for bl in (12, 24):
    b = S.bootstrap(rec, bmods, pairs, B=2000, block=bl); b.to_csv(f"{OUT}/bootstrap_block{bl}.csv", index=False)
    print("block", bl); print(b.round(3).to_string())
sb = S.station_bootstrap(rec, ["Persistence", "Clim-Acc", "iTransformer", "TimeXer"], B=1000)
sb.to_csv(f"{OUT}/bootstrap_station.csv", index=False); print(sb[sb.Item != "Persistence"].round(3).to_string())

dmp = [(m, "Persistence") for m in LEARN + R.EXTRA + ["Ensemble"]] + [(m, "Clim-Acc") for m in ["TimeXer", "iTransformer", "Ensemble", "ANFIS-GA-MV", "Ridge"]] + [("TimeXer", "iTransformer")]
dm = S.dm_table(rec, dmp); dm.to_csv(f"{OUT}/dm_hac.csv", index=False)
g = dm.groupby(["A", "B"])
dms = pd.DataFrame({"better_raw": g.apply(lambda x: int(((x.DM < 0) & (x.p < .05)).sum())),
                    "worse_raw": g.apply(lambda x: int(((x.DM > 0) & (x.p < .05)).sum())),
                    "better_holm": g.apply(lambda x: int(((x.DM < 0) & (x.p_holm < .05)).sum())),
                    "worse_holm": g.apply(lambda x: int(((x.DM > 0) & (x.p_holm < .05)).sum())),
                    "better_bh": g.apply(lambda x: int(((x.DM < 0) & (x.p_bh < .05)).sum())),
                    "worse_bh": g.apply(lambda x: int(((x.DM > 0) & (x.p_bh < .05)).sum()))})
dms.to_csv(f"{OUT}/dm_summary.csv"); print(dms.to_string()); print("bandwidths", sorted(dm.bw.unique()))

EVM = ["Persistence", "Clim-Acc", "Ridge", "LSTM", "ANFIS-GA", "LSTM-MV", "PatchTST", "iTransformer", "TimeXer", "ANFIS-GA-MV", "Ensemble"]
ev, taus = E.run(rec, EVM); ev.to_pickle(f"{OUT}/events.pkl"); taus.to_csv(f"{OUT}/thresholds.csv", index=False)
s = E.summarise(ev); s.to_csv(f"{OUT}/events_summary.csv"); print(s.round(3).to_string())
sl_ev = E.summarise(ev, ("Model", "k", "Lead")); sl_ev.to_csv(f"{OUT}/events_by_scale_lead.csv")
print(sl_ev.loc[["Persistence", "Clim-Acc", "iTransformer", "TimeXer"], ["CSI", "n_onsets", "on_POD", "on_FAR", "on_lag_mean", "te_POD", "te_FAR"]].round(2).to_string())
print(taus.groupby("Model").tau.describe().round(2).to_string())
# default-threshold state scores
rows = []
for (code, k, h), d in rec.items():
    t_ = R.year_of(d["tgt"]) >= 2015; y = d["y"][t_]
    for m in EVM:
        f = R.ens(d, m)[t_]
        rows.append(dict(Model=m, TP=np.sum((y <= -1) & (f <= -1)), FN=np.sum((y <= -1) & (f > -1)), FP=np.sum((y > -1) & (f <= -1))))
dd = pd.DataFrame(rows).groupby("Model").sum(); dd["CSI_default"] = dd.TP / (dd.TP + dd.FN + dd.FP); print(dd.CSI_default.round(3))
dd.to_csv(f"{OUT}/csi_default.csv")

# non-stationarity
rows = []
for (code, k, h), d in rec.items():
    yr = R.year_of(d["tgt"]); trn = yr <= 2004; t_ = yr >= 2015
    y = d["y"]; lo, hi = y[trn].min(), y[trn].max()
    out = ((y < lo) | (y > hi))[t_]; sev = y[t_] <= -1.5
    for m in EVM:
        e = R.ens(d, m)[t_] - y[t_]
        rows.append(dict(Model=m, Station=code, n_out=out.sum(), sse_out=np.sum(e[out] ** 2), n_in=(~out).sum(), sse_in=np.sum(e[~out] ** 2),
                         n_sev=sev.sum(), sse_sev=np.sum(e[sev] ** 2), bias_sev=np.sum(e[sev])))
ns = pd.DataFrame(rows).groupby("Model").sum()
ns = pd.DataFrame({"n_in": ns.n_in, "RMSE_in": np.sqrt(ns.sse_in / ns.n_in), "n_out": ns.n_out, "RMSE_out": np.sqrt(ns.sse_out / ns.n_out),
                   "n_sev": ns.n_sev, "RMSE_sev": np.sqrt(ns.sse_sev / ns.n_sev), "bias_sev": ns.bias_sev / ns.n_sev})
ns.to_csv(f"{OUT}/nonstationary.csv"); print(ns.round(3).to_string())

# seed variability
rows = []
for (code, k, h), d in rec.items():
    t_ = R.year_of(d["tgt"]) >= 2015; y = d["y"][t_]; mp = np.mean((d["Persistence"][t_] - y) ** 2)
    for m in LEARN:
        for s_, p in d[m].items():
            rows.append(dict(Model=m, Seed=s_, SS=1 - np.mean((p[t_] - y) ** 2) / mp))
sv = pd.DataFrame(rows).groupby(["Model", "Seed"]).SS.mean().unstack()
sv.to_csv(f"{OUT}/seed_SS.csv"); print(sv.agg(["mean", "min", "max"], axis=1).round(3).to_string())
