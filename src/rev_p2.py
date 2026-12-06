import os, glob, re, numpy as np, pandas as pd
os.environ["PERIOD"] = "2"
import stats_rev as S
from analysis import friedman
from scipy.stats import spearmanr
P = "results_p2"
raw = {}
def put(key, tgt, y, m, s, p, per=None):
    r = raw.setdefault(key, {"obs": {}, "per": {}, "m": {}})
    for i, v, q in zip(tgt, y, p):
        if np.isfinite(v) and np.isfinite(q):
            r["obs"][int(i)] = float(v); r["m"].setdefault(m, {}).setdefault(s, {})[int(i)] = float(q)
    if per is not None:
        for i, v, q in zip(tgt, y, per):
            if np.isfinite(v): r["per"][int(i)] = float(q)
for f in glob.glob(f"{P}/preds/*_UNI_s*.npz"):
    c, k, h, s = map(int, re.findall(r"(\d+)_k(\d+)_h(\d+)_UNI_s(\d+)", f)[0]); z = np.load(f)
    for m in ("ANFIS-GA", "LSTM"): put((c, k, h), z["t"] + h, z["y"], m, s, z[m], z["persist"])
for f in glob.glob(f"{P}/preds/*_k*_s*.npz"):
    b = os.path.basename(f)
    m1 = re.match(r"(\d+)_k(\d+)_(LSTM-MV|iTransformer|TimeXer)_s(\d+)\.npz", b); m2 = re.match(r"(\d+)_k(\d+)_h(\d+)_ANFIS-MV_s(\d+)\.npz", b)
    if m1:
        z = np.load(f); c, k, s = int(m1[1]), int(m1[2]), int(m1[4])
        for h in (1, 3, 6): put((c, k, h), z["t"] + h, z["level"][:, h - 1], m1[3], s, z["pred"][:, h - 1], z["persist"])
    elif m2:
        z = np.load(f); c, k, h, s = map(int, m2.groups())
        for m in ("ANFIS-HB-MV", "ANFIS-GA-MV"): put((c, k, h), z["t"] + h, z["level"], m, s, z[m])
for f in glob.glob(f"{P}/extra/*_EXTRA.npz"):
    c, k, h = map(int, re.findall(r"(\d+)_k(\d+)_h(\d+)", f)[0]); z = np.load(f)
    for m in ("Ridge", "Clim-Acc"): put((c, k, h), z["t"] + h, z["level"], m, 0, z[m], z["persist"])
rec = {}
for key, r in raw.items():
    com = set(r["obs"]) & set(r["per"])
    for m, sd in r["m"].items():
        for s, d in sd.items(): com &= set(d)
    idx = np.array(sorted(com)); d = {"tgt": idx, "y": np.array([r["obs"][i] for i in idx]), "Persistence": np.array([r["per"][i] for i in idx])}
    for m, sd in r["m"].items(): d[m] = {s: np.array([v[i] for i in idx]) for s, v in sd.items()}
    rec[key] = d
import rev_load as R
M = ["Persistence", "LSTM", "ANFIS-GA", "LSTM-MV", "iTransformer", "TimeXer", "ANFIS-HB-MV", "ANFIS-GA-MV", "Ridge", "Clim-Acc"]
def tab(rec, lo, hi):
    rows = []
    for (c, k, h), d in sorted(rec.items()):
        yr = R.year_of(d["tgt"]); sel = (yr >= lo) & (yr <= hi)
        for m in M: rows.append(dict(Code=c, k=k, Lead=h, Model=m, **S.mets(d["y"][sel], R.ens(d, m)[sel], d["Persistence"][sel])))
    return pd.DataFrame(rows)
t2 = tab(rec, 2005, 2014); print("tasks", len(rec), "test months", t2.groupby(["Code","k","Lead"]).size().describe()[["min","max"]].tolist())
main = R.load(); t1 = tab(main, 2015, 2024)
fr1, pw1 = friedman(t1, "RMSE", M); fr2, pw2 = friedman(t2, "RMSE", M)
o = pd.DataFrame({"SS1": t1.groupby("Model").SS.mean(), "SS2": t2.groupby("Model").SS.mean(), "rank1": fr1["ranks"], "rank2": fr2["ranks"]}).loc[M].sort_values("rank1")
print(o.round(3).to_string()); print("spearman", spearmanr(o.rank1, o.rank2))
def W(pw, a, b):
    r = pw[((pw.A == a) & (pw.B == b)) | ((pw.A == b) & (pw.B == a))].iloc[0]; return round(r.p_holm, 4)
for a, b in [("TimeXer", "iTransformer"), ("TimeXer", "Clim-Acc"), ("iTransformer", "Clim-Acc"), ("TimeXer", "ANFIS-GA-MV"), ("ANFIS-GA-MV", "Ridge"), ("TimeXer", "Persistence"), ("Clim-Acc", "Persistence"), ("ANFIS-GA-MV", "Persistence"), ("iTransformer", "Persistence")]:
    print("p2 wilcoxon", a, b, W(pw2, a, b))
# bootstrap for p2 (120 months 2005-2014)
def boot(rec, models, pairs, B=2000, block=12, t0=(2005 - 1950) * 12):
    rng = np.random.default_rng(0); E = {}
    for key, d in rec.items():
        yr = R.year_of(d["tgt"]); te = (yr >= 2005) & (yr <= 2014); pos = d["tgt"][te] - t0
        E[key] = (pos, {m: (R.ens(d, m)[te] - d["y"][te]) ** 2 for m in models})
    out = {m: [] for m in models}; diff = {p: [] for p in pairs}
    for b in range(B + 1):
        w = np.ones(120) if b == 0 else np.bincount((rng.integers(0, 109, 10)[:, None] + np.arange(12)).ravel(), minlength=120).astype(float)
        ss = {m: [] for m in models}
        for key, (pos, se) in E.items():
            ww = w[pos]; mp = np.sum(ww * se["Persistence"])
            for m in models: ss[m].append(1 - np.sum(ww * se[m]) / mp)
        mn = {m: np.mean(v) for m, v in ss.items()}
        for m in models: out[m].append(mn[m])
        for a, c in pairs: diff[(a, c)].append(mn[a] - mn[c])
    for m in models: v = np.array(out[m]); print(m, round(v[0], 3), np.round(np.percentile(v[1:], [2.5, 97.5]), 3))
    for p, v in diff.items(): v = np.array(v); print(p, round(v[0], 3), np.round(np.percentile(v[1:], [2.5, 97.5]), 3))
boot(rec, M, [("TimeXer", "iTransformer"), ("TimeXer", "Clim-Acc"), ("ANFIS-GA-MV", "Ridge")])
#st = t2.groupby(["Code", "Model"]).SS.mean().unstack()[["Clim-Acc", "Ridge", "ANFIS-GA-MV", "iTransformer", "TimeXer"]]; print(st.round(3))
sl = t2.groupby(["k", "Lead", "Model"]).SS.mean().unstack()[["Clim-Acc", "iTransformer", "TimeXer"]]; print(sl.round(3))
o.to_csv("results_rev/period2.csv")
print(t2[t2.Code.isin([17300,17056])].groupby(['Code','Model']).SS.mean().unstack().round(3).to_string())
