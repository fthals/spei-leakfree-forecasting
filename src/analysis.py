"""Metrics and statistical tests on the saved test predictions."""
import glob, json, os, re
import numpy as np
import pandas as pd
from scipy import stats

OUT = os.path.join(os.path.dirname(__file__), "results")
NAMES = {17030: "Samsun", 17100: "Igdir", 17128: "Ankara", 17220: "Izmir", 17270: "Sanliurfa", 17300: "Antalya", 17056: "Tekirdag"}
ORDER = ["Climatology", "Persistence", "LSTM", "ANFIS-BP", "ANFIS-HB", "ANFIS-SA", "ANFIS-GA", "ANFIS-PSO"]
CLASS_EDGES = [-np.inf, -2, -1.5, -1, 1, 1.5, 2, np.inf]   # 7 standard SPEI classes


def metrics(y, p, persist):
    e = p - y
    mse = np.mean(e**2)
    r = np.corrcoef(y, p)[0, 1]
    kge = 1 - np.sqrt((r - 1) ** 2 + (p.std() / y.std() - 1) ** 2 + (p.mean() / y.mean() - 1) ** 2) \
        if abs(y.mean()) > 1e-3 else np.nan
    obs_d, pred_d = y <= -1, p <= -1
    tp = np.sum(obs_d & pred_d); fn = np.sum(obs_d & ~pred_d); fp = np.sum(~obs_d & pred_d)
    return dict(RMSE=np.sqrt(mse), MAE=np.mean(np.abs(e)), NSE=1 - mse / np.var(y), R=r, KGE=kge,
                SS_persist=1 - mse / np.mean((persist - y) ** 2),
                ClassAcc=np.mean(np.digitize(y, CLASS_EDGES) == np.digitize(p, CLASS_EDGES)),
                POD=tp / (tp + fn) if tp + fn else np.nan, FAR=fp / (tp + fp) if tp + fp else np.nan,
                CSI=tp / (tp + fn + fp) if tp + fn + fp else np.nan)


def dm_test(e1, e2, h):
    """Diebold-Mariano with Harvey-Leybourne-Newbold correction, squared loss.
    Negative statistic -> model 1 more accurate. Two-sided p-value."""
    d = e1**2 - e2**2
    n = len(d); dbar = d.mean()
    gam = [np.sum((d[k:] - dbar) * (d[: n - k] - dbar)) / n for k in range(h)]
    var = (gam[0] + 2 * sum(gam[1:])) / n
    if var <= 0:
        return np.nan, np.nan
    s = dbar / np.sqrt(var) * np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    return s, 2 * stats.t.sf(abs(s), n - 1)


def load(out=OUT):
    rows, ens = [], {}
    for f in sorted(glob.glob(f"{out}/preds/*.npz")):
        code, k, h, s = map(int, re.findall(r"(\d+)_k(\d+)_h(\d+)_s(\d+)", f)[0])
        z = np.load(f)
        te = z["split"] == "test"
        y, per = z["y"][te], z["persist"][te]
        ytr = z["y"][z["split"] == "train"]
        key = (code, k, h)
        ens.setdefault(key, {"y": y, "Persistence": [per],
                             "inrange": (y >= ytr.min()) & (y <= ytr.max())})
        for m, p in [("Climatology", np.zeros_like(z["persist"])), ("Persistence", z["persist"])] + list(zip(z["models"], z["P"])):
            rows.append(dict(Station=NAMES[code], Code=code, Scale=f"SPEI-{k}", k=k, Lead=h, Seed=s, Model=str(m),
                             **metrics(y, p[te], per)))
            if m not in ("Persistence", "Climatology"):
                ens[key].setdefault(str(m), []).append(p[te])
    df = pd.DataFrame(rows).drop_duplicates(["Code", "k", "Lead", "Seed", "Model"])
    df.loc[df.Model.isin(["Persistence", "Climatology"]), "Seed"] = 0
    df = df.drop_duplicates(["Code", "k", "Lead", "Seed", "Model"])
    return df, ens


def summarise(df):
    mcols = ["RMSE", "MAE", "NSE", "R", "KGE", "SS_persist", "ClassAcc", "POD", "FAR", "CSI"]
    g = df.groupby(["Station", "Scale", "Lead", "Model"])[mcols]
    s = g.mean().add_suffix("_mean").join(g.std().add_suffix("_sd")).reset_index()
    s["Model"] = pd.Categorical(s.Model, ORDER)
    return s.sort_values(["Station", "Scale", "Lead", "Model"])


def friedman(df, metric="RMSE", models=ORDER):
    t = df[df.Model.isin(models)].groupby(["Code", "k", "Lead", "Model"])[metric].mean().unstack()[models]
    stat, p = stats.friedmanchisquare(*[t[m] for m in models])
    ranks = t.rank(axis=1).mean().sort_values()
    kk, N = len(models), len(t)
    q = stats.studentized_range.ppf(0.95, kk, np.inf) / np.sqrt(2)   # Nemenyi q_0.05
    cd = q * np.sqrt(kk * (kk + 1) / (6 * N))
    # Wilcoxon signed-rank, Holm correction, all pairs
    pairs = []
    for i, a in enumerate(models):
        for b in models[i + 1:]:
            w = stats.wilcoxon(t[a], t[b])
            pairs.append(dict(A=a, B=b, median_diff=float(np.median(t[a] - t[b])), p=w.pvalue))
    pw = pd.DataFrame(pairs).sort_values("p").reset_index(drop=True)
    m = len(pw)
    pw["p_holm"] = np.minimum(1, np.maximum.accumulate(pw.p * (m - np.arange(m))))
    return dict(stat=stat, p=p, ranks=ranks, cd=cd, N=N), pw


def dm_table(ens):
    rows = []
    for (code, k, h), d in sorted(ens.items()):
        y = d["y"]; base = {"Persistence": d["Persistence"][0], "LSTM": np.mean(d["LSTM"], 0)}
        for m in ORDER[2:]:
            pm = np.mean(d[m], 0)
            for bname, bp in base.items():
                if m == bname:
                    continue
                s, p = dm_test(pm - y, bp - y, h)
                rows.append(dict(Station=NAMES[code], Scale=f"SPEI-{k}", Lead=h, Model=m, vs=bname,
                                 RMSE_model=np.sqrt(np.mean((pm - y) ** 2)), RMSE_ref=np.sqrt(np.mean((bp - y) ** 2)),
                                 DM=s, p=p, better=bool(s < 0 and p < 0.05), worse=bool(s > 0 and p < 0.05)))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    df, ens = load()
    print(len(df), "rows;", df.groupby("Model").size().to_dict())
    s = summarise(df)
    print(s.groupby("Model", observed=True)[["RMSE_mean", "NSE_mean", "SS_persist_mean", "ClassAcc_mean", "CSI_mean"]].mean().round(3))
    fr, pw = friedman(df)
    print("Friedman", fr)
    print(pw.round(4))
    dm = dm_table(ens)
    print(dm.groupby(["vs", "Model"])[["better", "worse"]].sum())


def range_table(ens):
    """Test RMSE of seed-ensemble forecasts split by whether the target lies inside the
    training-period range (out-of-range = unprecedented drought/wetness)."""
    rows = []
    for (code, k, h), d in sorted(ens.items()):
        inr = d["inrange"]
        for m in ORDER[1:]:
            p = d["Persistence"][0] if m == "Persistence" else np.mean(d[m], 0)
            e = p - d["y"]
            rows.append(dict(Station=NAMES[code], Scale=f"SPEI-{k}", Lead=h, Model=m, n_out=int((~inr).sum()),
                             RMSE_in=np.sqrt(np.mean(e[inr] ** 2)),
                             RMSE_out=np.sqrt(np.mean(e[~inr] ** 2)) if (~inr).any() else np.nan))
    return pd.DataFrame(rows)
