"""Revision statistics on the seed-ensemble forecast product.
- per-task test metrics (RMSE, RSR = RMSE/SD_obs, NSE, SS vs persistence) and training-period metrics
- Friedman / Nemenyi / Wilcoxon-Holm on the ensemble product
- moving-block bootstrap over the 120 test target months, the SAME resampled months applied to all
  stations, scales and leads (keeps nested-scale, multi-lead and concurrent cross-station dependence);
  95% CIs for mean skill and paired differences
- Diebold-Mariano with Newey-West (Bartlett) HAC variance, bandwidth max(h-1, floor(4(n/100)^(2/9)))
  plus HLN small-sample factor; Holm and Benjamini-Hochberg across the 63 tasks per model pair."""
import numpy as np, pandas as pd
from scipy import stats
from rev_load import year_of, ens
from analysis import NAMES


def mets(y, p, per):
    e = p - y; mse = np.mean(e ** 2)
    return dict(RMSE=np.sqrt(mse), MAE=np.mean(np.abs(e)), RSR=np.sqrt(mse) / y.std(), NSE=1 - mse / np.var(y),
                R=np.corrcoef(y, p)[0, 1], SS=1 - mse / np.mean((per - y) ** 2), Bias=e.mean())


def table(rec, models, period="test"):
    rows = []
    for (code, k, h), d in sorted(rec.items()):
        yr = year_of(d["tgt"])
        sel = {"test": yr >= 2015, "train": yr <= 2004, "val": (yr > 2004) & (yr <= 2014)}[period]
        for m in models:
            if m != "Persistence" and m not in d:
                continue
            rows.append(dict(Station=NAMES[code], Code=code, k=k, Lead=h, Model=m,
                             **mets(d["y"][sel], ens(d, m)[sel], d["Persistence"][sel])))
    return pd.DataFrame(rows)


def dm_hac(e1, e2, h):
    d = e1 ** 2 - e2 ** 2; n = len(d); dbar = d.mean()
    L = max(h - 1, int(np.floor(4 * (n / 100) ** (2 / 9))))
    g = [np.sum((d[j:] - dbar) * (d[:n - j] - dbar)) / n for j in range(L + 1)]
    var = (g[0] + 2 * sum((1 - j / (L + 1)) * g[j] for j in range(1, L + 1))) / n
    s = dbar / np.sqrt(var) * np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    return s, 2 * stats.t.sf(abs(s), n - 1), L


def holm(p):
    p = np.asarray(p); o = np.argsort(p); m = len(p)
    adj = np.maximum.accumulate((m - np.arange(m)) * p[o]); out = np.empty(m); out[o] = np.minimum(adj, 1); return out


def bh(p):
    p = np.asarray(p); o = np.argsort(p)[::-1]; m = len(p)
    adj = np.minimum.accumulate(p[o] * m / (m - np.arange(m))); out = np.empty(m); out[o] = np.minimum(adj, 1); return out


def dm_table(rec, pairs):
    rows = []
    for a, b in pairs:
        for (code, k, h), d in sorted(rec.items()):
            te = year_of(d["tgt"]) >= 2015
            s, p, L = dm_hac(ens(d, a)[te] - d["y"][te], ens(d, b)[te] - d["y"][te], h)
            rows.append(dict(A=a, B=b, Station=NAMES[code], k=k, Lead=h, DM=s, p=p, bw=L))
    df = pd.DataFrame(rows)
    df["p_holm"] = df.groupby(["A", "B"]).p.transform(holm)
    df["p_bh"] = df.groupby(["A", "B"]).p.transform(bh)
    return df


def bootstrap(rec, models, pairs, B=2000, block=12, seed=0):
    """Moving-block bootstrap of test target months (2015-01..2024-12 = 120 months)."""
    rng = np.random.default_rng(seed)
    t0 = (2015 - 1950) * 12; nT = 120
    keys = sorted(rec)
    # per task: squared errors indexed by test month position
    E = {}
    for key in keys:
        d = rec[key]; te = year_of(d["tgt"]) >= 2015; pos = d["tgt"][te] - t0
        E[key] = (pos, {m: (ens(d, m)[te] - d["y"][te]) ** 2 for m in models})
    starts_max = nT - block + 1
    out = {m: [] for m in models}; diff = {p: [] for p in pairs}
    for b in range(B + 1):
        if b == 0:
            w = np.ones(nT)
        else:
            st = rng.integers(0, starts_max, int(np.ceil(nT / block)))
            w = np.bincount((st[:, None] + np.arange(block)).ravel()[:nT], minlength=nT).astype(float)
        ss = {m: [] for m in models}
        for key in keys:
            pos, se = E[key]; ww = w[pos]
            if ww.sum() == 0:
                continue
            mp = np.sum(ww * se["Persistence"])
            for m in models:
                ss[m].append(1 - np.sum(ww * se[m]) / mp)
        mean = {m: np.mean(v) for m, v in ss.items()}
        for m in models:
            out[m].append(mean[m])
        for a, c in pairs:
            diff[(a, c)].append(mean[a] - mean[c])
    res = []
    for m in models:
        v = np.array(out[m]); res.append(dict(Item=m, est=v[0], lo=np.percentile(v[1:], 2.5), hi=np.percentile(v[1:], 97.5)))
    for (a, c), v in diff.items():
        v = np.array(v); res.append(dict(Item=f"{a} - {c}", est=v[0], lo=np.percentile(v[1:], 2.5),
                                         hi=np.percentile(v[1:], 97.5), p_le0=np.mean(v[1:] <= 0)))
    return pd.DataFrame(res)


def station_bootstrap(rec, models, B=2000, block=12, seed=1):
    out = []
    for code in sorted({k[0] for k in rec}):
        sub = {k: v for k, v in rec.items() if k[0] == code}
        r = bootstrap(sub, models, [], B, block, seed)
        r["Station"] = NAMES[code]; out.append(r)
    return pd.concat(out)
