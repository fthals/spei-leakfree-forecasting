"""Transition-based drought-event verification on the seed-ensemble forecasts.
Drought state: observed SPEI-k <= -1; forecast state: forecast <= tau, tau chosen per model and task on the
VALIDATION targets (2005-2014) to maximise CSI over the grid -2.0..0.0 (step 0.05), applied to 2015-2024.
Observed events: runs of >= 2 consecutive months <= -1 (test period). Onset = first month of the run,
termination = first month after it.
Forecast transitions: a forecast onset at target month m when f(m) <= tau and f(m-1) > tau; a forecast
termination when f(m) > tau and f(m-1) <= tau (f = lead-h forecast sequence over target months).
Matching: each observed transition is matched one-to-one with the nearest forecast transition of the same
type within +-W months (W = 2). Reported: hits, misses, false transitions, POD, FAR, signed timing error."""
import numpy as np, pandas as pd
from rev_load import year_of, ens
from analysis import NAMES

GRID = np.round(np.arange(-2.0, 0.001, 0.05), 2)
W = 2


def csi(o, p):
    tp = np.sum(o & p); fn = np.sum(o & ~p); fp = np.sum(~o & p)
    return tp / (tp + fn + fp) if tp + fn + fp else 0.0


def obs_events(y, idx):
    d = y <= -1; on, term = [], []
    i = 0
    while i < len(y):
        if d[i]:
            j = i
            while j + 1 < len(y) and d[j + 1] and idx[j + 1] == idx[j] + 1:
                j += 1
            if j - i + 1 >= 2 and i > 0 and not d[i - 1]:
                on.append(idx[i])
            if j - i + 1 >= 2 and j + 1 < len(y):
                term.append(idx[j + 1])
            i = j + 1
        else:
            i += 1
    return on, term


def fc_transitions(f, idx, tau):
    s = f <= tau
    on = [idx[i] for i in range(1, len(f)) if s[i] and not s[i - 1] and idx[i] == idx[i - 1] + 1]
    off = [idx[i] for i in range(1, len(f)) if not s[i] and s[i - 1] and idx[i] == idx[i - 1] + 1]
    return on, off


def match(obs, fc):
    fc = list(fc); hits, lags = 0, []
    for o in obs:
        cand = [x for x in fc if abs(x - o) <= W]
        if cand:
            x = min(cand, key=lambda x: (abs(x - o), x)); fc.remove(x); hits += 1; lags.append(x - o)
    return hits, len(obs) - hits, len(fc), lags


def run(rec, models):
    rows, taus = [], []
    for (code, k, h), d in sorted(rec.items()):
        yr = year_of(d["tgt"]); va = (yr > 2004) & (yr <= 2014); te = yr >= 2015
        y, idx = d["y"], d["tgt"]
        oon, oterm = obs_events(y[te], idx[te])
        for m in models:
            if m != "Persistence" and m not in d:
                continue
            f = ens(d, m)
            tau = float(GRID[int(np.argmax([csi(y[va] <= -1, f[va] <= g) for g in GRID]))])
            taus.append(dict(Station=NAMES[code], k=k, Lead=h, Model=m, tau=tau))
            # state scores on test
            o, p = y[te] <= -1, f[te] <= tau
            fon, foff = fc_transitions(f[te], idx[te], tau)
            a = match(oon, fon); b = match(oterm, foff)
            rows.append(dict(Station=NAMES[code], k=k, Lead=h, Model=m, tau=tau,
                             TP=int(np.sum(o & p)), FN=int(np.sum(o & ~p)), FP=int(np.sum(~o & p)),
                             on_hit=a[0], on_miss=a[1], on_false=a[2], on_lag=a[3],
                             te_hit=b[0], te_miss=b[1], te_false=b[2], te_lag=b[3]))
    return pd.DataFrame(rows), pd.DataFrame(taus)


def summarise(df, by=("Model",)):
    g = df.groupby(list(by))
    s = g[["TP", "FN", "FP", "on_hit", "on_miss", "on_false", "te_hit", "te_miss", "te_false"]].sum()
    s["CSI"] = s.TP / (s.TP + s.FN + s.FP)
    s["n_onsets"] = s.on_hit + s.on_miss
    s["on_POD"] = s.on_hit / s.n_onsets; s["on_FAR"] = s.on_false / (s.on_hit + s.on_false)
    s["n_terms"] = s.te_hit + s.te_miss
    s["te_POD"] = s.te_hit / s.n_terms; s["te_FAR"] = s.te_false / (s.te_hit + s.te_false)
    s["on_lag_mean"] = g.on_lag.apply(lambda x: np.mean(sum(x, [])) if sum(x, []) else np.nan)
    s["te_lag_mean"] = g.te_lag.apply(lambda x: np.mean(sum(x, [])) if sum(x, []) else np.nan)
    return s


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n; c = (p + z * z / (2 * n)) / (1 + z * z / n); w = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - w, c + w
