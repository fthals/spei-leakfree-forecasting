"""Revision baselines, persistence-anchored on the same test months as ANFIS-MV.
Ridge: linear ridge regression on the ANFIS-MV inputs (8 variates at t + extra PACF lags of SPEI-k),
       target SPEI-k(t+h) - SPEI-k(t); alpha chosen on validation, fitted on training targets only.
Clim-Acc: accumulation-aware climatology. SPEI-k(t+h) is computed from the observed water balance
       D = P - PET of the months t+h-k+1..t that are known at issue time plus the 1950-2004 calendar-month
       mean D for the unknown months t+1..t+h, standardised with the 1950-2004 fit of the same
       distribution and PET formula as the index (SPEI_DIST, SPEI_HOT), so that Clim-Acc forecasts
       exactly the index it is evaluated against.
"""
import os, sys, itertools
import numpy as np
from scipy import stats
from mv_dataset import make_mv_task, anfis_inputs
from dataset import load_station, STATIONS, TRAIN_END, VAL_END, HOT
from spei import thornthwaite, accumulate, _dist_cdf, SPEI_CLIP

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = f"{ROOT}/results_extra/preds"
ALPHAS = 10.0 ** np.arange(-3, 4.01, 0.5)


def ridge_fit(X, y, a):
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = (X - mu) / sd
    ym = y.mean()
    w = np.linalg.solve(Z.T @ Z + a * np.eye(Z.shape[1]), Z.T @ (y - ym))
    return lambda Xn: ((Xn - mu) / sd) @ w + ym


def clim_acc(code, k):
    d = load_station(code)
    lat = STATIONS.set_index("Station").Latitude[code]
    yr, mo = d.Year.values, d.Month.values
    ref = yr <= TRAIN_END
    D = (d.P - thornthwaite(d["T"], mo, lat, ref, hot_formula=HOT)).values
    Dc = np.array([D[ref & (mo == m)].mean() for m in range(1, 13)])
    A = accumulate(D, k)
    fitv = {m: A[ref & (mo == m) & ~np.isnan(A)] for m in range(1, 13)}
    T = len(D)

    def fc(t, h):
        tau = t + h
        lo = tau - k + 1
        acc = D[max(lo, 0): t + 1].sum() if lo <= t else 0.0
        acc += sum(Dc[mo[j] - 1] if j < T else Dc[(mo[t] - 1 + j - t) % 12] for j in range(max(t + 1, lo), tau + 1))
        m = (mo[t] - 1 + h) % 12 + 1
        p = _dist_cdf(fitv[m], np.array([acc]))[0]
        z = float(stats.norm.ppf(np.clip(p, 1e-10, 1 - 1e-10)))
        return float(np.clip(z, -SPEI_CLIP, SPEI_CLIP)) if SPEI_CLIP > 0 else z
    return fc


def unit(a):
    code, k, h = a
    f = f"{OUT}/{code}_k{k}_h{h}_EXTRA.npz"
    if os.path.exists(f):
        return f
    task = make_mv_task(code, k, 12)
    X = anfis_inputs(task)
    y = np.nan_to_num(task["Y"][:, h - 1])
    T = len(task["year"])
    ty = task["year"][np.minimum(task["t"] + h, T - 1)]
    ok = task["t"] + h < T
    tr, va = ok & (ty <= TRAIN_END), ok & (ty > TRAIN_END) & (ty <= VAL_END)
    sc = {a: np.mean((ridge_fit(X[tr], y[tr], a)(X[va]) - y[va]) ** 2) for a in ALPHAS}
    a = min(sc, key=sc.get)
    ridge = ridge_fit(X[tr], y[tr], a)(X) + task["persist"]
    fc = clim_acc(code, k)
    clim = np.array([fc(int(t), h) for t in task["t"]])
    np.savez_compressed(f, t=task["t"], level=task["level"][:, h - 1], persist=task["persist"],
                        test=task["test_h"][:, h - 1], alpha=a, Ridge=ridge, **{"Clim-Acc": clim})
    return f


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for u in itertools.product(STATIONS.Station, [3, 6, 12], [1, 3, 6]):
        print(unit(u), flush=True)
