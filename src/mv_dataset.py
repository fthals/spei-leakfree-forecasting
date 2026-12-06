"""Multivariate (variate-token) drought dataset for iTransformer / TimeXer / PatchTST / LSTM-MV / ANFIS-MV.

Variates (tokens): P, T, PET, D = P - PET, SPEI-1, SPEI-3, SPEI-6, SPEI-12
  * PET by Thornthwaite with the heat index from 1950-2004 only; SPEI-x calibrated on 1950-2004 only
  * P, T, PET, D z-scored with 1950-2004 mean/std; SPEI already standardised
Target: SPEI-k (k in 3, 6, 12) at t+1..t+6, as the change from SPEI-k(t) (persistence-anchored, as Exp. B).
Sample t uses only months <= t.
Splits: training samples have ALL six targets <= 2004; validation samples have targets in 2005-2014;
the test month set for lead h is {t : year(t+h) in 2015-2024}, identical to Experiments A/B.
"""
import numpy as np
import pandas as pd
from dataset import load_station, STATIONS, TRAIN_END, VAL_END, TEST_END, select_lags, HOT
from spei import spei, thornthwaite

VARS = ["P", "T", "PET", "D", "SPEI-1", "SPEI-3", "SPEI-6", "SPEI-12"]
H = 6


def station_frame(code):
    d = load_station(code)
    lat = STATIONS.set_index("Station").Latitude[code]
    ref = (d.Year <= TRAIN_END).values
    pet = thornthwaite(d["T"], d.Month, lat, ref, hot_formula=HOT)
    F = pd.DataFrame({"P": d.P, "T": d["T"], "PET": pet, "D": d.P - pet})
    for k in [1, 3, 6, 12]:
        F[f"SPEI-{k}"] = spei(d.P, d["T"], d.Month, lat, k, ref_mask=ref, hot_formula=HOT)
    for c in ["P", "T", "PET", "D"]:
        mu, sd = F.loc[ref, c].mean(), F.loc[ref, c].std()
        F[c] = (F[c] - mu) / sd
    return F, d.Year.values, d.Month.values


def make_mv_task(code, k, L, vars_=None):
    F, year, month = station_frame(code)
    vars_ = list(vars_ or VARS)
    assert f"SPEI-{k}" in vars_
    A = F[vars_].values
    tgt = vars_.index(f"SPEI-{k}")
    z = A[:, tgt]
    T = len(A)
    rows = []
    for t in range(L - 1, T - 1):
        win = A[t - L + 1: t + 1]
        if np.isnan(win).any():
            continue
        fut = np.full(H, np.nan)
        for h in range(1, H + 1):
            if t + h < T:
                fut[h - 1] = z[t + h]
        rows.append((t, win, fut))
    t_idx = np.array([r[0] for r in rows])
    X = np.stack([r[1] for r in rows]).astype(np.float32)
    FUT = np.stack([r[2] for r in rows])
    persist = z[t_idx]
    ty = np.stack([year[np.minimum(t_idx + h, T - 1)] for h in range(1, H + 1)], 1)
    ty[np.isnan(FUT)] = 9999
    train = (ty <= TRAIN_END).all(1)
    val = (ty[:, 0] > TRAIN_END) & (ty <= VAL_END).all(1)
    test_h = (ty > VAL_END) & (ty <= TEST_END)       # (n, H) per-lead test mask
    lags, _ = select_lags(z[year <= TRAIN_END])
    return dict(code=code, k=k, L=L, X=X, Y=FUT - persist[:, None], level=FUT, persist=persist,
                t=t_idx, train=train, val=val, test_h=test_h, tgt=tgt, lags=lags, A=A, year=year)


def anfis_inputs(task):
    """ANFIS-MV inputs at issue time t: the 8 variates at t + SPEI-k at the extra PACF lags."""
    A, t = task["A"], task["t"]
    extra = [l for l in task["lags"] if l != 1]
    cols = [A[t]] + [A[t - l + 1, task["tgt"]][:, None] for l in extra]
    return np.hstack(cols)
