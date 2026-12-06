"""Leakage-free SPEI datasets.

Splits are by TARGET month:
  train 1950-01 .. 2004-12, validation 2005-01 .. 2014-12, test 2015-01 .. 2024-12
SPEI distributions and the Thornthwaite heat index are calibrated on the training period only
(R equivalent: spei(..., ref.start=c(1950,1), ref.end=c(2004,12))).
Inputs for a forecast issued at month t use only SPEI values up to t; the target is SPEI(t+h).
Input lags are chosen from the training-period PACF and shared by every model.
"""
import glob
import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import pacf
from spei import spei

import os as _os
# PERIOD=2 -> robustness split: train 1950-1994, val 1995-2004, test 2005-2014 (later years unused)
PERIOD = int(_os.environ.get("PERIOD", "1"))
TRAIN_END, VAL_END, TEST_END = (2004, 2014, 2024) if PERIOD == 1 else (1994, 2004, 2014)
N_LAGS = 4
# MGM station data are not redistributed; see data/README.md. SPEI_DATA overrides the data folder.
DATA_DIR = _os.environ.get("SPEI_DATA", _os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), "data"))
# SPEI_HOT=1: Thornthwaite with the T >= 26.5 C formula (sensitivity analysis); default off as in the main experiment
HOT = _os.environ.get("SPEI_HOT", "0") == "1"
STATIONS = pd.read_csv(_os.path.join(DATA_DIR, "stations.csv"))


def load_station(code):
    f = glob.glob(_os.path.join(DATA_DIR, f"{code}_*.csv"))[0]
    return pd.read_csv(f)


def leakfree_spei(code, k):
    d = load_station(code)
    lat = STATIONS.set_index("Station").Latitude[code]
    ref = (d.Year <= TRAIN_END).values
    return d, spei(d.P, d["T"], d.Month, lat, k, ref_mask=ref, hot_formula=HOT)


def select_lags(z_train, n=N_LAGS, max_lag=12):
    z = z_train[~np.isnan(z_train)]
    pa = pacf(z, nlags=max_lag)[1:]
    order = np.argsort(-np.abs(pa)) + 1
    lags = [1] + [int(l) for l in order if l != 1][: n - 1]
    return sorted(lags), pa


def make_task(code, k, h, seq_len=12):
    d, z = leakfree_spei(code, k)
    year = d.Year.values
    lags, pa = select_lags(z[year <= TRAIN_END])
    T = len(z)
    rows = []
    for t in range(max(max(lags), seq_len) - 1, T - h):
        x = [z[t - l + 1] for l in lags]
        seq = z[t - seq_len + 1: t + 1]
        y = z[t + h]
        if np.isnan(x).any() or np.isnan(seq).any() or np.isnan(y):
            continue
        rows.append((t, x, seq, y, z[t], year[t + h]))
    t_idx = np.array([r[0] for r in rows])
    X = np.array([r[1] for r in rows])
    S = np.array([r[2] for r in rows])[..., None]
    Y = np.array([r[3] for r in rows])
    persist = np.array([r[4] for r in rows])
    ty = np.array([r[5] for r in rows])
    split = np.where(ty <= TRAIN_END, "train", np.where(ty <= VAL_END, "val", np.where(ty <= TEST_END, "test", "none")))
    return dict(code=code, k=k, h=h, lags=lags, pacf=pa, X=X, S=S, Y=Y, persist=persist,
                split=split, t=t_idx, spei=z, years=year, months=d.Month.values)
