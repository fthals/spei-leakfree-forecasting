"""Expanding-window retraining over 2015-2024. SPEI calibration stays at 1950-2004
(only model parameters are updated). Refit years Y in 2015, 2017, 2019, 2021, 2023: training samples have
all six targets <= Y-6, validation samples have targets in Y-5..Y-1 (early stopping / alpha selection);
the refitted model forecasts the samples whose lead-h target falls in Y..Y+1.
Deep models use the validation-selected configuration of the main experiment, 3 seeds."""
import os, sys, json, itertools
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np
import torch
torch.set_num_threads(1)
from mv_dataset import make_mv_task, anfis_inputs
from deep_models import fit_predict
from extra_baselines import ridge_fit, ALPHAS
from dataset import STATIONS

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = f"{ROOT}/results_expanding"
YEARS = [2015, 2017, 2019, 2021, 2023]
SEEDS = range(3)


def windows(task, Y):
    T = len(task["year"])
    ty = np.stack([task["year"][np.minimum(task["t"] + h, T - 1)] for h in range(1, 7)], 1).astype(float)
    ty[np.isnan(task["level"])] = 9999
    tr = (ty <= Y - 6).all(1)
    va = (ty[:, 0] > Y - 6) & (ty <= Y - 1).all(1)
    tgt = (ty >= Y) & (ty <= Y + 1)
    return tr, va, tgt


def deep_unit(a):
    code, k, name, seed = a
    f = f"{OUT}/{code}_k{k}_{name}_s{seed}.npz"
    if os.path.exists(f):
        return f
    c = json.load(open(f"{ROOT}/results_mv/tune/{code}_k{k}_{name}.json"))["best"]
    task = make_mv_task(code, k, c["L"])
    pred = np.full(task["level"].shape, np.nan)
    for Y in YEARS:
        tr, va, tgt = windows(task, Y)
        P, _, _ = fit_predict(name, dict(task, train=tr, val=va), seed, c["d_model"], c["e_layers"])
        pred[tgt] = (P + task["persist"][:, None])[tgt]
    np.savez_compressed(f, t=task["t"], pred=pred, level=task["level"], persist=task["persist"], test_h=task["test_h"])
    return f


def ridge_unit(a):
    code, k = a
    f = f"{OUT}/{code}_k{k}_Ridge.npz"
    task = make_mv_task(code, k, 12)
    X = anfis_inputs(task)
    pred = np.full(task["level"].shape, np.nan)
    for Y in YEARS:
        tr, va, tgt = windows(task, Y)
        for h in range(1, 7):
            y = task["Y"][:, h - 1]
            trh, vah = tr, va
            sc = {al: np.mean((ridge_fit(X[trh], y[trh], al)(X[vah]) - y[vah]) ** 2) for al in ALPHAS}
            al = min(sc, key=sc.get)
            p = ridge_fit(X[trh], y[trh], al)(X) + task["persist"]
            pred[tgt[:, h - 1], h - 1] = p[tgt[:, h - 1]]
    np.savez_compressed(f, t=task["t"], pred=pred, level=task["level"], persist=task["persist"], test_h=task["test_h"])
    return f


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    codes = list(STATIONS.Station)
    for u in itertools.product(codes, [3, 6, 12]):
        ridge_unit(u)
    units = [(c, k, m, s) for s in SEEDS for c in codes for k in (3, 6, 12) for m in ("TimeXer", "iTransformer")]
    from multiprocessing import Pool
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 2) as pool:
        for i, f in enumerate(pool.imap_unordered(deep_unit, units), 1):
            print(f"{i}/{len(units)} {os.path.basename(f)}", flush=True)
