"""Experiment C: multivariate (8 variate tokens) persistence-anchored forecasts.
Deep models (iTransformer, TimeXer, PatchTST, LSTM-MV): one model per (station, scale) predicting
leads 1..6; config chosen on validation (seed 0) from L in {12,24} x (d_model, layers) in {(32,1),(64,2)}.
ANFIS-MV (HB, GA): one model per (station, scale, lead), inputs = 8 variates at t + extra PACF lags
of the target SPEI, clusters chosen in {2,3,4} on validation, GA with 30,000 evaluations.
10 seeds. Test months identical to Experiments A/B.
"""
import os, sys, json, itertools
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np
import torch
torch.set_num_threads(1)
from mv_dataset import make_mv_task, anfis_inputs, H
from deep_models import fit_predict
from anfis import initial_fis, bounds, train_ga, train_gradient
from dataset import STATIONS, TRAIN_END, VAL_END

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_mv")
DEEP = ["LSTM-MV", "iTransformer", "TimeXer", "PatchTST"]
GRID = [(L, d, e) for L in (12, 24) for d, e in ((32, 1), (64, 2))]
SEEDS = range(10)
SCALES, LEADS = [3, 6, 12], [1, 3, 6]
NFE = 30000


def tune_unit(a):
    code, k, name = a
    f = f"{OUT}/tune/{code}_k{k}_{name}.json"
    if os.path.exists(f):
        return f
    res = []
    for L, d, e in GRID:
        _, v, _ = fit_predict(name, make_mv_task(code, k, L), 0, d, e)
        res.append(dict(L=L, d_model=d, e_layers=e, val_mse=v))
    best = min(res, key=lambda r: r["val_mse"])
    json.dump(dict(best=best, all=res), open(f, "w"), indent=1)
    return f


def deep_unit(a):
    code, k, name, seed = a
    f = f"{OUT}/preds/{code}_k{k}_{name}_s{seed}.npz"
    if os.path.exists(f):
        return f
    c = json.load(open(f"{OUT}/tune/{code}_k{k}_{name}.json"))["best"]
    task = make_mv_task(code, k, c["L"])
    P, v, _ = fit_predict(name, task, seed, c["d_model"], c["e_layers"])
    np.savez_compressed(f, t=task["t"], pred=P + task["persist"][:, None], level=task["level"],
                        persist=task["persist"], test_h=task["test_h"], val_mse=v)
    return f


def anfis_split(task, h):
    T = len(task["year"])
    ty = task["year"][np.minimum(task["t"] + h, T - 1)]
    ok = task["t"] + h < T
    return ok & (ty <= TRAIN_END), ok & (ty > TRAIN_END) & (ty <= VAL_END)


def anfis_unit(a):
    code, k, h, seed = a
    f = f"{OUT}/preds/{code}_k{k}_h{h}_ANFIS-MV_s{seed}.npz"
    if os.path.exists(f):
        return f
    task = make_mv_task(code, k, 12)
    Xa = anfis_inputs(task)
    y = np.nan_to_num(task["Y"][:, h - 1])
    tr, va = anfis_split(task, h)
    cfile = f"{OUT}/tune/{code}_k{k}_h{h}_anfis.json"
    if os.path.exists(cfile):
        c = json.load(open(cfile))["c"]
    else:
        sc = {}
        for c in (2, 3, 4):
            fis, p0 = initial_fis(Xa[tr], y[tr], c, seed=0)
            p, _ = train_gradient(fis, Xa[tr], y[tr], p0, 200, hybrid=True)
            sc[c] = float(np.sqrt(np.mean((fis.predict(p, Xa[va])[0] - y[va]) ** 2)))
        c = min(sc, key=sc.get)
        json.dump(dict(c=c, val_rmse=sc), open(cfile, "w"))
    fis, p0 = initial_fis(Xa[tr], y[tr], c, seed=seed)
    lo, hi = bounds(fis, Xa[tr], p0)
    out = {}
    p, _ = train_gradient(fis, Xa[tr], y[tr], p0, 1000, hybrid=True)
    out["ANFIS-HB-MV"] = fis.predict(p, Xa)[0]
    p, _ = train_ga(fis, Xa[tr], y[tr], p0, lo, hi, NFE, seed)
    out["ANFIS-GA-MV"] = fis.predict(p, Xa)[0]
    np.savez_compressed(f, t=task["t"], level=task["level"][:, h - 1], persist=task["persist"],
                        test=task["test_h"][:, h - 1], c=c,
                        **{m: v + task["persist"] for m, v in out.items()})
    return f


if __name__ == "__main__":
    from multiprocessing import Pool
    for d in ("tune", "preds"):
        os.makedirs(f"{OUT}/{d}", exist_ok=True)
    nproc = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    codes = list(STATIONS.Station)
    stages = [("tune", tune_unit, list(itertools.product(codes, SCALES, DEEP))),
              ("deep", deep_unit, [(c, k, m, s) for s in SEEDS for c in codes for k in SCALES for m in DEEP]),
              ("anfis", anfis_unit, [(c, k, h, s) for s in SEEDS for c in codes for k in SCALES for h in LEADS])]
    with Pool(nproc) as pool:
        for stage, fn, units in stages:
            for i, f in enumerate(pool.imap_unordered(fn, units), 1):
                print(f"{stage} {i}/{len(units)} {os.path.basename(f)}", flush=True)
