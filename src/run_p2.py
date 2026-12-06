"""Robustness check on a second period: train 1950-1994, validation 1995-2004, test 2005-2014.
SPEI and scalers re-calibrated on 1950-1994; full protocol repeated (validation tuning included); 5 seeds.
Models: Persistence, LSTM, ANFIS-GA (univariate, persistence-anchored), LSTM-MV, iTransformer, TimeXer,
ANFIS-HB-MV, ANFIS-GA-MV."""
import os, sys, json, itertools
os.environ["PERIOD"] = "2"
os.environ["MODE"] = "delta"
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np
import torch
torch.set_num_threads(1)
import run_mv, run
from dataset import make_task, STATIONS
from anfis import initial_fis, bounds, train_ga

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = f"{ROOT}/results_p2"
run_mv.OUT = OUT
SEEDS = range(5)
DEEP = ["LSTM-MV", "iTransformer", "TimeXer"]


def uni_unit(a):
    code, k, h, seed = a
    f = f"{OUT}/preds/{code}_k{k}_h{h}_UNI_s{seed}.npz"
    if os.path.exists(f):
        return f
    t = run.prep(make_task(code, k, h))
    cfile = f"{OUT}/tune/{code}_k{k}_h{h}_uni.json"
    if os.path.exists(cfile):
        c = json.load(open(cfile))["c"]
    else:
        c, sc = run.choose_clusters(t)
        json.dump(dict(c=c, val_rmse=sc), open(cfile, "w"))
    tr = t["split"] == "train"
    X, y = t["X"][tr], t["Y"][tr]
    fis, p0 = initial_fis(X, y, c, seed=seed)
    lo, hi = bounds(fis, X, p0)
    p, _ = train_ga(fis, X, y, p0, lo, hi, run.NFE, seed)
    ga = fis.predict(p, t["X"])[0] + t["persist"]
    lstm = run.train_lstm(t, seed) + t["persist"]
    np.savez_compressed(f, split=t["split"], y=t["Y_level"], persist=t["persist"], t=t["t"],
                        **{"ANFIS-GA": ga, "LSTM": lstm})
    return f


if __name__ == "__main__":
    from multiprocessing import Pool
    for d in ("tune", "preds"):
        os.makedirs(f"{OUT}/{d}", exist_ok=True)
    codes = list(STATIONS.Station)
    stages = [("tune", run_mv.tune_unit, list(itertools.product(codes, (3, 6, 12), DEEP))),
              ("deep", run_mv.deep_unit, [(c, k, m, s) for s in SEEDS for c in codes for k in (3, 6, 12) for m in DEEP]),
              ("anfis", run_mv.anfis_unit, [(c, k, h, s) for s in SEEDS for c in codes for k in (3, 6, 12) for h in (1, 3, 6)]),
              ("uni", uni_unit, [(c, k, h, s) for s in SEEDS for c in codes for k in (3, 6, 12) for h in (1, 3, 6)])]
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 2) as pool:
        for stage, fn, units in stages:
            for i, f in enumerate(pool.imap_unordered(fn, units), 1):
                print(f"{stage} {i}/{len(units)} {os.path.basename(f)}", flush=True)
    print("ALL DONE", flush=True)
