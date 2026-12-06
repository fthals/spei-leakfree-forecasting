"""Input ablation for TimeXer and ANFIS-GA-MV.
Input sets:  SPEI  = SPEI-1, SPEI-3, SPEI-6, SPEI-12   (multi-scale drought state only)
             CLIM  = P, T, PET, D + target SPEI-k     (climate drivers + target history)
             ALL   = all 8 variates                   (Experiment C, seeds 0-4 reused)
Hyperparameters fixed at the full-input choices (TimeXer: L/d_model/layers; ANFIS: clusters);
samples restricted to the same issue months as the full-input task; 5 seeds."""
import os, sys, json, itertools
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np
import torch
torch.set_num_threads(1)
from mv_dataset import make_mv_task, anfis_inputs
from deep_models import fit_predict
from anfis import initial_fis, bounds, train_ga
from run_mv import anfis_split, NFE
from dataset import STATIONS

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = f"{ROOT}/results_abl"
MV = f"{ROOT}/results_mv"
SETS = {"SPEI": ["SPEI-1", "SPEI-3", "SPEI-6", "SPEI-12"], "CLIM": ["P", "T", "PET", "D"]}
SEEDS = range(5)


def subset_task(code, k, L, setname):
    v = SETS[setname] if setname == "SPEI" else SETS["CLIM"] + [f"SPEI-{k}"]
    full = make_mv_task(code, k, L)
    t = make_mv_task(code, k, L, v)
    keep = np.isin(t["t"], full["t"])
    for key in ("X", "Y", "level", "persist", "t", "train", "val", "test_h"):
        t[key] = t[key][keep]
    assert np.array_equal(t["t"], full["t"])
    return t


def tx_unit(a):
    code, k, setname, seed = a
    f = f"{OUT}/{code}_k{k}_TimeXer_{setname}_s{seed}.npz"
    if os.path.exists(f):
        return f
    c = json.load(open(f"{MV}/tune/{code}_k{k}_TimeXer.json"))["best"]
    task = subset_task(code, k, c["L"], setname)
    P, v, _ = fit_predict("TimeXer", task, seed, c["d_model"], c["e_layers"])
    np.savez_compressed(f, t=task["t"], pred=P + task["persist"][:, None], level=task["level"],
                        persist=task["persist"], test_h=task["test_h"])
    return f


def ga_unit(a):
    code, k, h, setname, seed = a
    f = f"{OUT}/{code}_k{k}_h{h}_ANFIS-GA-MV_{setname}_s{seed}.npz"
    if os.path.exists(f):
        return f
    c = json.load(open(f"{MV}/tune/{code}_k{k}_h{h}_anfis.json"))["c"]
    task = subset_task(code, k, 12, setname)
    Xa = anfis_inputs(task)
    y = np.nan_to_num(task["Y"][:, h - 1])
    tr, va = anfis_split(task, h)
    fis, p0 = initial_fis(Xa[tr], y[tr], c, seed=seed)
    lo, hi = bounds(fis, Xa[tr], p0)
    p, _ = train_ga(fis, Xa[tr], y[tr], p0, lo, hi, NFE, seed)
    np.savez_compressed(f, t=task["t"], level=task["level"][:, h - 1], persist=task["persist"],
                        test=task["test_h"][:, h - 1], pred=fis.predict(p, Xa)[0] + task["persist"],
                        n_inputs=Xa.shape[1], c=c)
    return f


if __name__ == "__main__":
    from multiprocessing import Pool
    os.makedirs(OUT, exist_ok=True)
    codes = list(STATIONS.Station)
    units_tx = [(c, k, s, sd) for sd in SEEDS for c in codes for k in (3, 6, 12) for s in SETS]
    units_ga = [(c, k, h, s, sd) for sd in SEEDS for c in codes for k in (3, 6, 12) for h in (1, 3, 6) for s in SETS]
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 2) as pool:
        for i, f in enumerate(pool.imap_unordered(tx_unit, units_tx), 1):
            print(f"tx {i}/{len(units_tx)} {os.path.basename(f)}", flush=True)
        for i, f in enumerate(pool.imap_unordered(ga_unit, units_ga), 1):
            print(f"ga {i}/{len(units_ga)} {os.path.basename(f)}", flush=True)
    print("ALL DONE", flush=True)
