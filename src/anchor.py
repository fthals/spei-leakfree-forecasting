"""Clim-Acc-anchored learning models: target = SPEI-k(t+h) - ClimAcc(t,h); forecast = ClimAcc + prediction.
Same inputs, configurations, seeds and splits as the persistence-anchored models. PERIOD=2 -> earlier decade."""
import os, sys, json, itertools
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np, torch
torch.set_num_threads(1)
from mv_dataset import make_mv_task, anfis_inputs
from deep_models import fit_predict
from extra_baselines import clim_acc, ridge_fit, ALPHAS
from anfis import initial_fis, bounds, train_ga
from run_mv import NFE, anfis_split
from dataset import STATIONS
P2 = os.environ.get("PERIOD") == "2"
ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = f"{ROOT}/results_anchor{'_p2' if P2 else ''}"
TUNE = f"{ROOT}/results_p2/tune" if P2 else f"{ROOT}/results_mv/tune"
SEEDS = range(int(os.environ.get("NSEED", "3")))
_cache = {}

def anchored(code, k, L):
    key = (code, k, L)
    if key not in _cache:
        task = make_mv_task(code, k, L); fc = clim_acc(code, k)
        anc = np.array([[fc(int(t), h) for h in range(1, 7)] for t in task["t"]])
        task = dict(task, Y=task["level"] - anc); task["anchor"] = anc; _cache[key] = task
    return _cache[key]

def deep_unit(a):
    code, k, name, seed = a
    f = f"{OUT}/{code}_k{k}_{name}_s{seed}.npz"
    if os.path.exists(f): return f
    c = json.load(open(f"{TUNE}/{code}_k{k}_{name}.json"))["best"]
    task = anchored(code, k, c["L"])
    P, _, _ = fit_predict(name, task, seed, c["d_model"], c["e_layers"])
    np.savez_compressed(f, t=task["t"], pred=P + task["anchor"], level=task["level"], persist=task["persist"], test_h=task["test_h"])
    return f

def anfis_unit(a):
    code, k, h, seed = a
    f = f"{OUT}/{code}_k{k}_h{h}_ANFIS-GA-MV_s{seed}.npz"
    if os.path.exists(f): return f
    task = anchored(code, k, 12); Xa = anfis_inputs(task); y = np.nan_to_num(task["Y"][:, h - 1]); tr, va = anfis_split(task, h)
    c = json.load(open(f"{TUNE}/{code}_k{k}_h{h}_anfis.json"))["c"]
    fis, p0 = initial_fis(Xa[tr], y[tr], c, seed=seed); lo, hi = bounds(fis, Xa[tr], p0)
    p, _ = train_ga(fis, Xa[tr], y[tr], p0, lo, hi, NFE, seed)
    np.savez_compressed(f, t=task["t"], level=task["level"][:, h - 1], persist=task["persist"], test=task["test_h"][:, h - 1],
                        pred=fis.predict(p, Xa)[0] + task["anchor"][:, h - 1])
    return f

def ridge_unit(a):
    code, k, h = a
    f = f"{OUT}/{code}_k{k}_h{h}_Ridge.npz"
    if os.path.exists(f): return f
    task = anchored(code, k, 12); X = anfis_inputs(task); y = np.nan_to_num(task["Y"][:, h - 1]); tr, va = anfis_split(task, h)
    sc = {al: np.mean((ridge_fit(X[tr], y[tr], al)(X[va]) - y[va]) ** 2) for al in ALPHAS}; al = min(sc, key=sc.get)
    np.savez_compressed(f, t=task["t"], level=task["level"][:, h - 1], persist=task["persist"], test=task["test_h"][:, h - 1],
                        pred=ridge_fit(X[tr], y[tr], al)(X) + task["anchor"][:, h - 1])
    return f

if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True); codes = list(STATIONS.Station)
    for u in itertools.product(codes, (3, 6, 12), (1, 3, 6)): ridge_unit(u)
    print("ridge done", flush=True)
    from multiprocessing import Pool
    units = [(c, k, m, s) for s in SEEDS for c in codes for k in (3, 6, 12) for m in ("TimeXer", "iTransformer")]
    with Pool(2) as pool:
        for i, f in enumerate(pool.imap_unordered(deep_unit, units), 1): print(f"deep {i}/{len(units)}", flush=True)
        ua = [(c, k, h, s) for s in SEEDS for c in codes for k in (3, 6, 12) for h in (1, 3, 6)]
        for i, f in enumerate(pool.imap_unordered(anfis_unit, ua), 1): print(f"anfis {i}/{len(ua)}", flush=True)
    print("ALL DONE", flush=True)
