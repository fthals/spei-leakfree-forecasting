"""Computational cost: parameters, training time and inference time (single CPU thread, seed 0,
chosen configurations) on three representative tasks. Univariate models and ANFIS-MV are fitted once per
lead (direct strategy); deep multivariate models predict all six leads with one model."""
import os, json, time
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MODE"] = "delta"
import numpy as np
import pandas as pd
import torch
torch.set_num_threads(1)
import run
from dataset import make_task
from mv_dataset import make_mv_task, anfis_inputs
from deep_models import fit_predict
from anfis import initial_fis, bounds, train_ga, train_gradient
from run_mv import anfis_split, NFE
from analysis import NAMES

ROOT = os.path.dirname(os.path.abspath(__file__))
TASKS = [(17030, 3), (17128, 6), (17270, 12)]
rows = []


def timeit_inf(fn, reps=50):
    fn(); t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    return (time.perf_counter() - t0) / reps


for code, k in TASKS:
    # univariate, lead 3 as representative per-lead fit
    t = run.prep(make_task(code, k, 3)); tr = t["split"] == "train"; te = t["split"] == "test"
    c = json.load(open(f"{ROOT}/results_delta/clusters.json"))[f"{code}_{k}_3"]["c"]
    X, y = t["X"][tr], t["Y"][tr]
    fis, p0 = initial_fis(X, y, c, seed=0); lo, hi = bounds(fis, X, p0)
    t0 = time.perf_counter(); p, _ = train_ga(fis, X, y, p0, lo, hi, NFE, 0); tga = time.perf_counter() - t0
    rows.append(dict(Task=f"{NAMES[code]} SPEI-{k}", Model="ANFIS-GA", Params=fis.n_par, Fits_per_task=3,
                     Train_s=tga, Infer_ms=1e3 * timeit_inf(lambda: fis.predict(p, t["X"][te]))))
    t0 = time.perf_counter(); p, _ = train_gradient(fis, X, y, p0, 1000, True); thb = time.perf_counter() - t0
    rows.append(dict(Task=f"{NAMES[code]} SPEI-{k}", Model="ANFIS-HB", Params=fis.n_par, Fits_per_task=3,
                     Train_s=thb, Infer_ms=1e3 * timeit_inf(lambda: fis.predict(p, t["X"][te]))))
    t0 = time.perf_counter(); run.train_lstm(t, 0); tl = time.perf_counter() - t0
    net = run.LSTMNet(); nl = sum(q.numel() for q in net.parameters()); S = torch.tensor(t["S"][te], dtype=torch.float32)
    net.eval()
    with torch.no_grad():
        inf = timeit_inf(lambda: net(S))
    rows.append(dict(Task=f"{NAMES[code]} SPEI-{k}", Model="LSTM", Params=nl, Fits_per_task=3, Train_s=tl, Infer_ms=1e3 * inf))
    # ANFIS-GA-MV (lead 3)
    task = make_mv_task(code, k, 12); Xa = anfis_inputs(task); ya = np.nan_to_num(task["Y"][:, 2]); tra, _ = anfis_split(task, 3)
    ca = json.load(open(f"{ROOT}/results_mv/tune/{code}_k{k}_h3_anfis.json"))["c"]
    fis, p0 = initial_fis(Xa[tra], ya[tra], ca, seed=0); lo, hi = bounds(fis, Xa[tra], p0)
    t0 = time.perf_counter(); p, _ = train_ga(fis, Xa[tra], ya[tra], p0, lo, hi, NFE, 0); tgm = time.perf_counter() - t0
    tem = task["test_h"][:, 2]
    rows.append(dict(Task=f"{NAMES[code]} SPEI-{k}", Model="ANFIS-GA-MV", Params=fis.n_par, Fits_per_task=3,
                     Train_s=tgm, Infer_ms=1e3 * timeit_inf(lambda: fis.predict(p, Xa[tem]))))
    # deep multivariate
    for m in ("LSTM-MV", "PatchTST", "iTransformer", "TimeXer"):
        cfg = json.load(open(f"{ROOT}/results_mv/tune/{code}_k{k}_{m}.json"))["best"]
        task = make_mv_task(code, k, cfg["L"])
        t0 = time.perf_counter(); _, _, net = fit_predict(m, task, 0, cfg["d_model"], cfg["e_layers"]); td = time.perf_counter() - t0
        Xt = torch.tensor(task["X"][task["test_h"][:, 2]]); net.eval()
        with torch.no_grad():
            inf = timeit_inf(lambda: net(Xt))
        rows.append(dict(Task=f"{NAMES[code]} SPEI-{k}", Model=m, Params=sum(q.numel() for q in net.parameters()),
                         Fits_per_task=1, Train_s=td, Infer_ms=1e3 * inf))
    print("done", code, k, flush=True)

df = pd.DataFrame(rows)
df["Train_s_per_task_3leads"] = df.Train_s * df.Fits_per_task
os.makedirs(f"{ROOT}/results_cost", exist_ok=True)
df.to_pickle(f"{ROOT}/results_cost/cost.pkl")
order = ["ANFIS-HB", "ANFIS-GA", "LSTM", "ANFIS-GA-MV", "LSTM-MV", "PatchTST", "iTransformer", "TimeXer"]
s = df.groupby("Model")[["Params", "Train_s", "Train_s_per_task_3leads", "Infer_ms"]].mean().reindex(order)
print(df.round(3).to_string()); print(s.round(2).to_string())
