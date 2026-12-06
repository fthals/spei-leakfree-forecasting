"""Univariate experiments: all stations x SPEI-{3,6,12} x lead {1,3,6} x seeds.
Models: Persistence, LSTM, ANFIS-BP, ANFIS-HB, ANFIS-SA, ANFIS-GA, ANFIS-PSO.
Every ANFIS variant of a (task, seed) starts from the same FCM-initialised FIS; metaheuristics
share the same NFE budget. Test predictions are saved per run for the statistical analysis.
"""
import os, sys, json, time, itertools
import numpy as np

os.environ.setdefault("OMP_NUM_THREADS", "1")
import torch
torch.set_num_threads(1)

from dataset import make_task, STATIONS
from anfis import initial_fis, bounds, train_sa, train_ga, train_pso, train_gradient

MODE = os.environ.get("MODE", "level")   # "level": target SPEI(t+h); "delta": target SPEI(t+h)-SPEI(t)
OUT = os.path.join(os.path.dirname(__file__), "results" if MODE == "level" else "results_delta")
NFE = 30000
EPOCHS = 1000
SEEDS = range(10)
SCALES, LEADS = [3, 6, 12], [1, 3, 6]
CLUSTERS = [2, 3, 4]


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def prep(t):
    """In delta mode the models learn the change from persistence; predictions are re-anchored."""
    if MODE == "delta":
        t = dict(t); t["Y_level"] = t["Y"]; t["Y"] = t["Y"] - t["persist"]
    return t


def choose_clusters(t):
    tr, va = t["split"] == "train", t["split"] == "val"
    scores = {}
    for c in CLUSTERS:
        fis, p0 = initial_fis(t["X"][tr], t["Y"][tr], c, seed=0)
        p, _ = train_gradient(fis, t["X"][tr], t["Y"][tr], p0, 200, hybrid=True)
        scores[c] = rmse(fis.predict(p, t["X"][va])[0], t["Y"][va])
    return min(scores, key=scores.get), scores


class LSTMNet(torch.nn.Module):
    def __init__(self, hidden=32):
        super().__init__()
        self.lstm = torch.nn.LSTM(1, hidden, batch_first=True)
        self.drop = torch.nn.Dropout(0.2)
        self.out = torch.nn.Linear(hidden, 1)

    def forward(self, x):
        h, _ = self.lstm(x)
        return self.out(self.drop(h[:, -1])).squeeze(-1)


def train_lstm(t, seed, max_epochs=300, patience=30, bs=32):
    torch.manual_seed(seed); np.random.seed(seed)
    tr, va = t["split"] == "train", t["split"] == "val"
    Xtr, ytr = torch.tensor(t["S"][tr], dtype=torch.float32), torch.tensor(t["Y"][tr], dtype=torch.float32)
    Xva, yva = torch.tensor(t["S"][va], dtype=torch.float32), torch.tensor(t["Y"][va], dtype=torch.float32)
    net = LSTMNet(); opt = torch.optim.Adam(net.parameters(), 1e-3)
    best, best_state, wait = np.inf, None, 0
    for ep in range(max_epochs):
        net.train()
        perm = torch.randperm(len(Xtr))
        for i in range(0, len(perm), bs):
            b = perm[i:i + bs]
            opt.zero_grad(); loss = torch.mean((net(Xtr[b]) - ytr[b]) ** 2); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            v = torch.mean((net(Xva) - yva) ** 2).item()
        if v < best - 1e-6:
            best, wait = v, 0
            best_state = {k: x.clone() for k, x in net.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break
    net.load_state_dict(best_state); net.eval()
    with torch.no_grad():
        return net(torch.tensor(t["S"], dtype=torch.float32)).numpy().astype(float)


def run_unit(args):
    code, k, h, seed, c = args
    f = f"{OUT}/preds/{code}_k{k}_h{h}_s{seed}.npz"
    if os.path.exists(f):
        return f
    t = prep(make_task(code, k, h))
    tr = t["split"] == "train"
    X, y = t["X"][tr], t["Y"][tr]
    fis, p0 = initial_fis(X, y, c, seed=seed)
    lo, hi = bounds(fis, X, p0)
    preds, curves, times = {}, {}, {}
    for name, fn in [("ANFIS-HB", lambda: train_gradient(fis, X, y, p0, EPOCHS, True)),
                     ("ANFIS-BP", lambda: train_gradient(fis, X, y, p0, EPOCHS, False)),
                     ("ANFIS-SA", lambda: train_sa(fis, X, y, p0, lo, hi, NFE, seed)),
                     ("ANFIS-GA", lambda: train_ga(fis, X, y, p0, lo, hi, NFE, seed)),
                     ("ANFIS-PSO", lambda: train_pso(fis, X, y, p0, lo, hi, NFE, seed))]:
        t0 = time.time(); p, cv = fn(); times[name] = time.time() - t0
        preds[name] = fis.predict(p, t["X"])[0]; curves[name] = np.array(cv)
    t0 = time.time(); preds["LSTM"] = train_lstm(t, seed); times["LSTM"] = time.time() - t0
    if MODE == "delta":
        preds = {m: p + t["persist"] for m, p in preds.items()}
    np.savez_compressed(f, split=t["split"], y=t.get("Y_level", t["Y"]), persist=t["persist"], t=t["t"],
                        models=np.array(list(preds)), P=np.array([preds[m] for m in preds]),
                        **{f"curve_{m}": curves[m] for m in curves},
                        times=json.dumps(times), c=c, lags=np.array(t["lags"]))
    return f


if __name__ == "__main__":
    os.makedirs(f"{OUT}/preds", exist_ok=True)
    cfile = f"{OUT}/clusters.json"
    clusters = json.load(open(cfile)) if os.path.exists(cfile) else {}
    tasks = list(itertools.product(STATIONS.Station, SCALES, LEADS))
    for code, k, h in tasks:
        key = f"{code}_{k}_{h}"
        if key not in clusters:
            c, sc = choose_clusters(prep(make_task(code, k, h)))
            clusters[key] = {"c": c, "val_rmse": sc}
            json.dump(clusters, open(cfile, "w"), indent=1)
    units = [(code, k, h, s, clusters[f"{code}_{k}_{h}"]["c"]) for s in SEEDS for code, k, h in tasks]
    nproc = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    from multiprocessing import Pool
    with Pool(nproc) as pool:
        for i, f in enumerate(pool.imap_unordered(run_unit, units), 1):
            print(f"{i}/{len(units)} {os.path.basename(f)}", flush=True)
