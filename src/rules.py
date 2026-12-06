"""ANFIS-GA-MV rule analysis (seed 0, every station/scale/lead).

The seed-0 models are retrained deterministically and checked against the saved Experiment C
predictions, so the analysed rule bases are exactly the reported models.

Outputs
  * input importance: mean |dy/dx_i| * sd(x_i) over test samples (central differences), share per task
  * rule table: antecedent centres (in standardised units) with linguistic labels, test firing share,
    firing share during drought months (SPEI-k <= -1), and the strongest consequent terms
"""
import os, json
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np
import pandas as pd
from mv_dataset import make_mv_task, anfis_inputs, VARS
from anfis import initial_fis, bounds, train_ga
from run_mv import anfis_split, NFE
from dataset import STATIONS
from analysis import NAMES

ROOT = os.path.dirname(os.path.abspath(__file__))
MV = f"{ROOT}/results_mv"
OUT = f"{ROOT}/results_rules"


def label(c):
    return ("very low" if c < -1.5 else "low" if c < -0.5 else "medium" if c <= 0.5 else "high" if c <= 1.5 else "very high")


def unit(a):
    code, k, h = a
    f = f"{OUT}/{code}_k{k}_h{h}.json"
    if os.path.exists(f):
        return f
    c = json.load(open(f"{MV}/tune/{code}_k{k}_h{h}_anfis.json"))["c"]
    task = make_mv_task(code, k, 12)
    Xa = anfis_inputs(task)
    names = VARS + [f"SPEI-{k}(t-{l - 1})" for l in task["lags"] if l != 1]
    y = np.nan_to_num(task["Y"][:, h - 1])
    tr, va = anfis_split(task, h)
    fis, p0 = initial_fis(Xa[tr], y[tr], c, seed=0)
    lo, hi = bounds(fis, Xa[tr], p0)
    p, _ = train_ga(fis, Xa[tr], y[tr], p0, lo, hi, NFE, 0)
    pred = fis.predict(p, Xa)[0] + task["persist"]
    saved = np.load(f"{MV}/preds/{code}_k{k}_h{h}_ANFIS-MV_s0.npz")
    same = bool(np.allclose(saved["ANFIS-GA-MV"], pred, atol=1e-8))
    te = task["test_h"][:, h - 1]
    Xt = Xa[te]
    # input importance (local sensitivity x spread)
    sd = Xa[tr].std(0)
    imp = []
    for i in range(Xa.shape[1]):
        e = np.zeros(Xa.shape[1]); e[i] = 1e-3
        g = (fis.predict(p, Xt + e)[0] - fis.predict(p, Xt - e)[0]) / 2e-3
        imp.append(float(np.mean(np.abs(g)) * sd[i]))
    imp = np.array(imp); share = (imp / imp.sum()).tolist()
    # rules
    sig, cen, cons = fis.unpack(p[None]); sig, cen, cons = np.abs(sig[0]), cen[0], cons[0]
    wn = fis.firing(Xt, sig[None], cen[None])[0]                       # (n_test, c)
    drought = task["A"][task["t"][te], task["tgt"]] <= -1               # current SPEI-k <= -1 at issue time
    rules = []
    for j in range(c):
        terms = sorted(range(len(names)), key=lambda i: -abs(cons[j, i]) * sd[i])[:3]
        rules.append(dict(rule=j + 1,
                          antecedent={names[i]: [round(float(cen[i, j]), 2), round(float(sig[i, j]), 2), label(cen[i, j])]
                                      for i in range(len(names))},
                          firing_share_test=float(wn[:, j].mean()),
                          firing_share_drought=float(wn[drought, j].mean()) if drought.any() else None,
                          top_consequent={names[i]: round(float(cons[j, i]), 3) for i in terms},
                          bias=round(float(cons[j, -1]), 3)))
    json.dump(dict(code=code, station=NAMES[code], k=k, h=h, clusters=c, reproduces_saved=same, inputs=names,
                   importance_share=share, n_drought_test=int(drought.sum()), rules=rules), open(f, "w"), indent=1)
    return f


if __name__ == "__main__":
    import sys
    from multiprocessing import Pool
    os.makedirs(OUT, exist_ok=True)
    units = [(c, k, h) for c in STATIONS.Station for k in (3, 6, 12) for h in (1, 3, 6)]
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 2) as pool:
        for i, f in enumerate(pool.imap_unordered(unit, units), 1):
            print(f"rules {i}/{len(units)} {os.path.basename(f)}", flush=True)
    print("ALL DONE", flush=True)
