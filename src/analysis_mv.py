"""Experiment C analysis, merged with the univariate Experiment B models on identical test months."""
import glob, os, re
import numpy as np
import pandas as pd
from analysis import metrics, dm_test, NAMES, friedman

ROOT = os.path.dirname(os.path.abspath(__file__))
UNI = ["LSTM", "ANFIS-HB", "ANFIS-GA", "ANFIS-PSO", "ANFIS-SA", "ANFIS-BP"]
MV = ["LSTM-MV", "iTransformer", "TimeXer", "PatchTST", "ANFIS-HB-MV", "ANFIS-GA-MV"]
DROUGHT_SET = ["Persistence", "LSTM", "ANFIS-HB", "ANFIS-GA", "ANFIS-PSO", "ANFIS-SA", "ANFIS-BP",
               "LSTM-MV", "PatchTST", "iTransformer", "TimeXer", "ANFIS-HB-MV", "ANFIS-GA-MV"]
ORDER_C = ["Persistence"] + UNI + MV


def load_c():
    rec = {}   # (code,k,h) -> {"y":..., "t":..., "Persistence": arr, model: [seed arrays]}
    for f in glob.glob(f"{ROOT}/results_delta/preds/*.npz"):
        code, k, h, s = map(int, re.findall(r"(\d+)_k(\d+)_h(\d+)_s(\d+)", f)[0])
        z = np.load(f); te = z["split"] == "test"
        r = rec.setdefault((code, k, h), {"t": z["t"][te], "y": z["y"][te], "Persistence": z["persist"][te]})
        assert np.array_equal(r["t"], z["t"][te])
        for m, p in zip(z["models"], z["P"]):
            if str(m) in UNI:
                r.setdefault(f"{m}", {})[s] = p[te]
    for f in glob.glob(f"{ROOT}/results_mv/preds/*_k*_s*.npz"):
        b = os.path.basename(f)
        m1 = re.match(r"(\d+)_k(\d+)_(LSTM-MV|iTransformer|TimeXer|PatchTST)_s(\d+)\.npz", b)
        m2 = re.match(r"(\d+)_k(\d+)_h(\d+)_ANFIS-MV_s(\d+)\.npz", b)
        z = np.load(f)
        if m1:
            code, k, name, s = int(m1[1]), int(m1[2]), m1[3], int(m1[4])
            for h in (1, 3, 6):
                r = rec[(code, k, h)]; te = z["test_h"][:, h - 1]
                assert np.array_equal(r["t"], z["t"][te]) and np.allclose(r["y"], z["level"][te, h - 1])
                r.setdefault(name, {})[s] = z["pred"][te, h - 1]
        elif m2:
            code, k, h, s = map(int, m2.groups())
            r = rec[(code, k, h)]; te = z["test"]
            assert np.array_equal(r["t"], z["t"][te]) and np.allclose(r["y"], z["level"][te])
            for name in ("ANFIS-HB-MV", "ANFIS-GA-MV"):
                r.setdefault(name, {})[s] = z[name][te]
    rows = []
    for (code, k, h), r in rec.items():
        for m in ORDER_C:
            if m == "Persistence":
                seeds = {0: r["Persistence"]}
            else:
                seeds = r.get(m, {})
            for s, p in seeds.items():
                rows.append(dict(Station=NAMES[code], Code=code, Scale=f"SPEI-{k}", k=k, Lead=h, Seed=s, Model=m,
                                 **metrics(r["y"], p, r["Persistence"])))
    return pd.DataFrame(rows), rec


def dm_c(rec, refs=("Persistence", "LSTM", "ANFIS-GA")):
    rows = []
    for (code, k, h), r in sorted(rec.items()):
        y = r["y"]
        ens = {m: (r["Persistence"] if m == "Persistence" else np.mean(list(r[m].values()), 0))
               for m in ORDER_C if m == "Persistence" or m in r}
        for m in MV:
            if m not in ens:
                continue
            for ref in refs:
                if ref not in ens or ref == m:
                    continue
                s, p = dm_test(ens[m] - y, ens[ref] - y, h)
                rows.append(dict(Station=NAMES[code], Scale=f"SPEI-{k}", Lead=h, Model=m, vs=ref, DM=s, p=p,
                                 better=bool(s < 0 and p < 0.05), worse=bool(s > 0 and p < 0.05)))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    df, rec = load_c()
    print(df.groupby("Model").size().to_dict())
    pd.set_option("display.width", 250)
    print(df.groupby(["Scale", "Lead", "Model"]).SS_persist.mean().unstack()[[m for m in ORDER_C if m in df.Model.unique()]].round(3))
    print(df.groupby("Model")[["RMSE", "SS_persist", "ClassAcc", "CSI"]].mean().reindex(ORDER_C).round(3))
