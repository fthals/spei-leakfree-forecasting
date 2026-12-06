"""Analyses for the input ablation, the ANFIS-GA-MV rule bases and the second test period."""
import glob, json, os, re
import numpy as np
import pandas as pd
from scipy import stats
from analysis import metrics, NAMES, friedman

ROOT = os.path.dirname(os.path.abspath(__file__))
sk = lambda p, y, per: 1 - np.mean((p - y) ** 2) / np.mean((per - y) ** 2)


# ----------------------------------------------------------------------------- ablation
def ablation():
    rows = []
    for f in glob.glob(f"{ROOT}/results_abl/*.npz"):
        b = os.path.basename(f)
        m1 = re.match(r"(\d+)_k(\d+)_TimeXer_(SPEI|CLIM)_s(\d+)\.npz", b)
        m2 = re.match(r"(\d+)_k(\d+)_h(\d+)_ANFIS-GA-MV_(SPEI|CLIM)_s(\d+)\.npz", b)
        z = np.load(f)
        if m1:
            code, k, s, seed = int(m1[1]), int(m1[2]), m1[3], int(m1[4])
            for h in (1, 3, 6):
                te = z["test_h"][:, h - 1]
                rows.append(dict(Code=code, k=k, Lead=h, Seed=seed, Model="TimeXer", Inputs=s,
                                 RMSE=np.sqrt(np.mean((z["pred"][te, h - 1] - z["level"][te, h - 1]) ** 2)),
                                 SS=sk(z["pred"][te, h - 1], z["level"][te, h - 1], z["persist"][te])))
        elif m2:
            code, k, h, s, seed = int(m2[1]), int(m2[2]), int(m2[3]), m2[4], int(m2[5])
            te = z["test"]
            rows.append(dict(Code=code, k=k, Lead=h, Seed=seed, Model="ANFIS-GA-MV", Inputs=s,
                             RMSE=np.sqrt(np.mean((z["pred"][te] - z["level"][te]) ** 2)),
                             SS=sk(z["pred"][te], z["level"][te], z["persist"][te])))
    # full-input reference: Experiment C, seeds 0-4
    for f in glob.glob(f"{ROOT}/results_mv/preds/*_k*_TimeXer_s[0-4].npz"):
        code, k, seed = map(int, re.findall(r"(\d+)_k(\d+)_TimeXer_s(\d+)", f)[0])
        z = np.load(f)
        for h in (1, 3, 6):
            te = z["test_h"][:, h - 1]
            rows.append(dict(Code=code, k=k, Lead=h, Seed=seed, Model="TimeXer", Inputs="ALL",
                             RMSE=np.sqrt(np.mean((z["pred"][te, h - 1] - z["level"][te, h - 1]) ** 2)),
                             SS=sk(z["pred"][te, h - 1], z["level"][te, h - 1], z["persist"][te])))
    for f in glob.glob(f"{ROOT}/results_mv/preds/*_ANFIS-MV_s[0-4].npz"):
        code, k, h, seed = map(int, re.findall(r"(\d+)_k(\d+)_h(\d+)_ANFIS-MV_s(\d+)", f)[0])
        z = np.load(f); te = z["test"]
        rows.append(dict(Code=code, k=k, Lead=h, Seed=seed, Model="ANFIS-GA-MV", Inputs="ALL",
                         RMSE=np.sqrt(np.mean((z["ANFIS-GA-MV"][te] - z["level"][te]) ** 2)),
                         SS=sk(z["ANFIS-GA-MV"][te], z["level"][te], z["persist"][te])))
    df = pd.DataFrame(rows)
    df["Station"] = df.Code.map(NAMES); df["Scale"] = "SPEI-" + df.k.astype(str)
    task = df.groupby(["Model", "Inputs", "Station", "Scale", "Lead"])[["RMSE", "SS"]].mean().reset_index()
    tests = []
    for m in ("TimeXer", "ANFIS-GA-MV"):
        p = task[task.Model == m].pivot_table(index=["Station", "Scale", "Lead"], columns="Inputs", values="RMSE")
        for a, b in (("ALL", "SPEI"), ("ALL", "CLIM"), ("SPEI", "CLIM")):
            w = stats.wilcoxon(p[a], p[b])
            tests.append(dict(Model=m, A=a, B=b, n=len(p), A_better=int((p[a] < p[b]).sum()),
                              median_RMSE_diff=float(np.median(p[a] - p[b])), p=w.pvalue))
    t = pd.DataFrame(tests); t["p_holm"] = np.minimum(1, t.p * len(t))   # Bonferroni-Holm upper bound
    t = t.sort_values("p").reset_index(drop=True)
    t["p_holm"] = np.minimum(1, np.maximum.accumulate(t.p * (len(t) - np.arange(len(t)))))
    return df, task, t


# ----------------------------------------------------------------------------- rules
GROUPS = {"P": "Climate", "T": "Climate", "PET": "Climate", "D": "Climate",
          "SPEI-1": "Drought state", "SPEI-3": "Drought state", "SPEI-6": "Drought state", "SPEI-12": "Drought state"}


def rules():
    imp, rr = [], []
    for f in glob.glob(f"{ROOT}/results_rules/*.json"):
        r = json.load(open(f))
        for n, s in zip(r["inputs"], r["importance_share"]):
            imp.append(dict(Station=r["station"], Scale=f"SPEI-{r['k']}", Lead=r["h"], Input=n if n in GROUPS else "Target lags",
                            Group=GROUPS.get(n, "Target lags"), Share=s, Reproduces=r["reproduces_saved"]))
        for ru in r["rules"]:
            rr.append(dict(Station=r["station"], Scale=f"SPEI-{r['k']}", Lead=r["h"], Rule=ru["rule"], Clusters=r["clusters"],
                           Firing_test=ru["firing_share_test"], Firing_drought=ru["firing_share_drought"],
                           Antecedent="; ".join(f"{k} {v[2]} ({v[0]:+.2f})" for k, v in ru["antecedent"].items() if k in GROUPS),
                           Top_consequent="; ".join(f"{k} {v:+.3f}" for k, v in ru["top_consequent"].items()), Bias=ru["bias"]))
    imp = pd.DataFrame(imp).groupby(["Station", "Scale", "Lead", "Input", "Group"], as_index=False).Share.sum()
    return imp, pd.DataFrame(rr)


# ----------------------------------------------------------------------------- second period
P2_MODELS = ["Persistence", "LSTM", "ANFIS-GA", "LSTM-MV", "iTransformer", "TimeXer", "ANFIS-HB-MV", "ANFIS-GA-MV"]


def period2():
    rec = {}
    for f in glob.glob(f"{ROOT}/results_p2/preds/*_UNI_s*.npz"):
        code, k, h, s = map(int, re.findall(r"(\d+)_k(\d+)_h(\d+)_UNI_s(\d+)", f)[0])
        z = np.load(f); te = z["split"] == "test"
        r = rec.setdefault((code, k, h), {"t": z["t"][te], "y": z["y"][te], "Persistence": {0: z["persist"][te]}})
        for m in ("LSTM", "ANFIS-GA"):
            r.setdefault(m, {})[s] = z[m][te]
    for f in glob.glob(f"{ROOT}/results_p2/preds/*_k*_s*.npz"):
        b = os.path.basename(f)
        m1 = re.match(r"(\d+)_k(\d+)_(LSTM-MV|iTransformer|TimeXer)_s(\d+)\.npz", b)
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
        for m in P2_MODELS:
            for s, p in r.get(m, {}).items():
                rows.append(dict(Station=NAMES[code], Code=code, Scale=f"SPEI-{k}", k=k, Lead=h, Seed=s, Model=m,
                                 **metrics(r["y"], p, r["Persistence"][0])))
    return pd.DataFrame(rows)
