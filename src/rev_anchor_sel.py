"""Validation-selected anchor: for each model and task, use the persistence- or Clim-Acc-anchored version,
whichever had the lower MSE on the validation targets. Seed ensembles (10 seeds main, 5 seeds earlier decade)."""
import sys, numpy as np, pandas as pd
from scipy.stats import wilcoxon
P2 = len(sys.argv) > 1 and sys.argv[1] == "2"
TE = (2005, 2014) if P2 else (2015, 2024); VA = (1995, 2004) if P2 else (2005, 2014); NS = 5 if P2 else 10
A = "results_anchor_p2" if P2 else "results_anchor"; SRC = "results_p2/preds" if P2 else "results_mv/preds"
EX = "results_p2/extra" if P2 else "results_extra/preds"; RIDGE_P = EX
yr = lambda i: 1950 + np.asarray(i) // 12
MODELS = ["Ridge", "ANFIS-GA-MV", "iTransformer", "TimeXer"]
rows, store, choice = [], {}, []
for code in [17030, 17056, 17100, 17128, 17220, 17270, 17300]:
    for k in (3, 6, 12):
        for h in (1, 3, 6):
            z = np.load(f"{EX}/{code}_k{k}_h{h}_EXTRA.npz"); tg = z["t"] + h; ok = np.isfinite(z["level"])
            idx = tg[ok]; y = z["level"][ok]; per = z["persist"][ok]; clim = z["Clim-Acc"][ok]
            def grab(files, key, lead):
                P = []
                for f in files:
                    q = np.load(f); arr = q[key][:, h - 1] if lead else q[key]; mp = dict(zip(q["t"] + h, arr)); P.append([mp.get(i, np.nan) for i in idx])
                return np.mean(P, 0)
            F = {"Persistence": per, "Clim-Acc": clim}
            F["Ridge|P"] = z["Ridge"][ok]; F["Ridge|C"] = grab([f"{A}/{code}_k{k}_h{h}_Ridge.npz"], "pred", False)
            F["ANFIS-GA-MV|P"] = grab([f"{SRC}/{code}_k{k}_h{h}_ANFIS-MV_s{s}.npz" for s in range(NS)], "ANFIS-GA-MV", False)
            F["ANFIS-GA-MV|C"] = grab([f"{A}/{code}_k{k}_h{h}_ANFIS-GA-MV_s{s}.npz" for s in range(NS)], "pred", False)
            for m in ("TimeXer", "iTransformer"):
                F[m + "|P"] = grab([f"{SRC}/{code}_k{k}_{m}_s{s}.npz" for s in range(NS)], "pred", True)
                F[m + "|C"] = grab([f"{A}/{code}_k{k}_{m}_s{s}.npz" for s in range(NS)], "pred", True)
            va = (yr(idx) >= VA[0]) & (yr(idx) <= VA[1]); te = (yr(idx) >= TE[0]) & (yr(idx) <= TE[1])
            for m in MODELS:
                vp = np.nanmean((F[m + "|P"][va] - y[va]) ** 2); vc = np.nanmean((F[m + "|C"][va] - y[va]) ** 2)
                F[m + "|S"] = F[m + ("|C" if vc < vp else "|P")]; choice.append(dict(Model=m, h=h, k=k, code=code, clim=vc < vp))
            mp = np.mean((per[te] - y[te]) ** 2)
            for m, f in F.items(): rows.append(dict(code=code, k=k, h=h, Model=m, SS=1 - np.mean((f[te] - y[te]) ** 2) / mp))
            store[(code, k, h)] = (idx[te], y[te], {m: f[te] for m, f in F.items()})
D = pd.DataFrame(rows); C = pd.DataFrame(choice); pd.set_option("display.width", 250)
cols = ["Clim-Acc"] + [f"{m}|{a}" for m in MODELS for a in "PCS"]
print("TEST", TE, "VAL", VA, "seeds", NS, " (|P persistence-anchored, |C Clim-Acc-anchored, |S validation-selected)")
print(D.groupby("Model").SS.mean()[cols].round(3).to_string())
print(D.groupby(["h", "Model"]).SS.mean().unstack()[cols].round(3).to_string())
print("share of tasks choosing Clim-Acc anchor by lead:"); print(C.groupby(["Model", "h"]).clim.mean().unstack().round(2))
rng = np.random.default_rng(0); t0 = (TE[0] - 1950) * 12
pairs = [(f"{m}|S", "Clim-Acc") for m in MODELS] + [(f"{m}|S", f"{m}|P") for m in MODELS] + [("TimeXer|S", "iTransformer|S"), ("ANFIS-GA-MV|S", "Ridge|S"), ("TimeXer|S", "Ridge|S")]
res = {p: [] for p in pairs}; mods = sorted({m for p in pairs for m in p})
for b in range(2001):
    w = np.ones(120) if b == 0 else np.bincount((rng.integers(0, 109, 10)[:, None] + np.arange(12)).ravel(), minlength=120).astype(float)
    ss = {m: [] for m in mods}
    for key, (idx, y, F) in store.items():
        ww = w[idx - t0]; mpp = np.sum(ww * (F["Persistence"] - y) ** 2)
        for m in mods: ss[m].append(1 - np.sum(ww * (F[m] - y) ** 2) / mpp)
    for a, c in pairs: res[(a, c)].append(np.mean(ss[a]) - np.mean(ss[c]))
g = D.pivot_table(index=["code", "k", "h"], columns="Model", values="SS")
for p, v in res.items():
    v = np.array(v); print(p, round(v[0], 3), np.round(np.percentile(v[1:], [2.5, 97.5]), 3), "better in", int((g[p[0]] > g[p[1]]).sum()), "/63 p_wilc", round(wilcoxon(g[p[0]], g[p[1]]).pvalue, 4))
D.to_csv(f"results_rev/anchor_sel_{'p2' if P2 else 'p1'}.csv", index=False); C.to_csv(f"results_rev/anchor_choice_{'p2' if P2 else 'p1'}.csv", index=False)
