import os, sys, glob, re, numpy as np, pandas as pd
P2 = len(sys.argv) > 1 and sys.argv[1] == "2"
lo, hi = (2005, 2014) if P2 else (2015, 2024)
A = "results_anchor_p2" if P2 else "results_anchor"
SRC = "results_p2/preds" if P2 else "results_mv/preds"
EX = "results_p2/extra" if P2 else "results_extra/preds"
year = lambda i: 1950 + np.asarray(i) // 12
rows = []; store = {}
for code in [17030, 17056, 17100, 17128, 17220, 17270, 17300]:
    for k in (3, 6, 12):
        for h in (1, 3, 6):
            z = np.load(f"{EX}/{code}_k{k}_h{h}_EXTRA.npz"); tg = z["t"] + h; sel = (year(tg) >= lo) & (year(tg) <= hi) & np.isfinite(z["level"])
            idx = tg[sel]; y = z["level"][sel]; per = z["persist"][sel]; F = {"Persistence": per, "Clim-Acc": z["Clim-Acc"][sel], "Ridge": z["Ridge"][sel]}
            def grab(files, key_pred, lead=True):
                P = []
                for f in files:
                    q = np.load(f); arr = q[key_pred][:, h - 1] if lead else q[key_pred]
                    mp = dict(zip(q["t"] + h, arr)); P.append([mp[i] for i in idx])
                return np.mean(P, 0)
            for m in ("TimeXer", "iTransformer"):
                F[m] = grab([f"{SRC}/{code}_k{k}_{m}_s{s}.npz" for s in range(3)], "pred")
                F[m + "*"] = grab([f"{A}/{code}_k{k}_{m}_s{s}.npz" for s in range(3)], "pred")
            F["ANFIS-GA-MV"] = grab([f"{SRC}/{code}_k{k}_h{h}_ANFIS-MV_s{s}.npz" for s in range(3)], "ANFIS-GA-MV", False)
            F["ANFIS-GA-MV*"] = grab([f"{A}/{code}_k{k}_h{h}_ANFIS-GA-MV_s{s}.npz" for s in range(3)], "pred", False)
            F["Ridge*"] = grab([f"{A}/{code}_k{k}_h{h}_Ridge.npz"], "pred", False)
            mp = np.mean((per - y) ** 2)
            for m, f in F.items(): rows.append(dict(code=code, k=k, h=h, Model=m, SS=1 - np.mean((f - y) ** 2) / mp))
            store[(code, k, h)] = (idx, y, F)
D = pd.DataFrame(rows); pd.set_option("display.width", 220)
order = ["Clim-Acc", "Ridge", "Ridge*", "ANFIS-GA-MV", "ANFIS-GA-MV*", "iTransformer", "iTransformer*", "TimeXer", "TimeXer*"]
print("PERIOD", lo, hi, "(* = Clim-Acc-anchored; 3 seeds)")
print(D.groupby("Model").SS.mean()[order].round(3).to_string())
print(D.groupby(["h", "Model"]).SS.mean().unstack()[order].round(3).to_string())
print(D.groupby(["code", "Model"]).SS.mean().unstack()[order].round(3).to_string())
# bootstrap diffs
rng = np.random.default_rng(0); t0 = (lo - 1950) * 12
pairs = [("TimeXer*", "TimeXer"), ("TimeXer*", "Clim-Acc"), ("iTransformer*", "Clim-Acc"), ("ANFIS-GA-MV*", "Clim-Acc"), ("Ridge*", "Clim-Acc"), ("ANFIS-GA-MV*", "Ridge*"), ("TimeXer*", "iTransformer*")]
res = {p: [] for p in pairs}; mods = sorted({m for p in pairs for m in p})
for b in range(1001):
    w = np.ones(120) if b == 0 else np.bincount((rng.integers(0, 109, 10)[:, None] + np.arange(12)).ravel(), minlength=120).astype(float)
    ss = {m: [] for m in mods}
    for key, (idx, y, F) in store.items():
        ww = w[idx - t0]; mpp = np.sum(ww * (F["Persistence"] - y) ** 2)
        for m in mods: ss[m].append(1 - np.sum(ww * (F[m] - y) ** 2) / mpp)
    for a, c in pairs: res[(a, c)].append(np.mean(ss[a]) - np.mean(ss[c]))
for p, v in res.items():
    v = np.array(v); print(p, round(v[0], 3), np.round(np.percentile(v[1:], [2.5, 97.5]), 3))
from scipy.stats import wilcoxon
g = D.pivot_table(index=["code", "k", "h"], columns="Model", values="SS")
for a, c in pairs: print("wilcoxon", a, c, (g[a] > g[c]).sum(), "/63", round(wilcoxon(g[a], g[c]).pvalue, 4))
D.to_csv(f"results_rev/anchor_{'p2' if P2 else 'p1'}.csv", index=False)
