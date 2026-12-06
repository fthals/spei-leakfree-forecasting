import glob, re, numpy as np, pandas as pd, rev_load as R
from scipy.stats import wilcoxon
main = R.load(seeds=set(range(5)), uni=False, mv_deep=["TimeXer"])
rows = []
for (c, k, h), d in main.items():
    te = R.year_of(d["tgt"]) >= 2015; tg = d["tgt"][te]; y = d["y"][te]; mp = np.mean((d["Persistence"][te] - y) ** 2)
    ss = lambda f: 1 - np.mean((f - y) ** 2) / mp
    for m in ("TimeXer", "ANFIS-GA-MV"):
        rows.append(dict(Code=c, k=k, Lead=h, Model=m, Set="all", SS=ss(R.ens(d, m)[te])))
    for st in ("SPEI", "CLIM"):
        P = []
        for f in glob.glob(f"results_abl/{c}_k{k}_TimeXer_{st}_s*.npz"):
            z = np.load(f); mpd = dict(zip(z["t"] + h, z["pred"][:, h - 1])); P.append([mpd[i] for i in tg])
        rows.append(dict(Code=c, k=k, Lead=h, Model="TimeXer", Set=st, SS=ss(np.mean(P, 0))))
        P = []
        for f in glob.glob(f"results_abl/{c}_k{k}_h{h}_ANFIS-GA-MV_{st}_s*.npz"):
            z = np.load(f); mpd = dict(zip(z["t"] + h, z["pred"])); P.append([mpd[i] for i in tg])
        rows.append(dict(Code=c, k=k, Lead=h, Model="ANFIS-GA-MV", Set=st, SS=ss(np.mean(P, 0))))
D = pd.DataFrame(rows); D.to_csv("results_rev/ablation.csv", index=False)
T = D.pivot_table(index=["Model", "Set"], columns="k", values="SS"); T["all"] = D.groupby(["Model", "Set"]).SS.mean(); print(T.round(3))
for m in ("TimeXer", "ANFIS-GA-MV"):
    g = D[D.Model == m].pivot_table(index=["Code", "k", "Lead"], columns="Set", values="SS")
    ps = {f"all-{b}": wilcoxon(g["all"], g[b]).pvalue for b in ("SPEI", "CLIM")}; ps["SPEI-CLIM"] = wilcoxon(g["SPEI"], g["CLIM"]).pvalue
    pv = np.array(list(ps.values())); o = np.argsort(pv); adj = np.empty(3); adj[o] = np.minimum(1, np.maximum.accumulate((3 - np.arange(3)) * pv[o]))
    print(m, dict(zip(ps, np.round(adj, 4))))
    g12 = g.xs(12, level="k"); print(m, "k12 all-SPEI", wilcoxon(g12["all"], g12["SPEI"]).pvalue)
