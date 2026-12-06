import glob, re, numpy as np, pandas as pd
import rev_load as R
rows = []
main = R.load(seeds={0, 1, 2}, uni=False, anfis_mv=False, mv_deep=["TimeXer", "iTransformer"])
mainx = R.load(uni=False, anfis_mv=False, mv_deep=[])
for (code, k, h), d in main.items():
    t_ = R.year_of(d["tgt"]) >= 2015; tg = d["tgt"][t_]; y = d["y"][t_]; per = d["Persistence"][t_]
    fz = {m: R.ens(d, m)[t_] for m in ("TimeXer", "iTransformer")}
    dx = mainx[(code, k, h)]; tx = R.year_of(dx["tgt"]) >= 2015
    assert np.array_equal(dx["tgt"][tx], tg)
    fz["Ridge"] = R.ens(dx, "Ridge")[tx]
    ex = {}
    for m in ("TimeXer", "iTransformer"):
        P = []
        for f in glob.glob(f"results_expanding/{code}_k{k}_{m}_s*.npz"):
            z = np.load(f); te = z["test_h"][:, h - 1]
            mp = dict(zip(z["t"][te] + h, z["pred"][te, h - 1])); P.append([mp[i] for i in tg])
        ex[m] = np.mean(P, 0)
    z = np.load(f"results_expanding/{code}_k{k}_Ridge.npz"); te = z["test_h"][:, h - 1]
    mp = dict(zip(z["t"][te] + h, z["pred"][te, h - 1])); ex["Ridge"] = np.array([mp[i] for i in tg])
    yr = R.year_of(tg)
    for half, sel in (("2015-2024", yr >= 0), ("2015-2019", yr <= 2019), ("2020-2024", yr >= 2020)):
        mpers = np.mean((per[sel] - y[sel]) ** 2)
        for m in fz:
            rows.append(dict(Code=code, k=k, Lead=h, Period=half, Model=m,
                             SS_frozen=1 - np.mean((fz[m][sel] - y[sel]) ** 2) / mpers,
                             SS_expanding=1 - np.mean((ex[m][sel] - y[sel]) ** 2) / mpers))
df = pd.DataFrame(rows); df.to_csv("results_rev/expanding.csv", index=False)
pd.set_option("display.width", 200)
print(df.groupby(["Period", "Model"])[["SS_frozen", "SS_expanding"]].mean().round(3))
print(df[df.Period == "2015-2024"].groupby(["k", "Model"])[["SS_frozen", "SS_expanding"]].mean().round(3))
from scipy.stats import wilcoxon
for m in ("TimeXer", "iTransformer", "Ridge"):
    s = df[(df.Period == "2015-2024") & (df.Model == m)]
    print(m, "expanding better in", int((s.SS_expanding > s.SS_frozen).sum()), "of 63; wilcoxon p", wilcoxon(s.SS_expanding, s.SS_frozen).pvalue)
