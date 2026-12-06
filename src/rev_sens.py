"""Sensitivity to the SPEI definition (Table 12 of the revised paper).
Each variant is run from its own copy of src/ (see README), e.g.
  python3 rev_sens.py main=. hot=../src_hot pe3=../src_pe3 gev=../src_gev noclip=../src_noclip
"""
import sys, os
import numpy as np, pandas as pd, rev_load as R, stats_rev as S, events_rev as E
from analysis import friedman
pd.set_option("display.width", 220)
M = ["Persistence", "Ridge", "Clim-Acc", "iTransformer", "TimeXer"]
out = {}
ROOTS = [a.split("=", 1) for a in sys.argv[1:]] or [("main", ".")]
for name, root in ROOTS:
    root = os.path.abspath(root)
    rec = R.load(root=root, seeds={0, 1, 2}, uni=False, anfis_mv=False, mv_deep=["TimeXer", "iTransformer"])
    t = S.table(rec, M); fr, pw = friedman(t, "RMSE", M)
    o = t.groupby("Model")[["RMSE", "SS"]].mean(); o["rank"] = fr["ranks"]
    o["SS_k12"] = t[t.k == 12].groupby("Model").SS.mean()
    b = S.bootstrap(rec, M, [("TimeXer", "iTransformer"), ("TimeXer", "Clim-Acc")], B=1000).set_index("Item")
    o["lo"] = b.lo; o["hi"] = b.hi
    print("==", name); print(o.round(3).to_string()); print(b.loc[["TimeXer - iTransformer", "TimeXer - Clim-Acc"]].round(3).to_string())
    st = t.groupby(["Station", "Model"]).SS.mean().unstack()[M[1:]]; print(st.round(3).to_string())
    ev, _ = E.run(rec, M); s = E.summarise(ev); print(s[["CSI", "on_POD", "on_FAR", "te_POD", "te_FAR"]].round(3).to_string())
    rows = []
    for (code, k, h), d in rec.items():
        yr = R.year_of(d["tgt"]); trn = yr <= 2004; te = yr >= 2015; y = d["y"]
        lo = y[trn].min(); sev = y[te] <= -1.5; out_ = (y < lo)[te]; ext = y[te] < -3
        for m in M:
            e = R.ens(d, m)[te] - y[te]
            rows.append(dict(Model=m, n_sev=sev.sum(), sse=np.sum(e[sev] ** 2), b=np.sum(e[sev]), n_out=out_.sum(), sso=np.sum(e[out_] ** 2),
                             n_ext=ext.sum(), sse_ext=np.sum(e[ext] ** 2), b_ext=np.sum(e[ext])))
    g = pd.DataFrame(rows).groupby("Model").sum()
    print(pd.DataFrame({"n_sev": g.n_sev, "RMSE_sev": np.sqrt(g.sse / g.n_sev), "bias_sev": g.b / g.n_sev,
                        "n_out": g.n_out, "RMSE_out": np.sqrt(g.sso / g.n_out),
                        "n_below3": g.n_ext, "RMSE_below3": np.sqrt(g.sse_ext / g.n_ext.clip(1)), "bias_below3": g.b_ext / g.n_ext.clip(1)}).round(3).to_string())
    o.to_csv(f"results_rev/sens_{name}.csv")
