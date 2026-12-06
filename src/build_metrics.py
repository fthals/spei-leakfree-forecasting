"""Rebuild results_mv/metrics_C, metrics_drought, dm_C and dm_drought from all saved predictions."""
import os, sys
import pandas as pd
import analysis_mv as A
from analysis import friedman

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = sys.argv[1] if len(sys.argv) > 1 else f"{ROOT}/results_mv"
if __name__ == "__main__":
    df, rec = A.load_c()
    dm = A.dm_c(rec, refs=("Persistence", "LSTM", "ANFIS-GA", "iTransformer", "TimeXer"))
    df.to_pickle(f"{OUT}/metrics_C.pkl"); dm.to_pickle(f"{OUT}/dm_C.pkl")
    md = df[df.Model.isin(A.DROUGHT_SET)].reset_index(drop=True)
    dd = dm[dm.Model.isin(A.DROUGHT_SET) & dm.vs.isin(["Persistence", "LSTM", "ANFIS-GA", "iTransformer"])].reset_index(drop=True)
    md.to_pickle(f"{OUT}/metrics_drought.pkl"); dd.to_pickle(f"{OUT}/dm_drought.pkl")
    friedman(md, "RMSE", A.DROUGHT_SET)[1].to_pickle(f"{OUT}/wilcoxon_drought.pkl")
    friedman(df, "RMSE", [m for m in A.ORDER_C if m in set(df.Model)])[1].to_pickle(f"{OUT}/wilcoxon_C.pkl")
    print(md.shape, dd.shape, sorted(md.Code.unique()))
