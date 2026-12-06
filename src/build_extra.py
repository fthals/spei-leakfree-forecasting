"""Rebuild cached tables for ablation, rules and the second test period."""
import os, sys
import pandas as pd
import analysis_extra as X
from analysis import friedman

ROOT = os.path.dirname(os.path.abspath(__file__))
if __name__ == "__main__":
    chk = len(sys.argv) > 1
    _, task, tests = X.ablation()
    imp, rr = X.rules()
    p2 = X.period2()
    _, pw2 = friedman(p2, "RMSE", X.P2_MODELS)
    if chk:   # compare 6-station subset against cached files
        o = pd.read_pickle(f"{ROOT}/results_p2/wilcoxon_p2.pkl")
        _, pw6 = friedman(p2[p2.Station != "Tekirdag"], "RMSE", X.P2_MODELS)
        print(o.round(5).head(4).to_string()); print(pw6.round(5).head(4).to_string())
        print(len(pd.read_pickle(f"{ROOT}/results_p2/metrics_p2.pkl")), len(p2[p2.Station != "Tekirdag"]))
        sys.exit()
    task.to_pickle(f"{ROOT}/results_abl/task.pkl"); tests.to_pickle(f"{ROOT}/results_abl/tests.pkl")
    imp.to_pickle(f"{ROOT}/results_rules/imp.pkl"); rr.to_pickle(f"{ROOT}/results_rules/rules.pkl")
    p2.to_pickle(f"{ROOT}/results_p2/metrics_p2.pkl"); pw2.to_pickle(f"{ROOT}/results_p2/wilcoxon_p2.pkl")
    print(task.shape, imp.shape, p2.shape)
