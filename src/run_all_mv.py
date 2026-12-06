"""Multivariate deep + ANFIS-MV runs for all stations."""
import os, sys, itertools
os.environ["OMP_NUM_THREADS"] = "1"
import run_mv
from dataset import STATIONS
CODES = list(STATIONS.Station)
DEEP = ["LSTM-MV", "iTransformer", "PatchTST", "TimeXer"]
if __name__ == "__main__":
    from multiprocessing import Pool
    for d in ("tune", "preds"):
        os.makedirs(f"{run_mv.OUT}/{d}", exist_ok=True)
    stages = [("tune", run_mv.tune_unit, list(itertools.product(CODES, run_mv.SCALES, DEEP))),
              ("deep", run_mv.deep_unit, [(c, k, m, s) for s in run_mv.SEEDS for c in CODES for k in run_mv.SCALES for m in DEEP]),
              ("anfis", run_mv.anfis_unit, [(c, k, h, s) for s in run_mv.SEEDS for c in CODES for k in run_mv.SCALES for h in run_mv.LEADS])]
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 2) as pool:
        for stage, fn, units in stages:
            for i, f in enumerate(pool.imap_unordered(fn, units), 1):
                if i % 50 == 0 or i == len(units):
                    print(f"{stage} {i}/{len(units)}", flush=True)
    print("ALL DONE", flush=True)
