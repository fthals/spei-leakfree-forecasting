"""TimeXer: same validation grid as the other deep models, then 10 seeds (Experiment C protocol)."""
import os, sys, itertools
os.environ["OMP_NUM_THREADS"] = "1"
import torch
torch.set_num_threads(1)
from run_mv import tune_unit, deep_unit, SEEDS, SCALES
from dataset import STATIONS

if __name__ == "__main__":
    from multiprocessing import Pool
    nproc = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    codes = list(STATIONS.Station)
    with Pool(nproc) as pool:
        units = list(itertools.product(codes, SCALES, ["TimeXer"]))
        for i, f in enumerate(pool.imap_unordered(tune_unit, units), 1):
            print(f"tune {i}/{len(units)} {os.path.basename(f)}", flush=True)
        units = [(c, k, "TimeXer", s) for s in SEEDS for c in codes for k in SCALES]
        for i, f in enumerate(pool.imap_unordered(deep_unit, units), 1):
            print(f"deep {i}/{len(units)} {os.path.basename(f)}", flush=True)
    print("ALL DONE", flush=True)
