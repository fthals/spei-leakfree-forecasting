"""Sensitivity runs: leading models + simple benchmarks on an alternative SPEI definition.
Run from a copy of the code folder whose dataset/mv_dataset use the alternative SPEI
(HOT: Thornthwaite with the T>=26.5 C formula; SPEI_CLIP=0: no truncation). 3 seeds, main-experiment configs."""
import os, sys, itertools
os.environ["OMP_NUM_THREADS"] = "1"
import run_mv, extra_baselines
from dataset import STATIONS
if __name__ == "__main__":
    os.makedirs(f"{run_mv.OUT}/preds", exist_ok=True); os.makedirs(extra_baselines.OUT, exist_ok=True)
    codes = list(STATIONS.Station)
    for u in itertools.product(codes, [3, 6, 12], [1, 3, 6]):
        extra_baselines.unit(u)
    units = [(c, k, m, s) for s in range(3) for c in codes for k in (3, 6, 12) for m in ("TimeXer", "iTransformer")]
    from multiprocessing import Pool
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 2) as pool:
        for i, f in enumerate(pool.imap_unordered(run_mv.deep_unit, units), 1):
            print(f"{i}/{len(units)} {os.path.basename(f)}", flush=True)
