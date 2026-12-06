"""Quick end-to-end check on synthetic data (a few minutes on a laptop CPU).

    python3 tools/make_synthetic_data.py
    SPEI_DATA=data_synthetic python3 tools/smoke_test.py

Exercises the leakage-free SPEI, the univariate and multivariate datasets, Clim-Acc and ridge
regression, one ANFIS-GA fit and short TimeXer / iTransformer / PatchTST / LSTM-MV fits.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))
os.environ.setdefault("SPEI_DATA", os.path.join(os.path.dirname(HERE), "data_synthetic"))
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np  # noqa: E402

from dataset import STATIONS, leakfree_spei, make_task  # noqa: E402
from mv_dataset import make_mv_task, anfis_inputs  # noqa: E402
import extra_baselines  # noqa: E402
from deep_models import fit_predict  # noqa: E402
from anfis import initial_fis, bounds, train_ga  # noqa: E402

code = int(STATIONS.Station.iloc[0])
d, z = leakfree_spei(code, 6)
print("SPEI-6:", np.nanmin(z).round(2), np.nanmax(z).round(2), "n =", np.isfinite(z).sum())

task = make_mv_task(code, 6, 12)
print("multivariate task:", task["X"].shape, "train/val samples:", task["train"].sum(), task["val"].sum())

fc = extra_baselines.clim_acc(code, 6)
print("Clim-Acc forecast at t=700, h=3:", round(fc(700, 3), 3))

for name in ("TimeXer", "iTransformer", "PatchTST", "LSTM-MV"):
    pred, val_mse, _ = fit_predict(name, task, seed=0, d_model=32, e_layers=1, max_epochs=2)
    print(f"{name}: predictions {pred.shape}, validation MSE {val_mse:.3f}")

X = anfis_inputs(task)
y = np.nan_to_num(task["Y"][:, 0])
tr = task["train"]
fis, p0 = initial_fis(X[tr], y[tr], 2, seed=0)
lo, hi = bounds(fis, X[tr], p0)
p, _ = train_ga(fis, X[tr], y[tr], p0, lo, hi, 2000, 0)
print("ANFIS-GA (2 rules, 2000 evaluations): parameters", len(p))
print("smoke test finished")
