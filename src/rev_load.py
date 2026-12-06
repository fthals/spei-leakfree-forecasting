"""Unified loader for the revision: every model's forecasts aligned on TARGET month for each task.
rec[(code,k,h)] = {"tgt": target-month index (months since 1950-01), "y": observed SPEI-k,
                   "Persistence": array, model: {seed: array}}  over all target months 1951-2024 available
to every model; period masks via year_of(tgt)."""
import glob, os, re
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
UNI = ["LSTM", "ANFIS-HB", "ANFIS-GA", "ANFIS-PSO", "ANFIS-SA", "ANFIS-BP"]
MVD = ["LSTM-MV", "PatchTST", "iTransformer", "TimeXer"]
MODELS13 = ["Persistence"] + UNI + MVD + ["ANFIS-HB-MV", "ANFIS-GA-MV"]
EXTRA = ["Ridge", "Clim-Acc"]


def year_of(i):
    return 1950 + np.asarray(i) // 12


def load(root=ROOT, uni=True, mv_deep=MVD, anfis_mv=True, extra=True, seeds=None):
    raw = {}

    def put(key, tgt, y, model, seed, pred):
        r = raw.setdefault(key, {"obs": {}, "per": {}, "m": {}})
        ok = np.isfinite(y) & np.isfinite(pred)
        for i, v, p in zip(tgt[ok], y[ok], pred[ok]):
            r["obs"][int(i)] = float(v)
            r["m"].setdefault(model, {}).setdefault(seed, {})[int(i)] = float(p)

    def per(key, tgt, y, p):
        r = raw.setdefault(key, {"obs": {}, "per": {}, "m": {}})
        for i, v, q in zip(tgt, y, p):
            if np.isfinite(v):
                r["per"][int(i)] = float(q)

    if uni:
        for f in glob.glob(f"{root}/results_delta/preds/*.npz"):
            code, k, h, s = map(int, re.findall(r"(\d+)_k(\d+)_h(\d+)_s(\d+)", f)[0])
            if seeds is not None and s not in seeds:
                continue
            z = np.load(f); tgt = z["t"] + h
            per((code, k, h), tgt, z["y"], z["persist"])
            for m, p in zip(z["models"], z["P"]):
                put((code, k, h), tgt, z["y"], str(m), s, p)
    for f in glob.glob(f"{root}/results_mv/preds/*_k*_s*.npz"):
        b = os.path.basename(f)
        m1 = re.match(r"(\d+)_k(\d+)_(LSTM-MV|iTransformer|TimeXer|PatchTST)_s(\d+)\.npz", b)
        m2 = re.match(r"(\d+)_k(\d+)_h(\d+)_ANFIS-MV_s(\d+)\.npz", b)
        if m1 and m1[3] in mv_deep:
            code, k, name, s = int(m1[1]), int(m1[2]), m1[3], int(m1[4])
            if seeds is not None and s not in seeds:
                continue
            z = np.load(f)
            for h in (1, 3, 6):
                per((code, k, h), z["t"] + h, z["level"][:, h - 1], z["persist"])
                put((code, k, h), z["t"] + h, z["level"][:, h - 1], name, s, z["pred"][:, h - 1])
        elif m2 and anfis_mv:
            code, k, h, s = map(int, m2.groups())
            if seeds is not None and s not in seeds:
                continue
            z = np.load(f)
            for name in ("ANFIS-HB-MV", "ANFIS-GA-MV"):
                put((code, k, h), z["t"] + h, z["level"], name, s, z[name])
    if extra:
        for f in glob.glob(f"{root}/results_extra/preds/*_EXTRA.npz"):
            code, k, h = map(int, re.findall(r"(\d+)_k(\d+)_h(\d+)", f)[0])
            z = np.load(f)
            per((code, k, h), z["t"] + h, z["level"], z["persist"])
            for name in EXTRA:
                put((code, k, h), z["t"] + h, z["level"], name, 0, z[name])
    rec = {}
    for key, r in raw.items():
        common = set(r["obs"]) & set(r["per"])
        for m, sd in r["m"].items():
            for s, d in sd.items():
                common &= set(d)
        idx = np.array(sorted(common))
        d = {"tgt": idx, "y": np.array([r["obs"][i] for i in idx]),
             "Persistence": np.array([r["per"][i] for i in idx])}
        for m, sd in r["m"].items():
            d[m] = {s: np.array([v[i] for i in idx]) for s, v in sd.items()}
        rec[key] = d
    return rec


def ens(d, m):
    """Seed-ensemble (mean of the seed forecasts) - the single forecast product used throughout."""
    return d["Persistence"] if m == "Persistence" else np.mean(list(d[m].values()), 0)


def add_multimodel(rec, members):
    for d in rec.values():
        d["Ensemble"] = {0: np.mean([ens(d, m) for m in members], 0)}
    return rec
