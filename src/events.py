"""Drought-event and non-stationarity analyses on the saved forecasts (seed-mean predictions).

Models: Persistence, LSTM, ANFIS-GA (Exp. B, univariate), LSTM-MV, PatchTST, iTransformer, TimeXer,
ANFIS-GA-MV (Exp. C, multivariate). Rows are indexed by target month; validation = targets in
2005-2014, test = targets in 2015-2024 (identical for all models).

1) Threshold calibration: drought = SPEI <= -1. For each model/task the forecast threshold tau is chosen on
   the VALIDATION period to maximise CSI (grid -1.6 .. -0.4), then applied to the test period.
2) Event analysis (run theory): an observed drought event is a run of >= 2 consecutive months with
   SPEI-k <= -1 in the test period. Onset = first month of the run; termination = first month after it.
   Onset hit: forecast for the onset month <= tau. Termination hit: forecast for the termination month > tau.
3) Non-stationarity: test errors for months whose observed SPEI lies outside the training range, and
   error/bias in severe drought months (observed <= -1.5).
"""
import glob, os, re
import numpy as np
import pandas as pd
from analysis import NAMES

ROOT = os.path.dirname(os.path.abspath(__file__))
MODELS = ["Persistence", "LSTM", "ANFIS-GA", "LSTM-MV", "PatchTST", "iTransformer", "TimeXer", "ANFIS-GA-MV"]
GRID = np.round(np.arange(-1.6, -0.39, 0.05), 2)


def year_of(idx):
    return 1950 + idx // 12


def collect():
    """{(code,k,h): {"t": target index array, "y":..., model: seed-mean forecast}} over val+test targets."""
    rec = {}
    def put(key, tgt, y, model, pred):
        r = rec.setdefault(key, {"obs": {}, "pred": {}})
        for i, v, p in zip(tgt, y, pred):
            if 2005 <= year_of(i) <= 2024 and np.isfinite(v):
                r["obs"][int(i)] = float(v)
                r["pred"].setdefault(model, {}).setdefault(int(i), []).append(float(p))
    for f in glob.glob(f"{ROOT}/results_delta/preds/*.npz"):
        code, k, h, s = map(int, re.findall(r"(\d+)_k(\d+)_h(\d+)_s(\d+)", f)[0])
        z = np.load(f); tgt = z["t"] + h
        if s == 0:
            put((code, k, h), tgt, z["y"], "Persistence", z["persist"])
        for m, p in zip(z["models"], z["P"]):
            if str(m) in ("LSTM", "ANFIS-GA"):
                put((code, k, h), tgt, z["y"], str(m), p)
    for f in glob.glob(f"{ROOT}/results_mv/preds/*_k*_s*.npz"):
        b = os.path.basename(f)
        m1 = re.match(r"(\d+)_k(\d+)_(LSTM-MV|iTransformer|TimeXer|PatchTST)_s(\d+)\.npz", b)
        m2 = re.match(r"(\d+)_k(\d+)_h(\d+)_ANFIS-MV_s(\d+)\.npz", b)
        z = np.load(f)
        if m1:
            code, k, name = int(m1[1]), int(m1[2]), m1[3]
            for h in (1, 3, 6):
                put((code, k, h), z["t"] + h, z["level"][:, h - 1], name, z["pred"][:, h - 1])
        elif m2:
            code, k, h = int(m2[1]), int(m2[2]), int(m2[3])
            put((code, k, h), z["t"] + h, z["level"], "ANFIS-GA-MV", z["ANFIS-GA-MV"])
    out = {}
    for key, r in rec.items():
        idx = np.array(sorted(r["obs"]))
        d = {"t": idx, "y": np.array([r["obs"][i] for i in idx])}
        for m in MODELS:
            d[m] = np.array([np.mean(r["pred"][m][i]) for i in idx])
        out[key] = d
    return out


def scores(obs_d, pred_d):
    tp = np.sum(obs_d & pred_d); fn = np.sum(obs_d & ~pred_d); fp = np.sum(~obs_d & pred_d)
    return tp, fn, fp


def events(y, idx):
    """Runs of >= 2 consecutive months with y <= -1; returns (onset_idx, termination_idx or None)."""
    d = y <= -1
    ev, i = [], 0
    while i < len(y):
        if d[i]:
            j = i
            while j + 1 < len(y) and d[j + 1] and idx[j + 1] == idx[j] + 1:
                j += 1
            if j - i + 1 >= 2:
                ev.append((i, j + 1 if j + 1 < len(y) else None))
            i = j + 1
        else:
            i += 1
    return ev


def run():
    data = collect()
    cat, ev_rows, ns_rows = [], [], []
    for (code, k, h), d in sorted(data.items()):
        yr = year_of(d["t"]); va = yr <= 2014; te = yr >= 2015
        y = d["y"]
        # training range of observed SPEI-k (targets <= 2004) from the univariate files
        z = np.load(glob.glob(f"{ROOT}/results_delta/preds/{code}_k{k}_h{h}_s0.npz")[0])
        ytr = z["y"][z["split"] == "train"]
        out_rng = (y < ytr.min()) | (y > ytr.max())
        test_ev = events(y[te], d["t"][te])
        for m in MODELS:
            p = d[m]
            # 1) calibrated threshold
            csi_v = []
            for tau in GRID:
                tp, fn, fp = scores(y[va] <= -1, p[va] <= tau)
                csi_v.append(tp / (tp + fn + fp) if tp + fn + fp else 0)
            tau = float(GRID[int(np.argmax(csi_v))])
            for name, th in (("default", -1.0), ("calibrated", tau)):
                tp, fn, fp = scores(y[te] <= -1, p[te] <= th)
                cat.append(dict(Station=NAMES[code], Scale=f"SPEI-{k}", Lead=h, Model=m, Threshold=name, tau=th,
                                TP=int(tp), FN=int(fn), FP=int(fp)))
            # 2) events
            pt = p[te]
            for on, term in test_ev:
                ev_rows.append(dict(Station=NAMES[code], Scale=f"SPEI-{k}", Lead=h, Model=m, tau=tau,
                                    onset_hit=bool(pt[on] <= tau), onset_hit_default=bool(pt[on] <= -1),
                                    term_hit=None if term is None else bool(pt[term] > tau)))
            # 3) non-stationarity
            e = p[te] - y[te]
            sev = y[te] <= -1.5
            ns_rows.append(dict(Station=NAMES[code], Scale=f"SPEI-{k}", Lead=h, Model=m,
                                n_out=int(out_rng[te].sum()),
                                SSE_in=float(np.sum(e[~out_rng[te]] ** 2)), N_in=int((~out_rng[te]).sum()),
                                SSE_out=float(np.sum(e[out_rng[te]] ** 2)),
                                n_severe=int(sev.sum()), SSE_severe=float(np.sum(e[sev] ** 2)),
                                bias_severe=float(e[sev].mean()) if sev.any() else np.nan))
    return pd.DataFrame(cat), pd.DataFrame(ev_rows), pd.DataFrame(ns_rows), data


def summarise(cat, ev, ns):
    c = cat.groupby(["Model", "Threshold"])[["TP", "FN", "FP"]].sum()
    c["POD"] = c.TP / (c.TP + c.FN); c["FAR"] = c.FP / (c.TP + c.FP); c["CSI"] = c.TP / (c.TP + c.FN + c.FP)
    c = c.reset_index()
    e = ev.groupby(["Model", "Lead"]).agg(n_onsets=("onset_hit", "size"), onset_POD=("onset_hit", "mean"),
                                          onset_POD_default=("onset_hit_default", "mean"),
                                          term_POD=("term_hit", lambda s: s.dropna().astype(float).mean())).reset_index()
    n = ns.groupby("Model").agg(n_out=("n_out", "sum"), SSE_in=("SSE_in", "sum"), N_in=("N_in", "sum"),
                                SSE_out=("SSE_out", "sum"), n_severe=("n_severe", "sum"), SSE_severe=("SSE_severe", "sum"))
    n["RMSE_in_range"] = np.sqrt(n.SSE_in / n.N_in); n["RMSE_out_of_range"] = np.sqrt(n.SSE_out / n.n_out)
    n["RMSE_severe"] = np.sqrt(n.SSE_severe / n.n_severe)
    b = ns.dropna(subset=["bias_severe"]).assign(w=lambda x: x.bias_severe * x.n_severe).groupby("Model")
    n["bias_severe"] = b.w.sum() / b.n_severe.sum()
    n = n.reset_index()[["Model", "N_in", "RMSE_in_range", "n_out", "RMSE_out_of_range", "n_severe", "RMSE_severe", "bias_severe"]]
    order = {m: i for i, m in enumerate(MODELS)}
    for df in (c, e, n):
        df.sort_values("Model", key=lambda s: s.map(order), inplace=True, kind="stable")
    return c, e, n


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    cat, ev, ns, _ = run()
    os.makedirs(f"{ROOT}/results_events", exist_ok=True)
    cat.to_pickle(f"{ROOT}/results_events/cat.pkl"); ev.to_pickle(f"{ROOT}/results_events/ev.pkl"); ns.to_pickle(f"{ROOT}/results_events/ns.pkl")
    c, e, n = summarise(cat, ev, ns)
    print(c.round(3).to_string()); print(e.round(3).to_string()); print(n.round(3).to_string())
