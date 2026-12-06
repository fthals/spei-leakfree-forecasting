import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from figs_common import INK, MUTED, MODEL_COL
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
import os
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "figures"); os.makedirs(OUT, exist_ok=True)
DISP = lambda m: "Multi-model mean" if m == "Ensemble" else m
COL = dict(MODEL_COL); COL.update({"Clim-Acc": "#9b59b6", "Ridge": "#a0522d", "Ensemble": "#34495e"})

def cd_plot():
    o = pd.read_csv("results_rev/overall.csv", index_col=0); r = o.rank_all.sort_values(); cd = 2.906
    n = len(r); lo, hi = 1, 14
    fig, ax = plt.subplots(figsize=(12, 5.2)); ax.set_xlim(lo - 0.3, hi + 0.3); ax.set_ylim(0, 1); ax.axis("off")
    y0 = 0.88; ax.plot([lo, hi], [y0, y0], color=INK, lw=1)
    for v in range(lo, hi + 1):
        ax.plot([v, v], [y0, y0 + 0.02], color=INK, lw=1); ax.text(v, y0 + 0.035, str(v), ha="center", fontsize=10)
    ax.plot([lo, lo + cd], [0.98, 0.98], color=INK, lw=2); ax.text(lo + cd / 2, 0.995, f"CD = {cd:.2f}", ha="center", va="bottom", fontsize=10)
    half = (n + 1) // 2
    for i, (m, v) in enumerate(r.items()):
        if i < half:
            yy = 0.78 - i * 0.085; xe = lo - 0.2; ha = "right"
        else:
            yy = 0.78 - (n - 1 - i) * 0.085; xe = hi + 0.2; ha = "left"
        c = COL.get(m, MUTED)
        ax.plot([v, v, xe], [y0, yy, yy], color=c, lw=1.2)
        ax.text(xe + (-0.05 if ha == "right" else 0.05), yy, f"{DISP(m)} ({v:.2f})", ha=ha, va="center", fontsize=10.5, color=c,
                fontstyle="italic" if m in ("Clim-Acc", "Ridge", "Persistence") else "normal",
                fontweight="bold" if m in ("TimeXer", "Clim-Acc") else None)
    # cliques
    vals = r.values; cl = []
    for i in range(n):
        j = max(k for k in range(n) if vals[k] - vals[i] < cd)
        if j > i and not any(a <= i and j <= b for a, b in cl): cl.append((i, j))
    for q, (a, b) in enumerate(cl):
        yy = y0 - 0.045 - q * 0.03; ax.plot([vals[a] - 0.05, vals[b] + 0.05], [yy, yy], color=INK, lw=3, solid_capstyle="round")
    fig.savefig(f"{OUT}/fig05_cd.png", dpi=300, bbox_inches="tight"); plt.close(fig)

def events_fig():
    s = pd.read_csv("results_rev/events_summary.csv", index_col=0); c = pd.read_csv("results_rev/csi_default.csv", index_col=0)
    L = pd.read_csv("results_rev/events_lead.csv")
    M = ["Persistence", "Clim-Acc", "Ridge", "LSTM", "ANFIS-GA", "LSTM-MV", "PatchTST", "ANFIS-GA-MV", "iTransformer", "TimeXer", "Ensemble"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 5), gridspec_kw=dict(width_ratios=[1.1, 1]))
    x = np.arange(len(M))
    a1.bar(x - 0.2, c.loc[M, "CSI_default"], 0.4, color="#bdc3c7", label="threshold −1")
    a1.bar(x + 0.2, s.loc[M, "CSI"], 0.4, color=[COL.get(m, MUTED) for m in M], label="calibrated threshold")
    a1.set_xticks(x); a1.set_xticklabels([DISP(m) for m in M], rotation=40, ha="right"); a1.set_ylabel("CSI, drought months"); a1.set_ylim(0.3, 0.62)
    a1.legend(frameon=False, loc="upper left"); a1.spines[["top", "right"]].set_visible(False)
    for m in ["Persistence", "Clim-Acc", "Ridge", "ANFIS-GA-MV", "iTransformer", "TimeXer"]:
        g = L[L.Model == m].sort_values("Lead"); c_ = COL.get(m, MUTED)
        a2.errorbar(g.Lead + {"Persistence": -0.25, "Clim-Acc": -0.15, "Ridge": -0.05, "ANFIS-GA-MV": 0.05, "iTransformer": 0.15, "TimeXer": 0.25}[m],
                    g.on_POD, yerr=[g.on_POD - g.lo, g.hi - g.on_POD], marker="o", color=c_, label=m, capsize=3, lw=1.6,
                    ls="--" if m in ("Persistence", "Clim-Acc", "Ridge") else "-")
    a2.set_xticks([1, 3, 6]); a2.set_xlabel("lead (months)"); a2.set_ylabel("share of 151 onsets detected (±2 months)")
    a2.set_ylim(0, 1); a2.legend(frameon=False, fontsize=10); a2.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig13_events.png", dpi=300); plt.close(fig)

cd_plot(); events_fig()
