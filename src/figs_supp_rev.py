import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import rev_load as R, events_rev as E
from figs_common import ORDER_ST, ST_NAME, INK, MUTED, clean
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
import os
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "figures"); os.makedirs(OUT, exist_ok=True)
sl = pd.read_csv("results_rev/scale_lead_SS.csv", index_col=[0, 1])
COL = {"Clim-Acc": "#9b59b6", "Ridge": "#7f8c8d", "ANFIS-GA": "#6250d6", "LSTM": "#008300", "LSTM-MV": "#e87ba4", "PatchTST": "#eda100",
       "ANFIS-GA-MV": "#eb6834", "iTransformer": "#1baf7a", "TimeXer": "#2a78d6"}
fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), sharey=True)
for ax, k in zip(axes, (3, 6, 12)):
    for m, c in COL.items():
        ls = ":" if m in ("ANFIS-GA", "LSTM") else ("--" if m in ("Clim-Acc", "Ridge") else "-")
        ax.plot([1, 3, 6], sl.loc[k][m].values, ls=ls, marker="o", color=c, label=m, lw=1.8)
    ax.axhline(0, color=MUTED, lw=0.8); ax.set_title(f"SPEI-{k}"); ax.set_xticks([1, 3, 6]); ax.set_xlabel("lead (months)"); clean(ax)
axes[0].set_ylabel("skill against persistence")
axes[-1].legend(frameon=False, fontsize=9, loc="center left", bbox_to_anchor=(1.0, 0.5))
fig.tight_layout(); fig.savefig(f"{OUT}/figS3_scale_lead.png", dpi=250); plt.close(fig)

rec = R.load()
k, h = 6, 3
fig, axes = plt.subplots(len(ORDER_ST), 1, figsize=(12, 1.25 * len(ORDER_ST) + 0.6), sharex=True)
tot = [0, 0]
for ax, code in zip(axes, ORDER_ST):
    d = rec[(code, k, h)]; yr = R.year_of(d["tgt"]); va = (yr > 2004) & (yr <= 2014); te = yr >= 2015
    f = R.ens(d, "TimeXer"); y = d["y"]
    tau = float(E.GRID[int(np.argmax([E.csi(y[va] <= -1, f[va] <= g) for g in E.GRID]))])
    x = 1950 + d["tgt"][te] / 12
    ax.fill_between(x, 0, 1, where=y[te] <= -1, step="mid", color="#c0392b", alpha=0.35, lw=0, label="observed drought")
    ax.fill_between(x, -1, 0, where=f[te] <= tau, step="mid", color="#2a78d6", alpha=0.45, lw=0, label="TimeXer forecast drought")
    on, _ = E.obs_events(y[te], d["tgt"][te]); fon, _ = E.fc_transitions(f[te], d["tgt"][te], tau)
    fl = list(fon)
    for o in on:
        cand = [q for q in fl if abs(q - o) <= E.W]
        hit = bool(cand)
        if hit: fl.remove(min(cand, key=lambda q: (abs(q - o), q)))
        tot[0] += hit; tot[1] += 1
        ax.plot(1950 + o / 12, 1.15, marker="v", color="#27ae60" if hit else "#c0392b", ms=7, clip_on=False)
    ax.set_ylim(-1, 1.3); ax.set_yticks([]); ax.text(2015.0, 1.25, f"{ST_NAME[code]} (threshold {tau:.2f})", fontsize=10, va="bottom", fontweight="bold")
    for sp in ("top", "right", "left"): ax.spines[sp].set_visible(False)
axes[0].legend(frameon=False, ncol=2, loc="lower right", bbox_to_anchor=(1, 1.25), fontsize=9)
axes[-1].set_xlabel("target month")
fig.tight_layout(h_pad=0.9); fig.savefig(f"{OUT}/figS5_events.png", dpi=250); plt.close(fig)
print(tot)
