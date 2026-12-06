import pandas as pd, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12})
o = pd.read_csv("results_rev/period2.csv", index_col=0).drop("Persistence")
fig, ax = plt.subplots(figsize=(13, 4.8)); x = np.arange(len(o))
ax.bar(x - 0.2, o.SS1, 0.4, color="#c0392b", label="test 2015–2024 (10 seeds)")
ax.bar(x + 0.2, o.SS2, 0.4, color="#2980b9", label="test 2005–2014 (5 seeds)")
ax.set_xticks(x); ax.set_xticklabels(o.index, rotation=25, ha="right"); ax.axhline(0, color="#555", lw=0.8)
ax.set_ylabel("skill against persistence"); ax.legend(frameon=False); ax.spines[["top", "right"]].set_visible(False)
for i, m in enumerate(o.index):
    if m in ("Clim-Acc", "Ridge"): ax.get_xticklabels()[i].set_style("italic")
fig.tight_layout(); import os
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "figures"); os.makedirs(OUT, exist_ok=True)
fig.savefig(os.path.join(OUT, "fig12_period2.png"), dpi=300)
