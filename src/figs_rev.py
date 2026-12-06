"""Revised Figures 6, 8 and 14: larger fonts, seed-ensemble forecasts, Clim-Acc benchmark included."""
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import rev_load as R
from figs_common import INK, MUTED, GRID, AXIS, ORDER_ST, ST_NAME, clean
from dataset import leakfree_spei, TRAIN_END
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12, "axes.titlesize": 13, "axes.labelsize": 12,
                     "xtick.labelsize": 11, "ytick.labelsize": 11, "legend.fontsize": 11})
import os
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "figures"); os.makedirs(OUT, exist_ok=True)
COL = {"Observed": INK, "Persistence": "#8a8f98", "Clim-Acc": "#9b59b6", "TimeXer": "#2a78d6", "ANFIS-GA-MV": "#eb6834"}
rec = R.load()


def skill(d, m):
    te = R.year_of(d["tgt"]) >= 2015; y = d["y"][te]
    return 1 - np.mean((R.ens(d, m)[te] - y) ** 2) / np.mean((d["Persistence"][te] - y) ** 2)


def fig_heatmap():
    models = ["Clim-Acc", "Ridge", "LSTM", "ANFIS-BP", "ANFIS-HB", "ANFIS-SA", "ANFIS-GA", "ANFIS-PSO",
              "LSTM-MV", "PatchTST", "ANFIS-HB-MV", "ANFIS-GA-MV", "iTransformer", "TimeXer"]
    groups = [ORDER_ST[:4], ORDER_ST[4:]]
    fig, axes = plt.subplots(2, 1, figsize=(15, 11.5), gridspec_kw=dict(hspace=0.32))
    lim = 0.6
    for ax, codes in zip(axes, groups):
        cols = [(c, k, h) for c in codes for k in (3, 6, 12) for h in (1, 3, 6)]
        M = np.array([[skill(rec[key], m) for key in cols] for m in models])
        im = ax.imshow(np.clip(M, -lim, lim), cmap="RdBu", vmin=-lim, vmax=lim, aspect="auto", interpolation="nearest")
        ax.set_yticks(range(len(models))); ax.set_yticklabels(models)
        for i, mname in enumerate(models):
            if mname in ("Clim-Acc", "Ridge"):
                ax.get_yticklabels()[i].set_style("italic")
        ax.set_xticks(range(len(cols))); ax.set_xticklabels([str(h) for _, _, h in cols], fontsize=10)
        for j in range(0, len(cols), 9):
            ax.axvline(j - 0.5, color="white", lw=3)
            ax.text(j + 4, -1.75, ST_NAME[cols[j][0]], ha="center", fontsize=13, fontweight="bold", color=INK)
        for j in range(0, len(cols), 3):
            ax.text(j + 1, -0.62, f"SPEI-{cols[j][1]}", ha="center", va="bottom", fontsize=10, color=MUTED)
            if j % 9:
                ax.axvline(j - 0.5, color="white", lw=1)
        ax.axhline(1.5, color="white", lw=3)
        ax.set_ylim(len(models) - 0.5, -2.3)
        ax.set_xlabel("lead time (months)")
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.tick_params(length=0)
    cb = fig.colorbar(im, ax=axes, fraction=0.02, pad=0.01)
    cb.set_label("skill against persistence (clipped at ±0.6)")
    fig.savefig(f"{OUT}/fig06_heatmap.png", dpi=300, bbox_inches="tight"); plt.close(fig)


def fig_series(k=6, h=3):
    show = ["Persistence", "Clim-Acc", "TimeXer", "ANFIS-GA-MV"]
    fig, axes = plt.subplots(len(ORDER_ST), 1, figsize=(13, 2.3 * len(ORDER_ST)), sharex=True)
    for ax, code in zip(axes, ORDER_ST):
        d = rec[(code, k, h)]; te = R.year_of(d["tgt"]) >= 2015; x = 1950 + d["tgt"][te] / 12; y = d["y"][te]
        ax.axhspan(-10, -1, color="#fbe9e2", lw=0, zorder=0)
        ax.plot(x, y, color=INK, lw=2.2, label="Observed", zorder=4)
        rm = {}
        for m in show:
            f = R.ens(d, m)[te]; rm[m] = np.sqrt(np.mean((f - y) ** 2))
            ax.plot(x, f, color=COL[m], lw=1.3 if m in ("Persistence", "Clim-Acc") else 1.7, label=m,
                    ls="--" if m == "Clim-Acc" else "-")
        ax.text(1.008, 0.5, "\n".join(f"{m}: {rm[m]:.2f}" for m in show), transform=ax.transAxes, fontsize=10.5, va="center", color=MUTED)
        ax.set_ylim(min(-3.2, np.floor(y.min() - 0.3)), 3)
        ax.text(2015.05, 2.15, ST_NAME[code], fontsize=13, fontweight="bold", color=INK)
        clean(ax)
    hh, ll = axes[0].get_legend_handles_labels()
    fig.legend(hh, ll, frameon=False, ncol=5, loc="upper center", bbox_to_anchor=(0.45, 1.0))
    axes[0].text(1.008, 1.15, "RMSE", transform=axes[0].transAxes, fontsize=11, color=MUTED)
    axes[-1].set_xlabel("Target month"); axes[3].set_ylabel(f"SPEI-{k}")
    fig.tight_layout(rect=(0, 0, 0.86, 0.975), h_pad=0.5)
    fig.savefig(f"{OUT}/fig08_series.png", dpi=300); plt.close(fig)


def fig_ns(codes=(17056, 17270, 17300), k=12, h=3):
    show = ["Persistence", "Clim-Acc", "TimeXer", "ANFIS-GA-MV"]
    fig, axes = plt.subplots(len(codes), 1, figsize=(13, 3.8 * len(codes)), sharex=True)
    for ax, code in zip(axes, codes):
        d = rec[(code, k, h)]; te = R.year_of(d["tgt"]) >= 2015; x = 1950 + d["tgt"][te] / 12; y = d["y"][te]
        dd, z = leakfree_spei(code, k); tmin = np.nanmin(z[(dd.Year <= TRAIN_END).values])
        lo = min(-3.3, np.floor(y.min() - 0.4))
        ax.axhspan(lo, tmin, color="#fbe0d8", lw=0, zorder=0); ax.axhline(tmin, color="#c0392b", lw=1, ls=":")
        ax.axhline(-1, color=MUTED, lw=1, ls="--")
        ax.plot(x, y, color=INK, lw=2.4, label="Observed", zorder=4)
        for m in show:
            ax.plot(x, R.ens(d, m)[te], color=COL[m], lw=1.4 if m in ("Persistence", "Clim-Acc") else 1.9, label=m,
                    ls="--" if m == "Clim-Acc" else "-")
        ax.set_ylim(lo, 2.7); ax.set_ylabel(f"SPEI-{k}")
        ax.set_title(f"{ST_NAME[code]}, SPEI-{k}, {h}-month lead", loc="left", fontweight="bold")
        ax.text(2015.05, -1 + 0.1, "drought threshold (−1)", fontsize=10.5, color=MUTED, bbox=dict(fc="white", ec="none", pad=0.5, alpha=0.85))
        ax.text(2015.05, lo + 0.12, "below training-period minimum (" + f"{tmin:.1f}".replace("-", "−") + ")", fontsize=10.5,
                color="#c0392b", bbox=dict(fc="#fbe0d8", ec="none", pad=0.5))
        clean(ax)
    axes[0].legend(frameon=False, ncol=5, loc="upper right", bbox_to_anchor=(1.0, 1.28))
    axes[-1].set_xlabel("Target month")
    fig.tight_layout(h_pad=1.2)
    fig.savefig(f"{OUT}/fig14_nonstationary.png", dpi=300); plt.close(fig)


if __name__ == "__main__":
    fig_heatmap(); fig_series(); fig_ns()
