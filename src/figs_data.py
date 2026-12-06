"""Figures on the data: P-PET climatology, SPEI-12 series with periods, leakage effect."""
import os
import numpy as np
import pandas as pd
from figs_common import *
from dataset import load_station, STATIONS
from spei import spei, thornthwaite

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "figures")
os.makedirs(OUT, exist_ok=True)
LAT = STATIONS.set_index("Station").Latitude


def fig_climate():
    fig, axes = plt.subplots(2, 4, figsize=(14, 5.6), sharex=True)
    axes.flat[-1].axis("off")
    mo = np.arange(1, 13)
    for ax, code in zip(axes.flat, ORDER_ST):
        d = load_station(code)
        ref = (d.Year <= 2004).values
        pet = thornthwaite(d["T"], d.Month, LAT[code], ref, hot_formula=False)
        P = d.groupby("Month").P.mean().reindex(mo).values
        E = pd.Series(pet).groupby(d.Month.values).mean().reindex(mo).values
        ax.bar(mo - 0.2, P, 0.38, color="#2a78d6", label="Precipitation P")
        ax.bar(mo + 0.2, E, 0.38, color="#eb6834", label="PET (Thornthwaite)")
        ann_p, ann_e = P.sum(), E.sum()
        ax.set_title(f"{ST_NAME[code]}  ·  P {ann_p:.0f} mm, PET {ann_e:.0f} mm per year", loc="left", fontsize=9.5)
        ax.set_xticks(mo); ax.set_xticklabels("JFMAMJJASOND")
        clean(ax)
    for ax in axes[:, 0]:  # noqa
        ax.set_ylabel("mm per month")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(f"{OUT}/F01_climate_P_PET.png", dpi=300); plt.close(fig)


def fig_spei12():
    fig, axes = plt.subplots(len(ORDER_ST), 1, figsize=(10, 1.6 * len(ORDER_ST)), sharex=True)
    for ax, code in zip(axes, ORDER_ST):
        d = load_station(code)
        ref = (d.Year <= 2004).values
        z = spei(d.P, d["T"], d.Month, LAT[code], 12, ref_mask=ref, hot_formula=False)
        x = d.Year.values + (d.Month.values - 0.5) / 12
        for (a, b), key in (((1950, 2005), "train"), ((2005, 2015), "val"), ((2015, 2025), "test")):
            ax.axvspan(a, b, color=PERIOD_FILL[key], zorder=0, lw=0)
        ax.fill_between(x, z, 0, where=z < 0, color="#c0392b", alpha=0.55, lw=0, interpolate=True)
        ax.fill_between(x, z, 0, where=z >= 0, color="#2a78d6", alpha=0.45, lw=0, interpolate=True)
        tmin = np.nanmin(z[ref])
        ax.axhline(tmin, color=INK, lw=0.7, ls=":")
        ax.axhline(0, color=AXIS, lw=0.6)
        ax.set_ylim(-3.3, 3.3); ax.set_yticks([-3, -2, -1, 0, 1, 2, 3])
        ax.text(1950.5, 2.3, ST_NAME[code], fontsize=9.5, color=INK, fontweight="bold")
        clean(ax, grid=None)
    axes[0].text(1977, 3.6, "training 1950–2004", ha="center", fontsize=8.5, color=MUTED)
    axes[0].text(2010, 3.6, "validation", ha="center", fontsize=8.5, color=MUTED)
    axes[0].text(2020, 3.6, "test", ha="center", fontsize=8.5, color=MUTED)
    axes[-1].set_xlabel("Year"); axes[3].set_ylabel("SPEI-12 (leakage-free)")
    axes[-1].text(2024.8, -6.5, "dotted: training-period minimum", ha="right", fontsize=7.5, color=MUTED)
    fig.tight_layout(h_pad=0.4)
    fig.savefig(f"{OUT}/F02_SPEI12_series.png", dpi=300); plt.close(fig)


def fig_leakage():
    rows = []
    for code in ORDER_ST:
        d = load_station(code); ref = (d.Year <= 2004).values; test = (d.Year >= 2015).values
        for k in (3, 6, 12):
            full = spei(d.P, d["T"], d.Month, LAT[code], k, hot_formula=False)
            lf = spei(d.P, d["T"], d.Month, LAT[code], k, ref_mask=ref, hot_formula=False)
            diff = lf - full
            rows.append(dict(code=code, k=k, mad_all=np.nanmean(np.abs(diff)), mean_test=np.nanmean(diff[test])))
    df = pd.DataFrame(rows)
    df.to_csv(f"{ROOT}/results_mv/leakage_effect.csv", index=False)
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    x = np.arange(len(ORDER_ST)); w = 0.26
    shades = {3: 0.45, 6: 0.7, 12: 1.0}
    for i, k in enumerate((3, 6, 12)):
        v = df[df.k == k].set_index("code").mean_test.reindex(ORDER_ST)
        b = ax.bar(x + (i - 1) * (w + 0.02), v, w, color="#2a78d6", alpha=shades[k], label=f"SPEI-{k}")
        for xi, vi in zip(x + (i - 1) * (w + 0.02), v):
            ax.text(xi, vi - 0.02 if vi < 0 else vi + 0.01, f"{vi:+.2f}", ha="center", va="top" if vi < 0 else "bottom", fontsize=7, color=INK)
    ax.axhline(0, color=AXIS, lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels([ST_NAME[c] for c in ORDER_ST])
    ax.set_ylabel("Mean shift in test period\n(leakage-free − full-record SPEI)")
    ax.set_ylim(-0.78, 0.02); ax.legend(frameon=False, ncol=3, loc="lower left")
    clean(ax)
    fig.tight_layout(); fig.savefig(f"{OUT}/F03_leakage_effect.png", dpi=300); plt.close(fig)
    return df


if __name__ == "__main__":
    fig_climate(); fig_spei12(); print(fig_leakage().round(3).to_string())
