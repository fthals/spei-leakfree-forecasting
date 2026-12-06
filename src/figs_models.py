"""Model-comparison figures: Nemenyi CD diagram, skill heatmap, Taylor diagrams, observed vs forecast."""
import os
import numpy as np
import pandas as pd
from scipy import stats
from figs_common import *
from analysis import friedman
from analysis_mv import DROUGHT_SET
from events import collect, year_of

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "figures")
D = pd.read_pickle(f"{ROOT}/results_mv/metrics_drought.pkl")
CODE = {v: k for k, v in {17030: "Samsun", 17100: "Igdir", 17128: "Ankara", 17220: "Izmir", 17270: "Sanliurfa", 17300: "Antalya", 17056: "Tekirdag"}.items()}


def fig_cd():
    fr, _ = friedman(D, "RMSE", DROUGHT_SET)
    r = fr["ranks"].sort_values(); cd = fr["cd"]; k = len(r)
    t = D.groupby(["Code", "k", "Lead", "Model"]).RMSE.mean().unstack()[DROUGHT_SET]
    # cliques: maximal runs of consecutive models whose rank span < CD
    names = list(r.index); vals = r.values
    cliques = []
    for i in range(k):
        j = i
        while j + 1 < k and vals[j + 1] - vals[i] < cd:
            j += 1
        if j > i and not any(a <= i and j <= b for a, b in cliques):
            cliques.append((i, j))
    fig, ax = plt.subplots(figsize=(10, 4.2))
    lo, hi = 1, int(np.ceil(vals.max()))
    ax.set_xlim(hi + 0.3, lo - 0.3); ax.set_ylim(0, 1); ax.axis("off")
    y_axis = 0.82
    ax.plot([lo, hi], [y_axis, y_axis], color=INK, lw=1)
    for v in range(lo, hi + 1):
        ax.plot([v, v], [y_axis, y_axis + 0.03], color=INK, lw=1)
        ax.text(v, y_axis + 0.06, str(v), ha="center", fontsize=9, color=INK)
    ax.text((lo + hi) / 2, 0.02, "mean rank (Friedman test on RMSE over 63 tasks; lower is better). Bars join models whose ranks differ by less than the critical difference.", ha="center", fontsize=8.5, color=MUTED)
    # CD bar
    ax.plot([hi, hi - cd], [0.97, 0.97], color=INK, lw=2)
    ax.text(hi - cd / 2, 0.985, f"CD = {cd:.2f}", ha="center", va="bottom", fontsize=8.5, color=INK)
    half = int(np.ceil(k / 2))
    for i, (n, v) in enumerate(zip(names, vals)):
        left = i < half
        yy = y_axis - 0.09 - 0.095 * (i if left else (k - 1 - i))
        xt = lo - 0.25 if left else hi + 0.25
        col = MODEL_COL.get(n, INK) if n in ("TimeXer", "ANFIS-GA-MV") else INK
        ax.plot([v, v, xt], [y_axis, yy, yy], color=AXIS, lw=0.8)
        ax.text(xt + (-0.05 if left else 0.05), yy, f"{n} ({v:.2f})", ha="right" if not left else "left", va="center",
                fontsize=8.8, color=col, fontweight="bold" if n in ("TimeXer", "ANFIS-GA-MV") else None)
    for c_i, (a, b) in enumerate(cliques):
        yy = y_axis - 0.035 - 0.022 * c_i
        ax.plot([vals[a] - 0.04, vals[b] + 0.04], [yy, yy], color=INK, lw=3, solid_capstyle="round")
    fig.tight_layout(); fig.savefig(f"{OUT}/F04_critical_difference.png", dpi=300); plt.close(fig)
    return r, cd, cliques


def fig_heatmap():
    models = [m for m in DROUGHT_SET if m != "Persistence"]
    m = D.groupby(["Station", "Scale", "Lead", "Model"]).SS_persist.mean().unstack()[models]
    st_order = [ST_NAME[c] for c in ORDER_ST]
    m = m.reset_index()
    m["st"] = m.Station.map(lambda s: ST_NAME[CODE[s]]); m["k"] = m.Scale.str.replace("SPEI-", "").astype(int)
    m["st_i"] = m.st.map({s: i for i, s in enumerate(st_order)})
    m = m.sort_values(["st_i", "k", "Lead"])
    M = m[models].values.T
    fig, ax = plt.subplots(figsize=(14, 4.8))
    lim = 0.6
    im = ax.imshow(np.clip(M, -lim, lim), cmap="RdBu", vmin=-lim, vmax=lim, aspect="auto", interpolation="nearest")
    ax.set_yticks(range(len(models))); ax.set_yticklabels(models)
    ax.set_xticks(range(M.shape[1])); ax.set_xticklabels([f"{L}" for L in m.Lead], fontsize=6.5)
    for j in range(0, M.shape[1], 9):
        ax.axvline(j - 0.5, color="white", lw=2.5)
        ax.text(j + 4, -1.4, m.st.iloc[j], ha="center", fontsize=9, color=INK)
    for j in range(0, M.shape[1], 3):
        ax.text(j + 1, len(models) - 0.1, f"SPEI-{m.k.iloc[j]}", ha="center", va="top", fontsize=6.5, color=MUTED)
    for i, mod in enumerate(models):
        if mod in ("TimeXer", "ANFIS-GA-MV"):
            ax.get_yticklabels()[i].set_fontweight("bold")
    ax.set_ylim(len(models) + 0.6, -0.5)
    ax.set_xlabel("lead time (months), grouped by scale and station")
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    cb.set_label("skill vs persistence (clipped at ±0.6)")
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(length=0)
    fig.tight_layout(); fig.savefig(f"{OUT}/F05_skill_heatmap.png", dpi=300); plt.close(fig)


def taylor_panel(fig, rect, ref_sd, pts, title, smax):
    """Taylor diagram in a polar axes (quarter circle). pts: list of (name, sd, corr)."""
    ax = fig.add_axes(rect, projection="polar")
    ax.set_thetamin(0); ax.set_thetamax(90)
    ax.set_rlim(0, smax)
    corr_ticks = np.array([0, 0.2, 0.4, 0.6, 0.8, 0.9, 0.95, 0.99, 1.0])
    ax.set_thetagrids(np.degrees(np.arccos(corr_ticks)), [f"{c:g}" for c in corr_ticks], fontsize=7)
    ax.tick_params(axis="y", labelsize=7)
    ax.grid(color=GRID, lw=0.6)
    th = np.linspace(0, np.pi / 2, 100)
    ax.plot(th, np.full_like(th, ref_sd), color=AXIS, lw=0.8, ls="--")
    for rr in (0.25, 0.5, 0.75, 1.0):        # centred RMS circles around the reference
        x = ref_sd + rr * ref_sd * np.cos(np.linspace(0, np.pi, 100)); y = rr * ref_sd * np.sin(np.linspace(0, np.pi, 100))
        r_ = np.hypot(x, y); t_ = np.arctan2(y, x); ok = (t_ <= np.pi / 2) & (r_ <= smax)
        ax.plot(t_[ok], r_[ok], color=GRID, lw=0.7)
    ax.plot([0], [ref_sd], marker="*", ms=11, color=INK, ls="none")
    for n, sd, c in pts:
        ax.plot([np.arccos(np.clip(c, -1, 1))], [sd], marker="o", ms=6.5 if n in ("TimeXer", "ANFIS-GA-MV") else 5,
                color=MODEL_COL[n], mec="white", mew=0.8, ls="none", label=n)
    ax.text(-0.02, 1.13, title, transform=ax.transAxes, fontsize=10, fontweight="bold", color=INK)
    ax.text(0.5, -0.17, "standard deviation", transform=ax.transAxes, ha="center", fontsize=7.5, color=MUTED)
    ax.text(0.86, 0.86, "correlation", transform=ax.transAxes, rotation=-45, ha="center", fontsize=7.5, color=MUTED)
    return ax


def fig_taylor(data, k=6, h=3):
    fig = plt.figure(figsize=(14, 8.2))
    for idx, code in enumerate(ORDER_ST):
        d = data[(code, k, h)]; te = year_of(d["t"]) >= 2015; y = d["y"][te]
        pts = [(m, d[m][te].std(), np.corrcoef(y, d[m][te])[0, 1]) for m in MAIN8]
        smax = max([y.std()] + [p[1] for p in pts]) * 1.15
        r, c = divmod(idx, 4)
        ax = taylor_panel(fig, [0.04 + c * 0.245, 0.53 - r * 0.42, 0.19, 0.32], y.std(), pts, ST_NAME[code], smax)
        if idx == 0:
            h_, l_ = ax.get_legend_handles_labels()
    fig.legend(h_ + [plt.Line2D([], [], marker="*", color=INK, ls="none", ms=10)], l_ + ["Observed"], loc="lower center", ncol=9,
               frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, 0.0))
    fig.text(0.5, 0.985, f"Taylor diagrams, SPEI-{k}, {h}-month lead, test 2015–2024 (radius = standard deviation; angle = correlation; grey arcs = centred RMS difference)",
             ha="center", fontsize=9, color=MUTED)
    fig.savefig(f"{OUT}/F06_taylor_SPEI{k}_lead{h}.png", dpi=300); plt.close(fig)


def fig_series(data, k=6, h=3):
    fig, axes = plt.subplots(len(ORDER_ST), 1, figsize=(10, 1.65 * len(ORDER_ST)), sharex=True)
    show = ["Persistence", "TimeXer", "ANFIS-GA-MV"]
    for ax, code in zip(axes, ORDER_ST):
        d = data[(code, k, h)]; te = year_of(d["t"]) >= 2015; x = 1950 + d["t"][te] / 12
        ax.axhspan(-10, -1, color="#fbe9e2", lw=0, zorder=0)
        ax.plot(x, d["y"][te], color=INK, lw=1.8, label="Observed")
        for m in show:
            ax.plot(x, d[m][te], color=MODEL_COL[m], lw=1.1 if m == "Persistence" else 1.4, label=m)
        rm = {m: np.sqrt(np.mean((d[m][te] - d["y"][te]) ** 2)) for m in show}
        ax.text(1.005, 0.5, "\n".join(f"{m}: {rm[m]:.2f}" for m in show), transform=ax.transAxes, fontsize=7.5, va="center", color=MUTED)
        lo_ = min(-3, np.floor(d["y"][te].min() - 0.3)); ax.set_ylim(lo_, 3)
        ax.text(2015.05, 2.3, ST_NAME[code], fontsize=9.5, fontweight="bold", color=INK)
        clean(ax)
    h_, l_ = axes[0].get_legend_handles_labels()
    fig.legend(h_, l_, frameon=False, ncol=4, loc="upper center", fontsize=9, bbox_to_anchor=(0.45, 1.0))
    axes[0].text(1.005, 1.12, "RMSE", transform=axes[0].transAxes, fontsize=8, color=MUTED)
    axes[-1].set_xlabel("Target month"); axes[3].set_ylabel(f"SPEI-{k}")
    fig.tight_layout(rect=(0, 0, 0.88, 0.97), h_pad=0.4)
    fig.savefig(f"{OUT}/F07_obs_vs_forecast_SPEI{k}_lead{h}.png", dpi=300); plt.close(fig)


if __name__ == "__main__":
    r, cd, cl = fig_cd(); print(r.round(2).to_dict(), round(cd, 2), cl)
    fig_heatmap()
    data = collect()
    fig_taylor(data); fig_series(data)
