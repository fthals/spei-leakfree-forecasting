"""Interpretability and event figures: ANFIS-GA-MV membership functions, rule firing over time,
drought-event timeline, seed variability."""
import os, json
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np
import pandas as pd
from figs_common import *
from mv_dataset import make_mv_task, anfis_inputs, VARS
from anfis import initial_fis, bounds, train_ga
from run_mv import anfis_split, NFE
from events import collect, year_of, events
from analysis_mv import DROUGHT_SET

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "figures")
RULE_COL = ["#2a78d6", "#eb6834", "#1baf7a", "#e87ba4"]
FNAME = {17030: "Samsun", 17100: "Igdir", 17128: "Ankara", 17220: "Izmir", 17270: "Sanliurfa", 17300: "Antalya", 17056: "Tekirdag"}


def gauss(x, c, s):
    return np.exp(-0.5 * ((x - c) / s) ** 2)


def fig_mf(cases=((17100, 6, 3), (17030, 6, 3)), n_top=3):
    fig, axes = plt.subplots(len(cases), n_top, figsize=(11, 3.3 * len(cases)), sharey=True)
    x = np.linspace(-3.5, 3.5, 300)
    for row, (code, k, h) in enumerate(cases):
        r = json.load(open(f"{ROOT}/results_rules/{code}_k{k}_h{h}.json"))
        names, share = r["inputs"], np.array(r["importance_share"])
        top = [names[i] for i in np.argsort(-share)[:n_top]]
        for col, inp in enumerate(top):
            ax = axes[row, col]
            for j, ru in enumerate(r["rules"]):
                c, s, _ = ru["antecedent"][inp]
                ax.plot(x, gauss(x, c, s), color=RULE_COL[j], lw=2,
                        label=f"rule {ru['rule']}: fires {ru['firing_share_test']:.0%} of test months, {ru['firing_share_drought']:.0%} of drought months"
                        if col == 0 and ru["firing_share_drought"] is not None else None)
            ax.axvline(-1, color=AXIS, lw=0.8, ls=":") if inp.startswith("SPEI") else None
            ax.set_title(f"{inp}  (importance {share[names.index(inp)]:.0%})", loc="left", fontsize=9.5)
            ax.set_xlabel("standardised value" if not inp.startswith("SPEI") else "SPEI value")
            clean(ax)
        axes[row, 0].set_ylabel(f"{ST_NAME[code]}, SPEI-{k}, lead {h}\nmembership degree")
        axes[row, 0].legend(frameon=False, fontsize=7.5, loc="upper left", bbox_to_anchor=(0, -0.28), ncol=1)
    fig.tight_layout(h_pad=3.5)
    fig.savefig(f"{OUT}/F08_ANFIS_membership_functions.png", dpi=300); plt.close(fig)


def fig_firing(code=17128, k=6, h=6):
    c = json.load(open(f"{ROOT}/results_mv/tune/{code}_k{k}_h{h}_anfis.json"))["c"]
    task = make_mv_task(code, k, 12); Xa = anfis_inputs(task)
    y = np.nan_to_num(task["Y"][:, h - 1]); tr, _ = anfis_split(task, h)
    fis, p0 = initial_fis(Xa[tr], y[tr], c, seed=0); lo, hi = bounds(fis, Xa[tr], p0)
    p, _ = train_ga(fis, Xa[tr], y[tr], p0, lo, hi, NFE, 0)
    sig, cen, cons = fis.unpack(p[None])
    wn = fis.firing(Xa, np.abs(sig), cen)[0]
    t = task["t"]; yr = year_of(t); sel = yr >= 2005
    xt = 1950 + t[sel] / 12; zt = task["A"][t[sel], task["tgt"]]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 5), sharex=True, gridspec_kw={"height_ratios": [1, 1.2]})
    a1.fill_between(xt, zt, 0, where=zt < 0, color="#c0392b", alpha=0.55, lw=0, interpolate=True)
    a1.fill_between(xt, zt, 0, where=zt >= 0, color="#2a78d6", alpha=0.45, lw=0, interpolate=True)
    a1.axhline(-1, color=AXIS, lw=0.8, ls=":"); a1.set_ylabel(f"SPEI-{k} at issue month")
    a1.set_title(f"{ST_NAME[code]}, SPEI-{k}, {h}-month lead: rule activation of ANFIS-GA-MV (seed 0)", loc="left")
    clean(a1)
    bottom = np.zeros(sel.sum())
    for j in range(wn.shape[1]):
        a2.fill_between(xt, bottom, bottom + wn[sel, j], color=RULE_COL[j], alpha=0.8, lw=0, label=f"rule {j + 1}")
        bottom += wn[sel, j]
    a2.set_ylim(0, 1); a2.set_ylabel("normalised firing strength"); a2.legend(frameon=False, ncol=4, loc="upper left", bbox_to_anchor=(0, 1.15))
    for a in (a1, a2):
        a.axvspan(2005, 2015, color=PERIOD_FILL["val"], zorder=0, lw=0)
    a1.text(2010, 2.6, "validation", ha="center", fontsize=8, color=MUTED); a1.text(2020, 2.6, "test", ha="center", fontsize=8, color=MUTED)
    a2.set_xlabel("Issue month"); clean(a2, grid=None)
    a2.set_xticks(range(2005, 2026, 5)); a2.set_xticklabels([str(v) for v in range(2005, 2026, 5)])
    fig.tight_layout(); fig.savefig(f"{OUT}/F09_rule_firing_{FNAME[code]}.png", dpi=300); plt.close(fig)


def fig_events(k=6, h=1, model="TimeXer"):
    data = collect()
    cat = pd.read_pickle(f"{ROOT}/results_events/cat.pkl")
    fig, axes = plt.subplots(len(ORDER_ST), 1, figsize=(10, 1.1 * len(ORDER_ST)), sharex=True)
    tot_hit = tot = 0
    for ax, code in zip(axes, ORDER_ST):
        d = data[(code, k, h)]; te = year_of(d["t"]) >= 2015
        y, p, idx = d["y"][te], d[model][te], d["t"][te]; x = 1950 + idx / 12
        tau = cat[(cat.Station == FNAME[code]) & (cat.Scale == f"SPEI-{k}") & (cat.Lead == h) & (cat.Model == model) & (cat.Threshold == "calibrated")].tau.iloc[0]
        ax.bar(x, np.where(y <= -1, 1, 0), width=1 / 12, bottom=0.55, color=INK, align="edge", lw=0)
        ax.bar(x, np.where(p <= tau, 0.42, 0), width=1 / 12, bottom=0.05, color=MODEL_COL[model], align="edge", lw=0)
        for on, term in events(y, idx):
            hit = p[on] <= tau; tot += 1; tot_hit += hit
            ax.plot(x[on], 1.72, marker="v", ms=6, color="#1baf7a" if hit else "#c0392b", mec="white", mew=0.5)
        ax.set_ylim(0, 1.95); ax.set_yticks([0.26, 1.05]); ax.set_yticklabels([f"{model}", "observed"], fontsize=7.5)
        ax.text(-0.115, 0.93, ST_NAME[code], transform=ax.transAxes, fontsize=9, fontweight="bold", color=INK, va="center")
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[0].set_title(f"Drought months (SPEI-{k} ≤ −1): observed vs {model} forecast at a {h}-month lead (calibrated threshold)\n"
                      f"Triangles mark event onsets: green = forecast, red = missed ({tot_hit} of {tot} forecast)", loc="left", fontsize=8.5)
    axes[-1].set_xlabel("Target month")
    fig.tight_layout(h_pad=0.2); fig.savefig(f"{OUT}/F10_event_timeline_SPEI{k}_lead{h}.png", dpi=300); plt.close(fig)
    return tot_hit, tot


def fig_seeds():
    D = pd.read_pickle(f"{ROOT}/results_mv/metrics_drought.pkl")
    models = [m for m in DROUGHT_SET if m != "Persistence"]
    s = D[D.Model.isin(models)].groupby(["Model", "Seed"]).SS_persist.mean().reset_index()
    order = s.groupby("Model").SS_persist.mean().sort_values().index.tolist()
    fig, ax = plt.subplots(figsize=(9, 4.4))
    for i, m in enumerate(order):
        v = s[s.Model == m].SS_persist.values
        col = MODEL_COL.get(m, "#8a8f98") if m in ("TimeXer", "ANFIS-GA-MV") else "#8a8f98"
        ax.scatter(np.full(len(v), i) + np.linspace(-0.15, 0.15, len(v)), v, s=14, color=col, alpha=0.85, lw=0)
        ax.plot([i - 0.28, i + 0.28], [v.mean()] * 2, color=INK, lw=1.5)
    ax.axhline(0, color=AXIS, lw=0.8)
    ax.set_xticks(range(len(order))); ax.set_xticklabels(order, rotation=35, ha="right")
    ax.set_ylabel("skill vs persistence\n(mean over 63 tasks, one dot per seed)")
    ax.set_title("Seed-to-seed variability (10 seeds); black line = mean", loc="left")
    clean(ax)
    fig.tight_layout(); fig.savefig(f"{OUT}/F11_seed_variability.png", dpi=300); plt.close(fig)
    return s.groupby("Model").SS_persist.agg(["mean", "std", "min", "max"]).round(3)


if __name__ == "__main__":
    fig_mf(); fig_firing(); print("events", fig_events()); print(fig_seeds())
