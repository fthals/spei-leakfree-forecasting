"""Build the results workbook and paper figures from Experiments A (level) and B (delta)."""
import json, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from analysis import load, summarise, friedman, dm_table, range_table, ORDER, NAMES

ROOT = os.path.dirname(os.path.abspath(__file__))
EXP = {"A": f"{ROOT}/results", "B": f"{ROOT}/results_delta"}
LABEL = {"A": "A - level target", "B": "B - persistence-anchored (delta) target"}
ML = ["LSTM", "ANFIS-BP", "ANFIS-HB", "ANFIS-SA", "ANFIS-GA", "ANFIS-PSO"]
COL = dict(zip(ML, ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]))
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED})


def collect():
    out = {}
    for e, d in EXP.items():
        df, ens = load(d)
        out[e] = dict(df=df, ens=ens, summ=summarise(df), fr=friedman(df), dm=dm_table(ens),
                      rng=range_table(ens))
    return out


def fig_skill(R, path):
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.6), sharex=True, sharey="row")
    for r, e in enumerate(["A", "B"]):
        s = R[e]["df"]
        for c, k in enumerate([3, 6, 12]):
            ax = axes[r, c]
            ax.axhline(0, color=MUTED, lw=1, ls="--")
            for m in ML:
                v = s[(s.k == k) & (s.Model == m)].groupby("Lead").SS_persist.median()
                ax.plot(v.index, v.values, marker="o", ms=4, lw=2, color=COL[m], label=m)
            ax.set_title(f"SPEI-{k}" if r == 0 else "", color=INK, fontsize=10)
            ax.set_xticks([1, 3, 6]); ax.grid(axis="y", color=GRID, lw=0.8)
            for sp in ["top", "right"]:
                ax.spines[sp].set_visible(False)
            if c == 0:
                ax.set_ylabel(f"Exp. {e}\nskill vs persistence\n(median over stations, seeds)")
            if r == 1:
                ax.set_xlabel("Lead time (months)")
    axes[0, 2].text(6.1, 0.005, "persistence", color=MUTED, fontsize=8, va="bottom", ha="right")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=6, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=300); plt.close(fig)


def fig_range(R, path):
    models = ["Persistence"] + ML
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.0), sharey=True)
    for ax, e in zip(axes, ["A", "B"]):
        r = R[e]["rng"]; r = r[r.n_out > 0]
        g = r.groupby("Model")[["RMSE_in", "RMSE_out"]].mean().reindex(models)
        x = np.arange(len(models)); w = 0.38
        ax.bar(x - w / 2 - 0.01, g.RMSE_in, w, color="#2a78d6", label="target inside training range")
        ax.bar(x + w / 2 + 0.01, g.RMSE_out, w, color="#eb6834", label="target outside training range")
        ax.set_xticks(x); ax.set_xticklabels(models, rotation=30, ha="right")
        ax.set_title(f"Experiment {LABEL[e]}", color=INK, fontsize=10)
        ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
        for sp in ["top", "right"]:
            ax.spines[sp].set_visible(False)
    axes[0].set_ylabel("Test RMSE (tasks with out-of-range months)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.9)); fig.savefig(path, dpi=300); plt.close(fig)


def write_xlsx(R, path):
    clusters = {e: json.load(open(f"{EXP[e]}/clusters.json")) for e in EXP}
    with pd.ExcelWriter(path, engine="openpyxl", **({"mode": "a", "if_sheet_exists": "replace"} if os.path.exists(path) else {})) as xw:
        readme = pd.DataFrame({"Item": [
            "Data", "Indices", "Leakage control", "Splits (by target month)", "Inputs", "Targets",
            "Models", "ANFIS structure", "Training budget", "Seeds", "Exp. A", "Exp. B",
            "Skill score", "DM test", "Friedman / Wilcoxon", "Range analysis", "Truncation", "Data note 1", "Data note 2"],
            "Description": [
            "7 MGM stations (17030 Samsun, 17056 Tekirdag, 17100 Igdir, 17128 Ankara, 17220 Izmir, 17270 Sanliurfa, 17300 Antalya), monthly P and Tmean 1950-2024",
            "SPEI-3/6/12; Thornthwaite (1948) PET, log-logistic (GLO) fitted per calendar month with unbiased PWM; reproduces the R SPEI report values (MAE ~0.001)",
            "Distributions and Thornthwaite heat index calibrated on 1950-2004 only (R: ref.start=c(1950,1), ref.end=c(2004,12))",
            "train 1950-2004, validation 2005-2014, test 2015-2024 (120 months each for val/test)",
            "4 lagged SPEI values (lag 1 + 3 largest |PACF| lags of the training period); LSTM gets the last 12 months",
            "SPEI(t+h), h = 1, 3, 6 months (direct multi-step)",
            "Climatology (0), Persistence, LSTM (32 units, dropout 0.2, early stopping on validation), ANFIS-BP, ANFIS-HB, ANFIS-SA, ANFIS-GA, ANFIS-PSO",
            "First-order Sugeno, FCM-initialised (genfis3 equivalent), Gaussian MFs, rules = clusters chosen in {2,3,4} on validation (sheet Clusters)",
            "SA/GA/PSO: 30,000 cost evaluations each, objective = training RMSE (MATLAB TrainFISCost); BP/HB: 1000 epochs, anfis step-size rule",
            "10 seeds per task; all ANFIS variants of a seed start from the same initial FIS",
            "Models predict SPEI(t+h) directly",
            "Models predict the change SPEI(t+h) - SPEI(t); forecast = persistence + predicted change",
            "SS = 1 - MSE_model / MSE_persistence (>0 means better than persistence)",
            "Diebold-Mariano with HLN correction, squared loss, seed-ensemble forecast vs reference; better/worse = significant at 5%",
            "Over 63 tasks (7 stations x 3 scales x 3 leads) of mean test RMSE; Nemenyi CD given; pairwise Wilcoxon with Holm correction",
            "Test months whose observed SPEI lies outside the training-period range (unprecedented events)",
            "All SPEI values (inputs and targets) truncated to [-3, 3]: months below the fitted GLO support otherwise get z ~ -6.4 from the probability floor. Untruncated results: folder unclipped/ and manuscript Table S5",
            "Izmir 2020-09 (P = 0 mm, T = 26.8 C): R report gives SPEI-1 = +0.009; value falls outside the fitted GLO support and should be extremely dry",
            "R SPEI version used did not apply Thornthwaite's T >= 26.5 C formula; reproduction matches only without it"]})
        readme.to_excel(xw, "README", index=False)
        for e in ["A", "B"]:
            s = R[e]["summ"].copy(); s["Model"] = s.Model.astype(str)
            keep = ["Station", "Scale", "Lead", "Model"] + [c for c in s.columns if c.endswith("_mean") or c in ("RMSE_sd", "SS_persist_sd")]
            s[keep].round(4).to_excel(xw, f"Exp{e}_ByTask", index=False)
            agg = R[e]["df"].groupby(["Scale", "Lead", "Model"])[["RMSE", "MAE", "NSE", "SS_persist", "ClassAcc", "CSI"]].mean().reset_index()
            agg["Model"] = pd.Categorical(agg.Model, ORDER)
            agg.sort_values(["Scale", "Lead", "Model"]).round(4).to_excel(xw, f"Exp{e}_ByScaleLead", index=False)
            fr, pw = R[e]["fr"]
            ranks = fr["ranks"].rename("mean_rank").reset_index().rename(columns={"index": "Model"})
            ranks["Friedman_chi2"] = fr["stat"]; ranks["Friedman_p"] = fr["p"]; ranks["Nemenyi_CD"] = fr["cd"]; ranks["N_tasks"] = fr["N"]
            ranks.round(4).to_excel(xw, f"Exp{e}_Friedman", index=False)
            pw.round(5).to_excel(xw, f"Exp{e}_Wilcoxon", index=False)
            R[e]["dm"].round(4).to_excel(xw, f"Exp{e}_DM", index=False)
            R[e]["rng"].round(4).to_excel(xw, f"Exp{e}_Range", index=False)
        rows = []
        for e in EXP:
            for key, v in clusters[e].items():
                code, k, h = map(int, key.split("_"))
                rows.append(dict(Experiment=e, Station=NAMES[code], Scale=f"SPEI-{k}", Lead=h, Clusters=v["c"]))
        pd.DataFrame(rows).to_excel(xw, "Clusters", index=False)
    from openpyxl import load_workbook
    from openpyxl.styles import Font, PatternFill
    wb = load_workbook(path)
    for ws in wb.worksheets:
        for row in ws.iter_rows():
            for c in row:
                c.font = Font(name="Arial", size=10, bold=(c.row == 1))
                if c.row == 1:
                    c.fill = PatternFill("solid", fgColor="E8EEF7")
        for col in ws.columns:
            w = max(len(str(c.value)) if c.value is not None else 0 for c in col)
            ws.column_dimensions[col[0].column_letter].width = min(max(10, w + 2), 70 if ws.title == "README" else 22)
        ws.freeze_panes = "A2"
    wb.save(path)


if __name__ == "__main__":
    R = collect()
    DELIVER = os.path.join(os.path.dirname(ROOT), "figures"); os.makedirs(DELIVER, exist_ok=True)
    fig_skill(R, f"{DELIVER}/Fig_skill_vs_persistence.png")
    fig_range(R, f"{DELIVER}/Fig_in_vs_out_of_range.png")
    write_xlsx(R, f"{ROOT}/results_workbook.xlsx")
    for e in ["A", "B"]:
        fr, pw = R[e]["fr"]
        print(e, "ranks:", fr["ranks"].round(2).to_dict(), "p=", f"{fr['p']:.2e}", "CD=", round(fr["cd"], 2))
        print(R[e]["df"].groupby("Model")[["RMSE", "SS_persist"]].median().round(3).T)
        print(R[e]["dm"].groupby(["vs", "Model"])[["better", "worse"]].sum().T)
