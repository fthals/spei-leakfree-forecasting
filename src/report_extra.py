"""Workbook sheets and figures for the ablation, rule analysis and second test period."""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from openpyxl import load_workbook
from openpyxl.styles import Font, PatternFill
from analysis import friedman
from analysis_extra import P2_MODELS

ROOT = os.path.dirname(os.path.abspath(__file__))
DELIVER = os.path.join(os.path.dirname(ROOT), "figures"); os.makedirs(DELIVER, exist_ok=True)
XLSX = os.path.join(ROOT, "results_workbook.xlsx")
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
C3 = {"SPEI": "#2a78d6", "CLIM": "#eb6834", "ALL": "#1baf7a"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})


def style(ax):
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)


def fig_ablation(task, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    lab = {"SPEI": "SPEI-1/3/6/12 only", "CLIM": "P, T, PET, D + target SPEI", "ALL": "all 8 variates"}
    for ax, m in zip(axes, ["TimeXer", "ANFIS-GA-MV"]):
        g = task[task.Model == m].groupby(["Scale", "Inputs"]).SS.mean().unstack()
        g = g.reindex(["SPEI-3", "SPEI-6", "SPEI-12"])[["SPEI", "CLIM", "ALL"]]
        x = np.arange(3); w = 0.26
        for i, s in enumerate(g.columns):
            ax.bar(x + (i - 1) * (w + 0.02), g[s], w, color=C3[s], label=lab[s])
        ax.axhline(0, color=MUTED, lw=1); ax.set_xticks(x); ax.set_xticklabels(g.index); ax.set_title(m, fontsize=10, color=INK)
        style(ax)
    axes[0].set_ylabel("Skill vs persistence (mean, 5 seeds)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.9)); fig.savefig(path, dpi=300); plt.close(fig)


def fig_importance(imp, path):
    cols = ["P", "T", "PET", "D", "SPEI-1", "SPEI-3", "SPEI-6", "SPEI-12", "Target lags"]
    order = ["Samsun", "Tekirdag", "Ankara", "Izmir", "Antalya", "Igdir", "Sanliurfa"]
    M = imp.groupby(["Station", "Input"]).Share.mean().unstack().reindex(order)[cols]
    fig, ax = plt.subplots(figsize=(8.2, 3.6))
    im = ax.imshow(M.values, cmap="Blues", vmin=0, vmax=M.values.max(), aspect="auto")
    ax.set_xticks(range(len(cols))); ax.set_xticklabels(cols, rotation=35, ha="right")
    ax.set_yticks(range(len(order))); ax.set_yticklabels(order)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7.5, color="white" if v > 0.6 * M.values.max() else INK)
    ax.axvline(3.5, color=INK, lw=1.2)
    ax.text(1.5, -0.85, "climate drivers", ha="center", fontsize=8.5, color=INK)
    ax.text(6.0, -0.85, "multi-scale drought state", ha="center", fontsize=8.5, color=INK)
    fig.colorbar(im, ax=ax, label="input importance share")
    fig.tight_layout(); fig.savefig(path, dpi=300); plt.close(fig)


def fig_periods(cmp, path):
    m = [x for x in P2_MODELS if x != "Persistence"]
    fig, ax = plt.subplots(figsize=(8, 3.6)); x = np.arange(len(m)); w = 0.38
    ax.bar(x - w / 2 - 0.01, cmp.loc[m, "SS_P1"], w, color="#2a78d6", label="test 2015-2024 (train 1950-2004)")
    ax.bar(x + w / 2 + 0.01, cmp.loc[m, "SS_P2"], w, color="#eb6834", label="test 2005-2014 (train 1950-1994)")
    ax.set_xticks(x); ax.set_xticklabels(m, rotation=25, ha="right"); ax.axhline(0, color=MUTED, lw=1)
    ax.set_ylabel("Skill vs persistence"); style(ax); ax.legend(frameon=False, loc="upper left")
    fig.tight_layout(); fig.savefig(path, dpi=300); plt.close(fig)


def main():
    task = pd.read_pickle(f"{ROOT}/results_abl/task.pkl"); tests = pd.read_pickle(f"{ROOT}/results_abl/tests.pkl")
    imp = pd.read_pickle(f"{ROOT}/results_rules/imp.pkl"); rr = pd.read_pickle(f"{ROOT}/results_rules/rules.pkl")
    p2 = pd.read_pickle(f"{ROOT}/results_p2/metrics_p2.pkl"); pw2 = pd.read_pickle(f"{ROOT}/results_p2/wilcoxon_p2.pkl")
    d1 = pd.read_pickle(f"{ROOT}/results_mv/metrics_drought.pkl"); d1 = d1[d1.Model.isin(P2_MODELS)]
    fr1, _ = friedman(d1, "RMSE", P2_MODELS); fr2, _ = friedman(p2, "RMSE", P2_MODELS)
    cmp = pd.DataFrame({"SS_P1": d1.groupby("Model").SS_persist.mean(), "SS_P2": p2.groupby("Model").SS_persist.mean(),
                        "RMSE_P1": d1.groupby("Model").RMSE.mean(), "RMSE_P2": p2.groupby("Model").RMSE.mean(),
                        "rank_P1": fr1["ranks"], "rank_P2": fr2["ranks"]}).reindex(P2_MODELS)
    fig_ablation(task, f"{DELIVER}/Fig_input_ablation.png")
    fig_importance(imp, f"{DELIVER}/Fig_ANFIS_GA_MV_input_importance.png")
    fig_periods(cmp, f"{DELIVER}/Fig_second_test_period.png")
    abl = task.groupby(["Model", "Scale", "Inputs"]).SS.mean().unstack().reset_index()
    abl_all = task.groupby(["Model", "Inputs"]).SS.mean().unstack().reset_index().assign(Scale="All")
    impw = imp.groupby(["Station", "Input"]).Share.mean().unstack().reset_index()
    p2s = p2.groupby(["Scale", "Lead", "Model"])[["RMSE", "SS_persist", "CSI"]].mean().reset_index()
    readme = pd.DataFrame({"Item": ["Ablation", "Rules", "Second period"], "Description": [
        "TimeXer and ANFIS-GA-MV with three input sets (SPEI = SPEI-1/3/6/12; CLIM = P, T, PET, D + target SPEI-k; ALL = 8 variates). Hyperparameters fixed at the full-input choices, same issue months, 5 seeds; ALL = Exp. C seeds 0-4. Skill vs persistence; tests = Wilcoxon on 63 task-mean RMSEs with Holm correction",
        "ANFIS-GA-MV seed-0 models retrained deterministically (63/63 reproduce the saved predictions). Importance = mean |dy/dx_i| x sd(x_i) on test samples, normalised per task. Rule table: antecedent centres in standardised units with labels, firing share on test and on drought months (current SPEI-k <= -1), three strongest consequent terms",
        "Train 1950-1994, validation 1995-2004, test 2005-2014; SPEI and scalers recalibrated on 1950-1994; validation tuning repeated; 5 seeds. Rank correlation of model order between periods: see Period_Compare"]})
    with pd.ExcelWriter(XLSX, engine="openpyxl", mode="a", if_sheet_exists="replace") as xw:
        readme.to_excel(xw, "Extra_README", index=False)
        pd.concat([abl_all, abl]).round(4).to_excel(xw, "Ablation_Skill", index=False)
        tests.round(5).to_excel(xw, "Ablation_Tests", index=False)
        impw.round(4).to_excel(xw, "Rules_Importance", index=False)
        rr.round(3).to_excel(xw, "Rules_Table", index=False)
        cmp.reset_index().rename(columns={"index": "Model"}).round(4).to_excel(xw, "Period_Compare", index=False)
        p2s.round(4).to_excel(xw, "Period2_ByScaleLead", index=False)
        pw2.round(5).to_excel(xw, "Period2_Wilcoxon", index=False)
    wb = load_workbook(XLSX)
    new = ["Extra_README", "Ablation_Skill", "Ablation_Tests", "Rules_Importance", "Rules_Table", "Period_Compare", "Period2_ByScaleLead", "Period2_Wilcoxon"]
    for ws in wb.worksheets:
        if ws.title not in new:
            continue
        for row in ws.iter_rows():
            for c in row:
                c.font = Font(name="Arial", size=10, bold=(c.row == 1))
                if c.row == 1:
                    c.fill = PatternFill("solid", fgColor="E8EEF7")
        for col in ws.columns:
            w = max(len(str(c.value)) if c.value is not None else 0 for c in col)
            ws.column_dimensions[col[0].column_letter].width = min(max(10, w + 2), 90 if ws.title in ("Extra_README", "Rules_Table") else 22)
        ws.freeze_panes = "A2"
    wb.save(XLSX)
    print(cmp.round(3).to_string())


if __name__ == "__main__":
    main()
