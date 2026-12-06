import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
fig, ax = plt.subplots(figsize=(12, 8.6)); ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")
C = {"data": "#dbe9f6", "idx": "#fde9c9", "mod": "#dff0d8", "eval": "#ece2f4"}
def box(x, y, w, h, title, body, c):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.5", fc=c, ec="#555", lw=0.9))
    ax.text(x + w / 2, y + h - 2.2, title, ha="center", va="top", weight="bold", fontsize=10.5)
    ax.text(x + w / 2, y + h - 6.6, body, ha="center", va="top", fontsize=8.8, linespacing=1.35)
def arr(x1, y1, x2, y2):
    ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="-|>", color="#444", lw=1.1))
box(2, 82, 30, 16, "1  Station data", "7 MGM stations, 1950-2024\nmonthly P and mean T\ngap filling, quality notes", C["data"])
box(36, 82, 30, 16, "2  Chronological split", "train 1950-2004\nvalidation 2005-2014, test 2015-2024\nearlier test decade: train\n1950-1994, test 2005-2014", C["data"])
box(70, 82, 28, 16, "3  Leakage-free SPEI", "Thornthwaite PET and log-logistic\nfit (ub-PWM) on 1950-2004 only\nSPEI-1/3/6/12, truncated at +-3", C["idx"])
box(70, 56, 28, 20, "4  Forecast tasks", "SPEI-3/6/12 x leads 1/3/6\n= 63 tasks (7 stations)\ntarget: change from SPEI(t)\n(persistence-anchored)", C["idx"])
box(36, 56, 30, 20, "5  Inputs at issue month t", "univariate: PACF lags of SPEI-k\nmultivariate: P, T, PET, D,\nSPEI-1/3/6/12 (window 12-24)\nno information after t", C["mod"])
box(2, 46, 30, 34, "6  Models (validation-tuned)", "benchmarks: persistence, Clim-Acc,\nridge regression\nunivariate: LSTM, ANFIS\n(BP, HB, SA, GA, PSO)\nmultivariate: LSTM-MV, PatchTST,\niTransformer, TimeXer,\nANFIS-HB-MV, ANFIS-GA-MV\n10 seeds -> seed ensemble", C["mod"])
box(2, 18, 30, 24, "7  Accuracy", "RMSE, RRMSE, RSR, NSE, skill\nFriedman/Nemenyi, Wilcoxon-Holm\nblock bootstrap CIs (shared months)\nDiebold-Mariano (HAC)", C["eval"])
box(36, 18, 30, 24, "8  Drought warning", "state: POD, FAR, CSI\n(validation-calibrated thresholds)\ntransitions: onset/termination\nhits, false alarms, timing\nsevere and out-of-range months", C["eval"])
box(70, 18, 28, 24, "9  Robustness", "earlier test decade (2005-2014)\nexpanding-window retraining\nPET formula, distributions\nuntruncated SPEI\ninput ablation, ANFIS rules", C["eval"])
box(20, 2, 60, 13, "10  Findings", "skill relative to persistence and Clim-Acc, ranking with uncertainty,\nwarning value of forecasts, effect of the calibration period", "#f2f2f2")
arr(32, 90, 36, 90); arr(66, 90, 70, 90); arr(84, 82, 84, 77); arr(70, 67, 66, 67); arr(36, 67, 32, 67)
arr(17, 46, 17, 43); arr(32, 52, 51, 43); arr(32, 52, 84, 43)
arr(17, 18, 35, 15.5); arr(51, 18, 50, 15.5); arr(84, 18, 65, 15.5)
import os
_OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "figures"); os.makedirs(_OUT, exist_ok=True)
plt.savefig(os.path.join(_OUT, "fig01_workflow.png"), dpi=300, bbox_inches="tight")
