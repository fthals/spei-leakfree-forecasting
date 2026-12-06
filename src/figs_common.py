"""Shared style for the manuscript figures."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#e4e3df", "#8a8f98"
ORDER_ST = [17030, 17056, 17128, 17220, 17300, 17100, 17270]       # humid/temperate -> dry/continental
ST_NAME = {17030: "Samsun", 17100: "Iğdır", 17128: "Ankara", 17220: "İzmir", 17270: "Şanlıurfa", 17300: "Antalya", 17056: "Tekirdağ"}
MODEL_COL = {"TimeXer": "#2a78d6", "ANFIS-GA-MV": "#eb6834", "iTransformer": "#1baf7a", "PatchTST": "#eda100",
             "LSTM-MV": "#e87ba4", "LSTM": "#008300", "ANFIS-GA": "#6250d6", "Persistence": "#8a8f98"}
MAIN8 = ["Persistence", "LSTM", "ANFIS-GA", "LSTM-MV", "PatchTST", "iTransformer", "TimeXer", "ANFIS-GA-MV"]
PERIOD_FILL = {"train": "#f3f4f6", "val": "#e9eef7", "test": "#fbe9e2"}

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlesize": 10, "axes.titlecolor": INK})


def clean(ax, grid="y"):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    if grid:
        ax.grid(axis=grid, color=GRID, lw=0.7)
        ax.set_axisbelow(True)
