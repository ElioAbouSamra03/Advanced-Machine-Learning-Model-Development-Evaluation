"""Project-wide settings: paths, random seed, column groups and plot style."""
from pathlib import Path

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw" / "bank-additional-full.csv"
FIG_DIR = ROOT / "outputs" / "figures"
MODEL_DIR = ROOT / "outputs" / "models"
METRICS_PATH = ROOT / "outputs" / "metrics.json"

SEED = 42
TARGET = "y"

# Split proportions (stratified): 70% train / 15% validation / 15% test
TEST_SIZE = 0.15
VAL_SIZE = 0.15

# ---------------------------------------------------------------- columns
# `duration` (call length) is only known AFTER the call ends, so it leaks the
# outcome. UCI's own documentation says to drop it for a realistic model.
LEAKAGE_COLS = ["duration"]

CATEGORICAL = [
    "job", "marital", "education", "default", "housing", "loan",
    "contact", "month", "day_of_week", "poutcome",
]
NUMERIC = [
    "age", "campaign", "pdays", "previous",
    "emp_var_rate", "cons_price_idx", "cons_conf_idx", "euribor3m", "nr_employed",
]

# ---------------------------------------------------------------- plot style
# Fixed categorical order (never cycled) - validated colorblind-safe palette.
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600",
           "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
SEQ_CMAP = ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]


def set_plot_style():
    """Apply one consistent, readable matplotlib style to every figure."""
    import matplotlib as mpl
    mpl.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight",
        "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "axes.labelcolor": INK_2,
        "axes.edgecolor": AXIS, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.axisbelow": True, "xtick.color": INK_2, "ytick.color": INK_2,
        "text.color": INK, "axes.prop_cycle": mpl.cycler(color=PALETTE),
        "lines.linewidth": 2, "legend.frameon": False,
    })
