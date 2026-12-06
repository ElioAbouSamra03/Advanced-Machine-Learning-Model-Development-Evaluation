"""Explainability (SHAP + permutation importance) and error analysis."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.inspection import permutation_importance

from .config import FIG_DIR, INK, PALETTE, SEED


def transformed_matrix(pipe, X):
    """Run every pipeline step except the model; return a named DataFrame."""
    Xt = pipe[:-1].transform(X)
    names = pipe.named_steps["prep"].get_feature_names_out()
    return pd.DataFrame(Xt, columns=names, index=X.index)


def shap_values(pipe, X, sample=3000):
    Xt = transformed_matrix(pipe, X)
    if len(Xt) > sample:
        Xt = Xt.sample(sample, random_state=SEED)
    explainer = shap.TreeExplainer(pipe.named_steps["model"])
    sv = explainer.shap_values(Xt)
    if isinstance(sv, list):          # older shap returns [neg, pos]
        sv = sv[1]
    return sv, Xt


def plot_shap(sv, Xt, max_display=15):
    shap.summary_plot(sv, Xt, max_display=max_display, show=False, plot_size=(8, 6))
    fig = plt.gcf(); plt.title("SHAP summary - impact on predicted subscription (log-odds)",
                              loc="left", fontsize=11, fontweight="bold")
    fig.savefig(FIG_DIR / "11_shap_beeswarm.png"); plt.show(); plt.close(fig)

    imp = pd.Series(np.abs(sv).mean(0), index=Xt.columns).sort_values()[-max_display:]
    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.barh(imp.index, imp.values, color=PALETTE[0], height=0.6)
    ax.set(xlabel="Mean |SHAP value|", title="Global feature importance (mean |SHAP|)")
    ax.grid(axis="y", visible=False)
    fig.tight_layout(); fig.savefig(FIG_DIR / "12_shap_importance.png")
    return imp[::-1]


def permutation_imp(pipe, X, y, n_repeats=5):
    """Permutation importance on the ORIGINAL columns (model-agnostic):
    how much test PR-AUC drops when one raw column is shuffled."""
    r = permutation_importance(pipe, X, y, scoring="average_precision",
                               n_repeats=n_repeats, random_state=SEED, n_jobs=-1)
    imp = pd.DataFrame({"mean": r.importances_mean, "std": r.importances_std},
                       index=X.columns).sort_values("mean")
    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.barh(imp.index, imp["mean"], xerr=imp["std"], color=PALETTE[2], height=0.6,
            error_kw={"ecolor": INK, "lw": 1})
    ax.set(xlabel="Drop in PR-AUC when shuffled", title="Permutation importance (test set)")
    ax.grid(axis="y", visible=False)
    fig.tight_layout(); fig.savefig(FIG_DIR / "13_permutation_importance.png")
    return imp[::-1]


def error_table(X, y, proba, threshold):
    """Attach outcome class (TP/FP/FN/TN) to each test row for slicing."""
    pred = (proba >= threshold).astype(int)
    d = X.copy()
    d["y"], d["proba"], d["pred"] = np.asarray(y), proba, pred
    d["outcome"] = np.select(
        [(d.y == 1) & (d.pred == 1), (d.y == 0) & (d.pred == 1),
         (d.y == 1) & (d.pred == 0)], ["TP", "FP", "FN"], "TN")
    return d


def segment_errors(err, col):
    """Per-segment recall, precision and error counts."""
    g = err.groupby(col)
    out = pd.DataFrame({
        "n": g.size(),
        "subscribe_rate": g["y"].mean(),
        "recall": g.apply(lambda s: (s.pred[s.y == 1] == 1).mean() if (s.y == 1).any() else np.nan),
        "precision": g.apply(lambda s: s.y[s.pred == 1].mean() if (s.pred == 1).any() else np.nan),
        "FN": g.apply(lambda s: ((s.y == 1) & (s.pred == 0)).sum()),
        "FP": g.apply(lambda s: ((s.y == 0) & (s.pred == 1)).sum()),
    })
    return out.sort_values("n", ascending=False).round(3)
