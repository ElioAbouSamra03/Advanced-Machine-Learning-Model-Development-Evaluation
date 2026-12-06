"""Metrics, threshold selection and evaluation plots."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss,
                             confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score, roc_curve)

from .config import FIG_DIR, INK, INK_2, PALETTE, SEQ_CMAP


def best_f1_threshold(y_true, proba):
    """Pick the probability cut-off that maximises F1 on the VALIDATION set.
    The default 0.5 is a poor choice when only ~11% of rows are positive."""
    p, r, t = precision_recall_curve(y_true, proba)
    f1 = 2 * p * r / np.clip(p + r, 1e-12, None)
    i = int(np.nanargmax(f1[:-1]))
    return float(t[i])


def metrics(y_true, proba, threshold=0.5):
    pred = (proba >= threshold).astype(int)
    # lift in top 10%: how much richer in subscribers the top-scored decile is
    k = max(1, int(len(proba) * 0.10))
    top = np.argsort(-proba)[:k]
    lift = np.asarray(y_true)[top].mean() / np.mean(y_true)
    return {
        "ROC-AUC": roc_auc_score(y_true, proba),
        "PR-AUC": average_precision_score(y_true, proba),
        "F1": f1_score(y_true, pred),
        "Precision": precision_score(y_true, pred, zero_division=0),
        "Recall": recall_score(y_true, pred),
        "Accuracy": accuracy_score(y_true, pred),
        "Brier": brier_score_loss(y_true, proba),
        "Lift@10%": lift,
        "Threshold": threshold,
    }


def _save(fig, name):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / name)


def plot_roc_pr(y_true, probas: dict, name="07_roc_pr_curves.png"):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.5))
    base = np.mean(y_true)
    for (label, p), c in zip(probas.items(), PALETTE):
        fpr, tpr, _ = roc_curve(y_true, p)
        a1.plot(fpr, tpr, color=c, label=f"{label} ({roc_auc_score(y_true, p):.3f})")
        pr, rc, _ = precision_recall_curve(y_true, p)
        a2.plot(rc, pr, color=c, label=f"{label} ({average_precision_score(y_true, p):.3f})")
    a1.plot([0, 1], [0, 1], ls="--", color=INK_2, lw=1, label="Random (0.500)")
    a2.axhline(base, ls="--", color=INK_2, lw=1, label=f"Random ({base:.3f})")
    a1.set(title="ROC curve (test set)", xlabel="False positive rate", ylabel="True positive rate")
    a2.set(title="Precision-Recall curve (test set)", xlabel="Recall", ylabel="Precision")
    a1.legend(title="Model (ROC-AUC)", fontsize=8); a2.legend(title="Model (PR-AUC)", fontsize=8)
    fig.tight_layout(); _save(fig, name)
    return fig


def plot_confusion(y_true, proba, threshold, title, name="08_confusion_matrix.png"):
    from matplotlib.colors import LinearSegmentedColormap
    cm = confusion_matrix(y_true, (proba >= threshold).astype(int))
    cmap = LinearSegmentedColormap.from_list("seq", SEQ_CMAP)
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    ax.imshow(cm, cmap=cmap); ax.grid(False)
    tot = cm.sum()
    for i in range(2):
        for j in range(2):
            v = cm[i, j]
            ax.text(j, i, f"{v:,}\n({v / tot:.1%})", ha="center", va="center",
                    color="white" if v > cm.max() * 0.55 else INK, fontsize=11)
    ax.set_xticks([0, 1], ["No", "Yes"]); ax.set_yticks([0, 1], ["No", "Yes"])
    ax.set(xlabel="Predicted", ylabel="Actual", title=f"{title}\nthreshold = {threshold:.2f}")
    fig.tight_layout(); _save(fig, name)
    return fig


def plot_threshold_tradeoff(y_true, proba, chosen, name="09_threshold_tradeoff.png"):
    p, r, t = precision_recall_curve(y_true, proba)
    f1 = 2 * p * r / np.clip(p + r, 1e-12, None)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(t, p[:-1], color=PALETTE[0], label="Precision")
    ax.plot(t, r[:-1], color=PALETTE[1], label="Recall")
    ax.plot(t, f1[:-1], color=PALETTE[2], label="F1")
    ax.axvline(chosen, color=INK_2, ls="--", lw=1)
    ax.text(chosen + 0.01, 0.95, f"chosen = {chosen:.2f}", color=INK_2, fontsize=9)
    ax.set(xlabel="Decision threshold", ylabel="Score", ylim=(0, 1.02),
           title="Precision / recall trade-off vs threshold (test set)")
    ax.legend(); fig.tight_layout(); _save(fig, name)
    return fig


def plot_calibration(y_true, probas: dict, name="10_calibration.png"):
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ax.plot([0, 1], [0, 1], ls="--", color=INK_2, lw=1, label="Perfectly calibrated")
    for (label, p), c in zip(probas.items(), PALETTE):
        fr, mp = calibration_curve(y_true, p, n_bins=10, strategy="quantile")
        ax.plot(mp, fr, marker="o", ms=5, color=c, label=label)
    ax.set(xlabel="Mean predicted probability", ylabel="Observed subscription rate",
           title="Calibration (test set)")
    ax.legend(fontsize=8); fig.tight_layout(); _save(fig, name)
    return fig


def plot_model_comparison(df: pd.DataFrame, metric="PR-AUC", name="06_model_comparison.png"):
    d = df.sort_values(metric)
    fig, ax = plt.subplots(figsize=(7, 0.5 * len(d) + 1.2))
    bars = ax.barh(d.index, d[metric], color=PALETTE[0], height=0.6)
    for b, v in zip(bars, d[metric]):
        ax.text(v + 0.004, b.get_y() + b.get_height() / 2, f"{v:.3f}",
                va="center", fontsize=9, color=INK)
    ax.set(xlabel=f"{metric} (validation set)", title=f"Model comparison - {metric}")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, d[metric].max() * 1.15)
    fig.tight_layout(); _save(fig, name)
    return fig
