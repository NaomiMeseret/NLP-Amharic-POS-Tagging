"""Evaluation metrics for Task 5. scikit-learn is used for metrics only."""
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support


def evaluate(gold, pred, known):
    """Token accuracy (overall / known / unknown), per-tag P/R/F1, macro and weighted F1.

    Per-tag scores, macro F1 and weighted F1 are computed over the tags that
    occur in the gold data.
    """
    gold, pred = np.asarray(gold), np.asarray(pred)
    known = np.asarray(known, dtype=bool)
    if not (len(gold) == len(pred) == len(known)):
        raise ValueError("gold, pred and known must have the same length")
    correct = gold == pred
    labels = sorted(set(gold.tolist()))
    p, r, f, s = precision_recall_fscore_support(gold, pred, labels=labels, zero_division=0)
    per_tag = pd.DataFrame({"tag": labels, "precision": p, "recall": r, "f1": f, "support": s})
    per_tag = per_tag.sort_values(["support", "tag"], ascending=[False, True]).reset_index(drop=True)
    return {
        "tokens": int(len(gold)),
        "accuracy": float(correct.mean()),
        "known_tokens": int(known.sum()),
        "known_accuracy": float(correct[known].mean()) if known.any() else float("nan"),
        "unknown_tokens": int((~known).sum()),
        "unknown_accuracy": float(correct[~known].mean()) if (~known).any() else float("nan"),
        "macro_f1": float(f1_score(gold, pred, labels=labels, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(gold, pred, labels=labels, average="weighted", zero_division=0)),
        "per_tag": per_tag,
    }


def confusion(gold, pred):
    """Return (raw counts, row-normalised) confusion matrices as DataFrames."""
    labels = sorted(set(gold) | set(pred))
    cm = confusion_matrix(gold, pred, labels=labels)
    row_sums = cm.sum(axis=1, keepdims=True)
    norm = np.divide(cm, row_sums, out=np.zeros(cm.shape), where=row_sums > 0)
    return (pd.DataFrame(cm, index=labels, columns=labels),
            pd.DataFrame(norm, index=labels, columns=labels))


def top_confusions(counts, n=5):
    """The n most frequent (gold, predicted) pairs with gold != predicted."""
    rows = [(g, p, int(counts.loc[g, p]))
            for g in counts.index for p in counts.columns
            if g != p and counts.loc[g, p] > 0]
    df = pd.DataFrame(rows, columns=["gold", "predicted", "count"])
    df = df.sort_values(["count", "gold", "predicted"], ascending=[False, True, True]).head(n)
    df["share_of_gold_tag"] = [c / counts.loc[g].sum() for g, c in zip(df["gold"], df["count"])]
    return df.reset_index(drop=True)


def plot_confusion(normed, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns
    fig, ax = plt.subplots(figsize=(14, 12))
    sns.heatmap(normed, cmap="Blues", vmin=0, vmax=1, square=True, ax=ax,
                cbar_kws={"label": "Share of gold tag"})
    ax.set_xlabel("Predicted tag")
    ax.set_ylabel("Gold tag")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)