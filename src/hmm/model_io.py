"""Save / load the smoothed model: outputs/model/{model.npz, model_meta.json}.

Format agreed with the decoder (Naomi):
  model.npz        arrays  pi (T,), A (T,T), B (T,|V|+1)   -- probabilities
  model_meta.json  tags (list), vocab (list, <UNK> is the last entry), alpha, k
Load with load_model(dir) -> HMMModel (has .log_pi, .log_A, .log_B,
.word_to_index(word) which maps any unknown word to <UNK>).
"""
import csv
import json
from pathlib import Path

import numpy as np

from .estimator import UNK, HMMModel


def save_model(model, out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "model.npz", pi=model.pi, A=model.A, B=model.B)
    meta = {"tags": model.tags, "vocab": model.vocab, "alpha": model.alpha,
            "k": model.k, "unk_token": UNK}
    (out / "model_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False), encoding="utf-8")


def load_model(model_dir):
    d = Path(model_dir)
    arrays = np.load(d / "model.npz")
    meta = json.loads((d / "model_meta.json").read_text(encoding="utf-8"))
    return HMMModel(meta["tags"], meta["vocab"], arrays["pi"], arrays["A"],
                    arrays["B"], meta["alpha"], meta["k"])


def export_tables(model, out_dir, top_n=10, make_heatmap=True):
    """pi table, A matrix (CSV + heatmap), top words per tag, full B."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tags = model.tags

    with open(out / "pi.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["tag", "pi"])
        for t, p in sorted(zip(tags, model.pi), key=lambda x: -x[1]):
            w.writerow([t, f"{p:.6f}"])

    with open(out / "A.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["from \\ to"] + tags)
        for t, row in zip(tags, model.A):
            w.writerow([t] + [f"{p:.6f}" for p in row])

    with open(out / "B_top_words.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["tag", "rank", "word", "P(word|tag)"])
        for ti, t in enumerate(tags):
            for rank, wi in enumerate(np.argsort(-model.B[ti])[:top_n], 1):
                w.writerow([t, rank, model.vocab[wi], f"{model.B[ti, wi]:.6f}"])

    import gzip
    with gzip.open(out / "B_full.csv.gz", "wt", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["word"] + tags)
        for wi, word in enumerate(model.vocab):
            w.writerow([word] + [f"{model.B[ti, wi]:.3e}" for ti in range(len(tags))])

    if make_heatmap:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import seaborn as sns
        fig, ax = plt.subplots(figsize=(14, 12))
        sns.heatmap(model.A, xticklabels=tags, yticklabels=tags,
                    cmap="viridis", ax=ax, cbar_kws={"label": "P(tag_t | tag_t-1)"})
        ax.set_xlabel("current tag t")
        ax.set_ylabel("previous tag t'")
        ax.set_title(f"Transition matrix A (alpha={model.alpha}, k={model.k})")
        fig.tight_layout()
        fig.savefig(out / "A_heatmap.png", dpi=150)
        plt.close(fig)
