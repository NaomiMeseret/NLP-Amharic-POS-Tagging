"""Choose alpha and k on VALIDATION data only (never touches the test set)."""
import csv
from pathlib import Path

import numpy as np

from .estimator import estimate


def _standin_viterbi(words, model):
    """Minimal log-space Viterbi used ONLY if Naomi's decoder is not available.

    Replaced automatically by src.decoder.viterbi when that module exists.
    """
    idx = [model.word_to_index(w) for w in words]
    lp, lA, lB = model.log_pi, model.log_A, model.log_B
    n, T = len(idx), len(model.tags)
    V = np.empty((n, T))
    bp = np.zeros((n, T), dtype=int)
    V[0] = lp + lB[:, idx[0]]
    for i in range(1, n):
        scores = V[i - 1][:, None] + lA           # (t', t)
        bp[i] = scores.argmax(axis=0)
        V[i] = scores.max(axis=0) + lB[:, idx[i]]
    path = [int(V[-1].argmax())]
    for i in range(n - 1, 0, -1):
        path.append(int(bp[i][path[-1]]))
    return [model.tags[j] for j in reversed(path)]


def get_decoder():
    try:
        from src.decoder.viterbi import viterbi
        return viterbi, "src.decoder.viterbi (Naomi)"
    except ImportError:
        return _standin_viterbi, "stand-in Viterbi (decoder not merged yet)"


def accuracy(model, sentences, decode):
    correct = total = 0
    for sent in sentences:
        words = [w for w, _ in sent]
        pred = decode(words, model)
        correct += sum(p == g for p, (_, g) in zip(pred, sent))
        total += len(sent)
    return correct / total


def grid_search(train, validation, alphas, ks, out_csv=None):
    decode, name = get_decoder()
    tags = sorted({t for s in train for _, t in s})
    rows = []
    for k in ks:
        for alpha in alphas:
            model = estimate(train, k=k, alpha=alpha, tags=tags)
            acc = accuracy(model, validation, decode)
            rows.append({"k": k, "alpha": alpha, "vocab_size": len(model.vocab) - 1,
                         "validation_accuracy": round(acc, 5)})
            print(f"k={k} alpha={alpha:<5} |V|={len(model.vocab)-1:<6} val acc={acc:.4f}")
    best = max(rows, key=lambda r: r["validation_accuracy"])
    if out_csv:
        Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
        with open(out_csv, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    return rows, best, name
