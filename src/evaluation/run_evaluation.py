"""Task 5: evaluate the frozen HMM and the most-frequent-tag baseline.

    python -m src.evaluation.run_evaluation --split validation   # dry run
    python -m src.evaluation.run_evaluation --split test         # final run, ONCE

The HMM decodes the gold token lists directly (no re-tokenisation), so
predictions stay aligned with the gold tags. A token counts as "known" when it
is in the model vocabulary V (training words with frequency > k).

Two baselines are reported. "Baseline" follows the assignment: every training
word is known. "Baseline (same V)" treats only words in V as known, so it sees
exactly the same words as the HMM.
"""
import argparse
import csv
import datetime
import json
from pathlib import Path

import pandas as pd
import yaml

from src.decoder.viterbi import viterbi
from src.integration.model_loader import load_trained_model
from src.evaluation import metrics
from src.evaluation.baseline import MostFrequentTagBaseline


def load_sentences(path):
    """Return [(sentence_id, [(word, tag), ...]), ...] in file order."""
    sentences, last_id = [], None
    with open(path, encoding="utf-8", newline="") as f:
        for row in csv.reader(f, delimiter="\t"):
            if not row or row[0] == "Sentence ID":
                continue
            sid, word, tag = row[0], row[1], row[2]
            if sid != last_id:
                sentences.append((sid, []))
                last_id = sid
            sentences[-1][1].append((word, tag))
    return sentences


def main(split, config_path="configs/config.yaml", model_dir="outputs/model"):
    cfg = yaml.safe_load(open(config_path, encoding="utf-8"))
    out_metrics = Path("outputs/metrics")
    out_cm = Path("outputs/confusion_matrix")
    out_metrics.mkdir(parents=True, exist_ok=True)
    out_cm.mkdir(parents=True, exist_ok=True)

    if split == "test":
        log = out_metrics / "test_run_log.txt"
        if log.exists():
            raise SystemExit(f"The test set was already evaluated ({log.read_text().strip()}). "
                             "Delete the log only if the group agrees to a rerun.")

    train = [s for _, s in load_sentences(cfg["paths"]["train"])]
    evals = load_sentences(cfg["paths"][split])
    model = load_trained_model(model_dir)
    best = json.loads((Path(model_dir) / "best_config.json").read_text(encoding="utf-8"))
    print(f"Model: alpha={model.alpha}, k={model.k}, |V|={len(model.vocab) - 1}, |T|={len(model.tags)}")
    print(f"Chosen on validation: {best}")

    ids = [sid for sid, sent in evals for _ in sent]
    words = [w for _, sent in evals for w, _ in sent]
    gold = [t for _, sent in evals for _, t in sent]
    known = [not model.is_unknown(w) for w in words]

    baseline = MostFrequentTagBaseline().fit(train)
    base_pred = [t for _, sent in evals for t in baseline.predict([w for w, _ in sent])]
    # Same baseline, but only words in the HMM vocabulary V count as known.
    # This separates the effect of the transition model from the effect of k.
    same_v_pred = [baseline.lexicon[w] if k else baseline.default_tag
                   for w, k in zip(words, known)]

    hmm_pred = []
    for _, sent in evals:
        tags = viterbi([w for w, _ in sent], model)
        if len(tags) != len(sent):
            raise ValueError("Decoder output is not aligned with the gold tokens")
        hmm_pred.extend(tags)

    results = {"HMM": metrics.evaluate(gold, hmm_pred, known),
               "Baseline": metrics.evaluate(gold, base_pred, known),
               "Baseline (same V)": metrics.evaluate(gold, same_v_pred, known)}

    summary = pd.DataFrame([{
        "System": name, "Accuracy": r["accuracy"], "Known accuracy": r["known_accuracy"],
        "Unknown accuracy": r["unknown_accuracy"], "Macro F1": r["macro_f1"],
        "Weighted F1": r["weighted_f1"], "Tokens": r["tokens"],
        "Known tokens": r["known_tokens"], "Unknown tokens": r["unknown_tokens"]}
        for name, r in results.items()])
    summary.round(4).to_csv(out_metrics / f"{split}_comparison.csv", index=False)
    for name, r in results.items():
        slug = name.lower().replace(" (same v)", "_same_v")
        r["per_tag"].round(4).to_csv(out_metrics / f"{split}_{slug}_per_tag.csv", index=False)

    counts, normed = metrics.confusion(gold, hmm_pred)
    counts.to_csv(out_cm / f"{split}_hmm_confusion_counts.csv")
    normed.round(4).to_csv(out_cm / f"{split}_hmm_confusion_rownorm.csv")
    metrics.plot_confusion(normed, out_cm / f"{split}_hmm_confusion_heatmap.png",
                           f"Row-normalised confusion matrix, HMM on the {split} set")
    top5 = metrics.top_confusions(counts)
    top5.round(4).to_csv(out_metrics / f"{split}_hmm_top5_confusions.csv", index=False)

    pd.DataFrame({"Sentence ID": ids, "Word": words, "Gold": gold, "HMM": hmm_pred,
                  "Baseline": base_pred, "Baseline same V": same_v_pred, "Known": known,
                  "HMM correct": [g == p for g, p in zip(gold, hmm_pred)]}
                 ).to_csv(out_metrics / f"{split}_predictions.tsv", sep="\t", index=False)

    if split == "test":
        (out_metrics / "test_run_log.txt").write_text(
            f"Test set evaluated once on {datetime.datetime.now():%Y-%m-%d %H:%M} "
            f"with alpha={model.alpha}, k={model.k}\n", encoding="utf-8")

    pd.set_option("display.width", 160)
    print("\n" + summary.round(4).to_string(index=False))
    print("\nTop 5 confusions (HMM):\n" + top5.round(4).to_string(index=False))
    print("\nPer-tag (HMM):\n" + results["HMM"]["per_tag"].round(3).to_string(index=False))
    print(f"\nFiles written to {out_metrics}/ and {out_cm}/ with prefix '{split}_'")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", choices=["validation", "test"], required=True)
    main(parser.parse_args().split)