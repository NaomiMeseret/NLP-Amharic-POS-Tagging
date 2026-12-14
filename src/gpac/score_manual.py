#!/usr/bin/env python3
"""Score the model on the manually tagged GPAC sample (Task 6, step 5).

Usage (from the repo root):
    python src/gpac/score_manual.py
    python src/gpac/score_manual.py --manual outputs/gpac/manual/manual_annotation.tsv \
        --tagged outputs/gpac/gpac_tagged.tsv --out outputs/gpac/manual

Expected input
--------------
The manual TSV needs: a sentence id column, a word column, and a gold tag column
(a column whose name contains "gold", "manual" or "true"). If it also has a
predicted-tag column (name contains "pred"), that is used directly. Otherwise
predictions are taken from the automatic output (gpac_tagged.tsv) by matching
sentence id and token position, and the words are checked to be identical.

Outputs (in --out, kept separate from the automatic application output)
-------------------------------------------------------------------
    manual_metrics_summary.csv   accuracy, macro F1, weighted F1, counts
    manual_per_tag_metrics.csv   precision / recall / F1 / support per tag
    manual_confusion_matrix.csv  raw counts, rows = gold, columns = predicted
    manual_errors.tsv            every wrong token with its sentence (for Task 7)

Only scikit-learn metrics are used, as the project rules allow.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support)


def norm(col: str) -> str:
    return col.strip().lower().replace(" ", "_")


def find_col(df, keys, label, required=True):
    for c in df.columns:
        if any(k in norm(c) for k in keys):
            return c
    if required:
        sys.exit(f"Could not find the {label} column. Columns present: {list(df.columns)}")
    return None


def read_tsv(path):
    df = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False,
                     comment=None, skip_blank_lines=True)
    df.columns = [c.strip() for c in df.columns]
    for c in df.columns:
        df[c] = df[c].str.strip()
    return df[(df.iloc[:, 0] != "") | (df.iloc[:, 1] != "")].reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manual", default="outputs/gpac/manual/manual_annotation.tsv")
    ap.add_argument("--tagged", default="outputs/gpac/gpac_tagged.tsv")
    ap.add_argument("--out", default="outputs/gpac/manual")
    args = ap.parse_args()

    man = read_tsv(args.manual)
    sid = find_col(man, ["sentence"], "sentence id")
    word = find_col(man, ["word", "token"], "word")
    gold = find_col(man, ["gold", "manual", "true"], "gold tag")
    pred = find_col(man, ["pred"], "predicted tag", required=False)

    df = pd.DataFrame({"sentence_id": man[sid], "word": man[word], "gold": man[gold]})
    df["pos"] = df.groupby("sentence_id").cumcount()

    if pred is not None:
        df["pred"] = man[pred]
    else:
        auto = read_tsv(args.tagged)
        a_sid = find_col(auto, ["sentence"], "sentence id (tagged file)")
        a_word = find_col(auto, ["word", "token"], "word (tagged file)")
        a_pred = find_col(auto, ["pred"], "predicted tag (tagged file)")
        a = pd.DataFrame({"sentence_id": auto[a_sid], "a_word": auto[a_word],
                          "pred": auto[a_pred]})
        a["pos"] = a.groupby("sentence_id").cumcount()
        df = df.merge(a, on=["sentence_id", "pos"], how="left")
        missing = df["pred"].isna().sum()
        if missing:
            sys.exit(f"{missing} manual tokens have no match in {args.tagged}. "
                     "Check that sentence ids and tokenisation are the same.")
        bad = df[df["word"] != df["a_word"]]
        if len(bad):
            print(bad.head(10).to_string())
            sys.exit(f"{len(bad)} tokens differ between the manual and automatic files. "
                     "Both must use the same tokenizer.")

    # Drop tokens that were not annotated yet
    unlabeled = (df["gold"] == "").sum()
    if unlabeled:
        print(f"Warning: {unlabeled} tokens have an empty gold tag and are skipped.")
        df = df[df["gold"] != ""]

    y_true, y_pred = df["gold"].tolist(), df["pred"].tolist()
    gold_tags = sorted(set(y_true))
    all_tags = sorted(set(y_true) | set(y_pred))

    acc = accuracy_score(y_true, y_pred)
    macro_all = f1_score(y_true, y_pred, labels=all_tags, average="macro", zero_division=0)
    macro_gold = f1_score(y_true, y_pred, labels=gold_tags, average="macro", zero_division=0)
    weighted = f1_score(y_true, y_pred, labels=all_tags, average="weighted", zero_division=0)

    p, r, f, s = precision_recall_fscore_support(
        y_true, y_pred, labels=all_tags, zero_division=0)
    per_tag = pd.DataFrame({"tag": all_tags, "precision": p, "recall": r,
                            "f1": f, "support": s})

    cm = pd.DataFrame(confusion_matrix(y_true, y_pred, labels=all_tags),
                      index=all_tags, columns=all_tags)

    errors = df[df["gold"] != df["pred"]].copy()
    ctx = df.groupby("sentence_id")["word"].apply(" ".join).rename("sentence")
    errors = errors.join(ctx, on="sentence_id")[
        ["sentence_id", "pos", "word", "gold", "pred", "sentence"]]

    summary = pd.DataFrame([
        ("sentences", df["sentence_id"].nunique()),
        ("tokens", len(df)),
        ("correct", int((df["gold"] == df["pred"]).sum())),
        ("errors", len(errors)),
        ("accuracy", round(acc, 4)),
        ("macro_f1_all_tags", round(macro_all, 4)),
        ("macro_f1_gold_tags_only", round(macro_gold, 4)),
        ("weighted_f1", round(weighted, 4)),
        ("tags_in_gold", len(gold_tags)),
        ("tags_only_predicted", len(set(all_tags) - set(gold_tags))),
    ], columns=["metric", "value"])

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out / "manual_metrics_summary.csv", index=False)
    per_tag.to_csv(out / "manual_per_tag_metrics.csv", index=False)
    cm.to_csv(out / "manual_confusion_matrix.csv")
    errors.to_csv(out / "manual_errors.tsv", sep="\t", index=False)

    print(summary.to_string(index=False))
    print("\nPer-tag metrics:")
    print(per_tag.round(3).to_string(index=False))
    print(f"\nSaved 4 files to {out}/")
    print("Note: with only ~20 sentences many tags have very small support, "
          "so macro F1 is noisy. Report both macro F1 variants and the support.")


if __name__ == "__main__":
    main()