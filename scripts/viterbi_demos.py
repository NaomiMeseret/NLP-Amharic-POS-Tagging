#!/usr/bin/env python3
"""Reproducible worked-example, underflow, and sentence tagging artifacts."""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.decoder.viterbi import viterbi_with_trace
from src.hmm.data import load_tsv
from src.hmm.model_io import load_model


def ref_decode(words, m):
    """Independent plain-Python reference using raw probabilities."""
    obs = [m.word_to_index(w) for w in words]
    n, T = len(obs), len(m.tags)
    V = [[-math.inf] * T for _ in range(n)]
    bp = [[-1] * T for _ in range(n)]
    for t in range(T): V[0][t] = math.log(float(m.pi[t])) + math.log(float(m.B[t, obs[0]]))
    for i in range(1, n):
        for t in range(T):
            candidates = [V[i-1][p] + math.log(float(m.A[p,t])) for p in range(T)]
            bp[i][t] = max(range(T), key=lambda p: candidates[p])
            V[i][t] = candidates[bp[i][t]] + math.log(float(m.B[t, obs[i]]))
    path = [max(range(T), key=lambda t: V[-1][t])]
    for i in range(n-1, 0, -1): path.append(bp[i][path[-1]])
    path.reverse()
    return np.asarray(V), np.asarray(bp), path, V[-1][path[-1]]


def worked(m, out, words_arg=None, sentence_file=None):
    sents = load_tsv("data/processed/train/train.tsv")
    if words_arg:
        words = words_arg.split()
        reason = "Provided with --words"
    elif sentence_file:
        words = Path(sentence_file).read_text(encoding="utf-8").split()
        reason = f"Provided with --sentence-file {sentence_file}"
    else:
        punctuation = {"።", "፣", "፤", "!", "?", "."}
        chosen = next((s for s in sents if len(s) == 4
                       and all(w in m.word_index for w, _ in s)
                       and s[0][0] not in punctuation and s[-1][0] in punctuation), None)
        if chosen is not None:
            reason = "First four-token WIC training sentence with every token in saved-model vocabulary, no leading punctuation, and sentence-final punctuation; gold labels are not used in decoding"
        else:
            eligible = [s for s in sents if all(w in m.word_index for w, _ in s)]
            if not eligible: raise RuntimeError("No training sentence has every token in model vocabulary")
            chosen = min(eligible, key=lambda s: len(s))
            reason = f"No eligible four-token sentence exists; shortest all-known training sentence selected (length {len(chosen)})"
        words = [w for w, _ in chosen]
    if not words: raise ValueError("Worked example requires a non-empty sentence")
    r = viterbi_with_trace(words, m)
    Vr, bpr, pathr, score = ref_decode(words, m)
    assert np.allclose(r.V, Vr, rtol=0, atol=1e-12)
    assert np.array_equal(r.backpointers, bpr) and r.tag_indices == pathr and abs(r.log_prob-score) < 1e-12
    out.mkdir(parents=True, exist_ok=True)
    csv_path = out / "worked_example.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f); w.writerow(["section", "position", "tag", "value"])
        for i, word in enumerate(words): w.writerow(["observation", i+1, word, f"index={r.observation_indices[i]};unk={r.unk_mask[i]}"])
        for t, tag in enumerate(m.tags):
            w.writerow(["pi", "", tag, f"{m.pi[t]:.17g};log={m.log_pi[t]:.17g}"])
            for i, word in enumerate(words): w.writerow([f"emission:{i+1}:{word}", "", tag, f"{m.B[t,r.observation_indices[i]]:.17g};log={m.log_B[t,r.observation_indices[i]]:.17g}"])
            for i in range(len(words)): w.writerow([f"V:{i+1}", "", tag, f"{r.V[i,t]:.17g}"])
        for p, prev_tag in enumerate(m.tags):
            for t, tag in enumerate(m.tags):
                w.writerow(["transition", prev_tag, tag, f"{m.A[p,t]:.17g};log={m.log_A[p,t]:.17g}"])
        for i in range(1, len(words)):
            for t, tag in enumerate(m.tags):
                for p, prev_tag in enumerate(m.tags):
                    candidate = r.V[i-1,p] + m.log_A[p,t]
                    w.writerow([f"recursion:{i+1}", prev_tag, tag,
                                f"candidate={candidate:.17g};emission={m.log_B[t,r.observation_indices[i]]:.17g};total={candidate+m.log_B[t,r.observation_indices[i]]:.17g};selected={p == r.backpointers[i,t]}"])
        for i in range(len(words)):
            for t, tag in enumerate(m.tags): w.writerow(["backpointer", i+1, tag, "-" if i == 0 else m.tags[r.backpointers[i,t]]])
    path_math=[]
    for i,t in enumerate(r.tag_indices):
        if i == 0: expr=f"V_1({m.tags[t]}) = log(pi) + log(B) = {m.log_pi[t]:.17g} + {m.log_B[t,r.observation_indices[i]]:.17g} = {r.V[i,t]:.17g}"
        else:
            p=r.tag_indices[i-1]; expr=f"V_{i+1}({m.tags[t]}) = V_{i}({m.tags[p]}) + logA + logB = {r.V[i-1,p]:.17g} + {m.log_A[p,t]:.17g} + {m.log_B[t,r.observation_indices[i]]:.17g} = {r.V[i,t]:.17g}"
        path_math.append(expr)
    md=["# Worked Viterbi example", "", f"Selection: {reason}", f"Sentence: {' '.join(words)}", f"Token count: {len(words)}", f"Indices: {r.observation_indices}; UNK: {r.unk_mask}", "", "The CSV contains the complete π vector, the full A matrix, B values for each observation, every predecessor candidate at each recursion step, and every V/backpointer entry. Probabilities are the saved model's raw values; the decoder scores in log space.", "", f"Best joint log probability: {r.log_prob:.12f}", f"Tags: {' '.join(r.tags)}", f"Final argmax: {m.tags[r.tag_indices[-1]]}", f"Backtracking: {' ← '.join(m.tags[i] for i in reversed(r.tag_indices))}", "", "## V matrix (rows are positions, columns follow the saved tag inventory)", "", "```text", str(np.round(r.V,6)), "```", "", "## Complete backpointer matrix (same column order; START has no predecessor)", "", "```text", str(np.array([[ '-' if i==0 else m.tags[x] for x in row] for i,row in enumerate(r.backpointers)])), "```", "", f"Complete parameter and recursion tables: `{csv_path.name}`", "", "## Chosen-path arithmetic", ""] + [f"- `{x}`" for x in path_math]
    (out/"worked_example.md").write_text("\n".join(md)+"\n",encoding="utf-8")


def path_prob(words, r, m):
    raw=float(m.pi[r.tag_indices[0]])*float(m.B[r.tag_indices[0],r.observation_indices[0]])
    logs=float(m.log_pi[r.tag_indices[0]]+m.log_B[r.tag_indices[0],r.observation_indices[0]])
    for i in range(1,len(words)):
        p,t=r.tag_indices[i-1],r.tag_indices[i]; o=r.observation_indices[i]
        raw*=float(m.A[p,t])*float(m.B[t,o]); logs+=float(m.log_A[p,t]+m.log_B[t,o])
    assert math.isclose(logs,r.log_prob,rel_tol=1e-9,abs_tol=1e-9)
    return raw, logs


def underflow(m,out):
    ss=load_tsv("data/processed/test/test.tsv"); longest=max(ss,key=len); words=[w for w,_ in longest]
    r=viterbi_with_trace(words,m); raw,logs=path_prob(words,r,m)
    rows=[("Longest genuine test sentence",len(words),raw,r.log_prob)]
    train=load_tsv("data/processed/train/train.tsv"); longest_train=max(train,key=len); train_words=[w for w,_ in longest_train]
    train_trace=viterbi_with_trace(train_words,m); train_raw,train_logs=path_prob(train_words,train_trace,m)
    rows.append(("Longest genuine WIC training sentence (not test data)",len(train_words),train_raw,train_trace.log_prob))
    text=["Quantity: Viterbi best-path joint probability P(W,T*) = pi(t1) * B(t1,w1) * product_i[A(t(i-1),ti) * B(ti,wi)]. This is not the observation marginal P(W).", "", "Longest genuine test sentence",f"Length: {len(words)}",f"Raw best-path joint product: {raw:.17g}",f"Finite log score: {r.log_prob:.17g}",f"exp(log score): {math.exp(r.log_prob):.17g}",f"Independent sum of path logs: {logs:.17g}",f"Underflow: {raw == 0.0}", "", "Longest genuine WIC training sentence (authentic corpus sentence, not held-out test data)",f"Length: {len(train_words)}",f"Raw best-path joint product: {train_raw:.17g}",f"Finite log score: {train_trace.log_prob:.17g}",f"exp(log score): {math.exp(train_trace.log_prob):.17g}",f"Independent sum of path logs: {train_logs:.17g}",f"Underflow: {train_raw == 0.0}", "The authentic training sentence demonstrates raw-product underflow. No available held-out test sentence underflows (the longest has 74 tokens), so the assignment's literal requirement for an underflowing test sentence remains unmet and needs instructor clarification."]
    lines=["part\tn\traw_product\texp(log_prob)\tlog_prob\tlog10_equivalent"]
    for label,n,raw,lp in rows: lines.append(f"{label}\t{n}\t{raw:.17g}\t{math.exp(lp):.17g}\t{lp:.17g}\t{lp/math.log(10):.17g}")
    (out/"underflow_demo.txt").write_text("\n".join(text+["",*lines])+"\n",encoding="utf-8")
    (out/"underflow_demo.md").write_text("# Underflow demonstration\n\n"+"\n".join(f"- {x}" for x in text)+"\n\n```text\n"+"\n".join(lines)+"\n```\n",encoding="utf-8")


def tag_sentences(m,out,input_file=None,json_file=None):
    if json_file:
        data=json.loads(Path(json_file).read_text(encoding="utf-8"))
        examples=[]
        for item in data:
            words=item["tokens"]
            if not isinstance(words,list) or any(not isinstance(word,str) for word in words):
                raise ValueError("Each JSON example must contain a tokens array of strings")
            if any(key in item for key in ("unk_flags", "mapped_to_unk_words", "unk_details")):
                expected_flags=[m.word_to_index(word)==m.unk_index for word in words]
                disagreements=[]
                if "unk_flags" in item and item["unk_flags"] != expected_flags:
                    for i,(word,actual,expected) in enumerate(zip(words,item["unk_flags"],expected_flags)):
                        if actual != expected:
                            disagreements.append(f"token[{i}] {word!r}: unk_flags={actual}, model_mapped_to_unk={expected}")
                    if len(item["unk_flags"]) != len(words):
                        disagreements.append(f"unk_flags length {len(item['unk_flags'])} != token count {len(words)}")
                expected_words=[word for word,flag in zip(words,expected_flags) if flag]
                if "mapped_to_unk_words" in item and item["mapped_to_unk_words"] != expected_words:
                    disagreements.append(f"mapped_to_unk_words={item['mapped_to_unk_words']!r}, model_mapped_to_unk_words={expected_words!r}")
                if "unk_details" in item:
                    detail_words=[detail.get("word") for detail in item["unk_details"]]
                    if detail_words != expected_words:
                        disagreements.append(f"unk_details words={detail_words!r}, model_mapped_to_unk_words={expected_words!r}")
                if disagreements:
                    print(f"WARNING: saved-model UNK metadata disagreement in {item.get('article_id','')} #{item.get('sentence_id','')}: " + "; ".join(disagreements))
            label=f"{item.get('article_id','')} #{item.get('sentence_id','')}".strip()
            examples.append((label,words,item))
    elif input_file:
        lines=[x.strip() for x in Path(input_file).read_text(encoding="utf-8").splitlines() if x.strip()]
        examples=[(str(i),line.split(),{}) for i,line in enumerate(lines,1)]
    else:
        print("Usage: python3 scripts/viterbi_demos.py tag-sentences --json FILE (preserves token boundaries) or --input FILE")
        return
    rows=[]; md=["# Tagged sentences", ""]
    for si,(label,words,item) in enumerate(examples,1):
        r=viterbi_with_trace(words,m)
        sentence_text=item.get("raw_text", " ".join(words))
        md += [f"## Sentence {si}: {label}","",f"**Sentence:** {sentence_text}",
               f"**Token boundaries:** `{json.dumps(words, ensure_ascii=False)}`","",
               "| Word | Predicted tag | Is_UNK |","|---|---|---|"]
        for word,tag,unk in zip(words,r.tags,r.unk_mask):
            rows.append([si,word,tag,unk]); md.append(f"| {word}{' `<UNK>`' if unk else ''} | {tag} | {unk} |")
        if item.get("gold_tags") is not None:
            md.append("")
            md.append(f"Gold tags: {' '.join(item['gold_tags'])}")
            md.append(f"Predicted tags: {' '.join(r.tags)}")
            if len(item["gold_tags"]) != len(r.tags):
                raise ValueError(f"Gold tag count does not match token count in example {si}")
        md.append("")
    out.mkdir(parents=True,exist_ok=True)
    with (out/"tagged_sentences.tsv").open("w",encoding="utf-8",newline="") as f:
        w=csv.writer(f,delimiter="\t"); w.writerow(["Sentence ID","Word","Predicted tag","Is_UNK"]); w.writerows(rows)
    (out/"tagged_sentences.md").write_text("\n".join(md),encoding="utf-8")
    if not any(r[3] for r in rows): print("WARNING: no input sentence contains an UNK word")
    if len(examples)<3: print("WARNING: fewer than 3 sentences were provided")


def main():
    if hasattr(sys.stdout,"reconfigure"):
        try: sys.stdout.reconfigure(encoding="utf-8")
        except (ValueError, OSError): pass
    p=argparse.ArgumentParser(); p.add_argument("command",choices=["worked-example","underflow","tag-sentences","all"])
    p.add_argument("--model-dir",default="outputs/model"); p.add_argument("--output-dir",default="outputs/viterbi")
    p.add_argument("--words"); p.add_argument("--sentence-file"); p.add_argument("--input"); p.add_argument("--json")
    a=p.parse_args(); m=load_model(a.model_dir); out=Path(a.output_dir)
    if a.command in ("worked-example","all"): worked(m,out,a.words,a.sentence_file)
    if a.command in ("underflow","all"): underflow(m,out)
    if a.command=="tag-sentences": tag_sentences(m,out,a.input,a.json)
    if a.command=="all": print("tag-sentences skipped: provide a separate input file with the tag-sentences command")


if __name__=="__main__": main()
