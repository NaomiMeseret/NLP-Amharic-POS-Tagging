# Amharic POS Tagger with HMM and Viterbi

**Project specification summary — December 2026**

## Project description

This group project builds a supervised, first-order Hidden Markov Model (HMM) part-of-speech tagger for Amharic. The model is trained on the annotated WIC corpus, decodes sentences with a Viterbi algorithm implemented from scratch, and is intended to tag unannotated text from the GPAC corpus.

Part-of-speech tagging assigns each word a grammatical category, such as noun, verb, adjective, or punctuation, using the word and its context. In this HMM, POS tags are the hidden states and word tokens are the observations. The model estimates three parameter sets from labeled sentences using maximum-likelihood relative-frequency counts:

- **π (initial distribution):** probability of each tag at the beginning of a sentence.
- **A (transition probabilities):** probability of a tag given the preceding tag.
- **B (emission probabilities):** probability of a word given its tag.

The decoder uses the HMM probabilities to find the most likely tag sequence for each sentence. Smoothing handles unseen events, and words outside the effective training vocabulary map to `<UNK>`. Forward–Backward and Baum–Welch are outside this project’s scope; the project is supervised and does not train an HMM from untagged text.

## Learning objectives

By completing the assignment, students practice how to:

1. Define POS tagging and explain why it is useful for downstream natural-language processing.
2. Describe a first-order HMM, including its states, observations, π, A, B, the Markov assumption, and the output-independence assumption.
3. Convert a vertical-format corpus into sentence-level word and tag sequences while preserving sentence and article boundaries.
4. Estimate π, A, and B from counts and smooth probabilities for unseen events.
5. Implement Viterbi in log space with backpointers and trace the algorithm by hand on a short sentence.
6. Evaluate a tagger with accuracy, per-tag precision, recall and F1, macro and weighted F1, and a confusion matrix.
7. Apply a tagger to out-of-domain text and analyze the causes of its errors.

## Assignment workflow

The complete assignment proceeds in this order:

1. **Preprocess WIC:** inspect the vertical corpus, preserve the original WIC tags and punctuation, record malformed rows, tokenize consistently, and split by article into training, validation, and test subsets.
2. **Estimate HMM parameters:** count initial tags, within-sentence tag transitions, and tag-word emissions on training data; apply add-α smoothing and handle rare and unknown words.
3. **Implement Viterbi:** decode in log space, use backpointers, and provide a toy-HMM check, worked example, and underflow demonstration.
4. **Integrate the tagger:** load the saved model, tokenize user text, predict one tag per token, and mark unknown words.
5. **Evaluate on WIC:** compare the HMM and a most-frequent-tag baseline on held-out test data using the assignment metrics.
6. **Apply to GPAC:** tag selected unannotated GPAC sentences and evaluate a separately annotated sample.
7. **Analyze errors:** examine WIC and GPAC errors and recommend improvements.

The test set is held out from parameter and hyperparameter selection. Validation data is used to select the smoothing value α and rare-word cutoff k.

## Repository structure

| Path | Purpose |
|---|---|
| `configs/config.yaml` | Corpus paths, seed, split proportions, and α/k candidates |
| `data/raw/wic/wic.vert` | Original WIC vertical corpus; supply locally |
| `src/preprocessing/` | WIC parser, shared tokenizer, article splitter, TSV exporter, and statistics |
| `src/hmm/` | HMM estimation, validation tuning, and model persistence |
| `src/decoder/viterbi.py` | Log-space Viterbi decoder |
| `src/integration/` | Model loader, sentence-tagging API, and Streamlit interface |
| `scripts/run_all.py` | Rebuild preprocessing, validation tuning, model, and available demonstrations |
| `scripts/run_demo.py` | Generate the integrated tagger demonstration TSV |
| `scripts/viterbi_demos.py` | Generate worked-example and underflow artifacts |
| `data/processed/` | Generated train, validation, and test TSV files |
| `outputs/model/` | Saved HMM probabilities, tags, vocabulary, and parameter tables |
| `outputs/metrics/` | Validation tuning results |
| `outputs/demonstrations/`, `outputs/viterbi/` | Generated tagger and decoder examples |
| `reports/` | Generated corpus summary, tag inventory, split check, and preprocessing log |

## Setup

Use Python 3.10 or later. From the repository root, install dependencies:

```powershell
python -m pip install -r requirements.txt
```

Place the original WIC corpus at `data/raw/wic/wic.vert`. The raw corpus is read but not modified. To use another location, change `paths.raw_corpus` in `configs/config.yaml`.

## Rebuild the implemented pipeline

From the repository root, run:

```powershell
python scripts/run_all.py
```

This command parses WIC, writes the article-level train/validation/test splits and preprocessing statistics, checks for article overlap, searches the configured α and k values on validation data, saves the selected HMM, and regenerates the available tagger and Viterbi demonstrations. It does not use the test set to select settings.

Important generated files include:

- `data/processed/train/train.tsv`, `data/processed/validation/validation.tsv`, `data/processed/test/test.tsv`: one token per row, with sentence ID, word, and POS tag.
- `data/interim/parsing_errors.json`: recovered and dropped malformed input rows.
- `reports/dataset_summary.csv`, `reports/tag_inventory.csv`, and `reports/split_check.json`.
- `outputs/metrics/validation_grid.csv`: validation accuracy for each configured α/k pair.
- `outputs/model/`: selected model and parameter tables.
- `outputs/demonstrations/tagger_demo.tsv` and `outputs/viterbi/`: generated demonstrations.

The current `run_all.py` covers preprocessing, validation selection, model saving, and these demonstrations. The assignment’s WIC test evaluation, GPAC application/manual evaluation, and final error analysis are separate deliverables; this command does not generate those results.

## Tokenization and unknown words

`src/preprocessing/tokenizer.py` is the shared free-text tokenizer used by the integrated tagger. It preserves Ethiopic abbreviations containing a period or slash, decimal and grouped numbers such as `3.5` and `1,000`, and ellipses such as `...`. Other punctuation is emitted as its own token. If a model vocabulary is provided, the tokenizer greedily merges the longest matching multiword expression. Punctuation tokens in the WIC corpus retain their original POS tags.

The estimator pools training words at or below the selected frequency cutoff k into `<UNK>`. At prediction time, words outside the resulting model vocabulary are scored as `<UNK>` and shown with an unknown status by the detailed tagging interface.

## Use the tagger

The saved model must exist under `outputs/model/`. To regenerate the included example tags:

```powershell
python -m scripts.run_demo
```

To launch the interactive Streamlit application:

```powershell
python -m streamlit run src/integration/streamlit_app.py
```

The application displays tokens with their predicted tags and known/unknown status, and offers a TSV download. The tagging functions are also available from Python:

```python
from src.integration.model_loader import load_trained_model
from src.integration.tagger import tag_sentence, tag_sentence_detailed

model = load_trained_model("outputs/model")
tagged = tag_sentence("Input sentence here", model)
details = tag_sentence_detailed("Input sentence here", model)
```

`tag_sentence` returns `(token, predicted_tag)` pairs. `tag_sentence_detailed` also reports whether each token is known or mapped to `<UNK>`.
