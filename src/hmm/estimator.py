"""Task 2: supervised first-order HMM estimation by relative frequency.

Counts are taken on the TRAINING set only. Transitions are counted inside a
sentence, never across two sentences.

Formulas (add-alpha smoothing, |T| tags, |V| known words + 1 slot for <UNK>):
    pi(t)      = (C(start=t)  + a) / (C(sentences) + a*|T|)
    A(t'->t)   = (C(t', t)    + a) / (C(t', .)     + a*|T|)
    B(t, w)    = (C(t, w)     + a) / (C(t)         + a*(|V| + 1))
With a = 0 these reduce to the plain relative-frequency formulas.
"""
from collections import Counter
from dataclasses import dataclass

import numpy as np

UNK = "<UNK>"


def build_vocab(train_sentences, k):
    """Known vocabulary V: training words with frequency > k (UNK excluded)."""
    freq = Counter(w for s in train_sentences for w, _ in s)
    return sorted(w for w, c in freq.items() if c > k)


@dataclass
class HMMModel:
    tags: list            # tag list, row/column order of pi, A, B
    vocab: list           # V (known words) followed by UNK as the LAST entry
    pi: np.ndarray        # (T,)
    A: np.ndarray         # (T, T)  A[i, j] = P(tag j | previous tag i)
    B: np.ndarray         # (T, |V|+1)  B[i, w] = P(word w | tag i)
    alpha: float
    k: int

    def __post_init__(self):
        self.tag_index = {t: i for i, t in enumerate(self.tags)}
        self.word_index = {w: i for i, w in enumerate(self.vocab)}
        self.unk_index = self.word_index[UNK]

    def word_to_index(self, word):
        """Any word not in V is mapped to <UNK>."""
        return self.word_index.get(word, self.unk_index)

    def is_unknown(self, word):
        return word not in self.word_index or word == UNK

    @property
    def log_pi(self):
        return np.log(self.pi)

    @property
    def log_A(self):
        return np.log(self.A)

    @property
    def log_B(self):
        return np.log(self.B)


def count(train_sentences, tags, known_words):
    """Raw counts. Returns (init, trans, emit, tag_total, n_sentences)."""
    tag_index = {t: i for i, t in enumerate(tags)}
    known = set(known_words)
    word_index = {w: i for i, w in enumerate(list(known_words) + [UNK])}
    T, W = len(tags), len(word_index)
    init = np.zeros(T)
    trans = np.zeros((T, T))
    emit = np.zeros((T, W))
    for sent in train_sentences:
        if not sent:
            continue
        init[tag_index[sent[0][1]]] += 1
        prev = None
        for word, tag in sent:
            ti = tag_index[tag]
            emit[ti, word_index[word if word in known else UNK]] += 1
            if prev is not None:          # only inside the sentence
                trans[prev, ti] += 1
            prev = ti
    return init, trans, emit, len([s for s in train_sentences if s])


def estimate(train_sentences, k=1, alpha=0.1, tags=None):
    """Build a smoothed HMMModel from training sentences only."""
    if tags is None:
        tags = sorted({t for s in train_sentences for _, t in s})
    known = build_vocab(train_sentences, k)
    init, trans, emit, n_sent = count(train_sentences, tags, known)
    T, V1 = len(tags), len(known) + 1       # |V| + 1 for <UNK>

    pi = (init + alpha) / (n_sent + alpha * T)
    A = (trans + alpha) / (trans.sum(axis=1, keepdims=True) + alpha * T)
    B = (emit + alpha) / (emit.sum(axis=1, keepdims=True) + alpha * V1)
    return HMMModel(tags, known + [UNK], pi, A, B, alpha, k)
