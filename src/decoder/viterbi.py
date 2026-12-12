"""First-order HMM Viterbi decoding in log space.

Input is one already-tokenized sentence (a sequence of strings); each call
decodes exactly one sentence and does no text normalization or punctuation
processing. OOV words are looked up through ``model.word_to_index``. The trace
UNK mask is true exactly when that lookup returns the model's UNK index,
including for a literal ``"<UNK>"`` token. Ties choose the lowest tag index
(NumPy argmax behavior). There is no EOS state or terminal transition. Empty
input returns an empty trace. Invalid input raises TypeError; inconsistent
models or non-finite best path scores raise ValueError.

Time complexity is O(n*T^2). The score and backpointer tables use O(n*T)
memory, and each recurrence step uses O(T) auxiliary working memory. This
excludes the model parameters, including its O(T^2) transition matrix.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Sequence

import numpy as np

if TYPE_CHECKING:
    from src.hmm.estimator import HMMModel


@dataclass
class ViterbiResult:
    """Decoded path and dynamic-programming trace."""

    tags: list[str]
    tag_indices: list[int]
    log_prob: float
    observation_indices: list[int]
    unk_mask: list[bool]
    V: np.ndarray
    backpointers: np.ndarray


def _validate_model(model: object) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray]:
    tags = model.tags
    vocab = model.vocab
    log_pi = np.asarray(model.log_pi, dtype=np.float64)
    log_A = np.asarray(model.log_A, dtype=np.float64)
    log_B = np.asarray(model.log_B, dtype=np.float64)
    T = len(tags)
    if log_pi.shape != (T,) or log_A.shape != (T, T) or log_B.ndim != 2 or log_B.shape != (T, len(vocab)):
        raise ValueError("Inconsistent HMM model shapes for tags, vocabulary, and log probabilities")
    if not hasattr(model, "unk_index"):
        raise ValueError("Model must expose unk_index for UNK trace reporting")
    return tags, log_pi, log_A, log_B


def _initialise(V: np.ndarray, log_pi: np.ndarray, log_B: np.ndarray, obs: int) -> None:
    """Step 1: initialise scores for the first observation."""
    V[0] = log_pi + log_B[:, obs]


def _recurse(previous: np.ndarray, current: np.ndarray, bp_row: np.ndarray,
             log_A: np.ndarray, log_B: np.ndarray, obs: int) -> None:
    """Step 2: score transitions using O(T) temporary working memory."""
    for destination in range(len(previous)):
        candidate_scores = previous + log_A[:, destination]
        predecessor = int(candidate_scores.argmax())
        bp_row[destination] = predecessor
        current[destination] = candidate_scores[predecessor] + log_B[destination, obs]


def _terminate_and_backtrack(V: np.ndarray, bp: np.ndarray) -> list[int]:
    """Steps 3–4: select the final state and recover its best path."""
    path = [int(V[-1].argmax())]
    for i in range(len(V) - 1, 0, -1):
        path.append(int(bp[i, path[-1]]))
    path.reverse()
    return path


def viterbi_with_trace(words: Sequence[str], model: HMMModel) -> ViterbiResult:
    """Decode one sentence and return its tags, score, and DP trace.

    ``words`` must be an already-tokenized sequence of strings. A literal
    ``"<UNK>"`` is treated as the model's UNK observation, just like any OOV.
    """
    if isinstance(words, str) or not isinstance(words, Sequence):
        raise TypeError("words must be a sequence of token strings, not a string")
    if any(not isinstance(word, str) for word in words):
        raise TypeError("every input word must be a string")
    tags, log_pi, log_A, log_B = _validate_model(model)
    if len(words) == 0:
        return ViterbiResult([], [], 0.0, [], [], np.empty((0, len(tags)), dtype=np.float64),
                             np.empty((0, len(tags)), dtype=np.int64))

    obs = [int(model.word_to_index(word)) for word in words]
    unk_mask = [index == int(model.unk_index) for index in obs]
    n, T = len(obs), len(tags)
    V = np.empty((n, T), dtype=np.float64)
    bp = np.full((n, T), -1, dtype=np.int64)

    # Step 1: initialisation.
    _initialise(V, log_pi, log_B, obs[0])
    # Step 2: recursion and backpointer storage.
    for i in range(1, n):
        _recurse(V[i - 1], V[i], bp[i], log_A, log_B, obs[i])
    # Step 3: termination, then Step 4: backtracking.
    path = _terminate_and_backtrack(V, bp)
    score = float(V[-1, path[-1]])
    if not np.isfinite(score):
        raise ValueError("Best Viterbi path has a non-finite log probability")
    return ViterbiResult([tags[j] for j in path], path, score, obs, unk_mask, V, bp)


def viterbi(words: Sequence[str], model: HMMModel) -> list[str]:
    """Return the most likely POS tag for each token in one sentence."""
    return viterbi_with_trace(words, model).tags
