import itertools
import math
from types import SimpleNamespace

import numpy as np
import pytest

from src.decoder.viterbi import viterbi, viterbi_with_trace
from src.hmm.estimator import HMMModel
from src.hmm.model_io import load_model


def model(pi, A, B, tags=None, vocab=None):
    tags = tags or [f"T{i}" for i in range(len(pi))]
    vocab = vocab or ["a", "b", "c", "<UNK>"]
    return HMMModel(tags, vocab, np.array(pi, float), np.array(A, float),
                    np.array(B, float), 0.1, 0)


def brute(m, words):
    ids = [m.word_to_index(w) for w in words]
    scores = []
    for path in itertools.product(range(len(m.tags)), repeat=len(words)):
        score = np.log(m.pi[path[0]]) + np.log(m.B[path[0], ids[0]])
        for i in range(1, len(words)):
            score += np.log(m.A[path[i - 1], path[i]]) + np.log(m.B[path[i], ids[i]])
        scores.append((float(score), path))
    return max(scores, key=lambda x: x[0])


def raw_path_log_probability(m, words, path):
    """Independently score a path from raw pi/A/B probabilities."""
    observations = [m.word_to_index(word) for word in words]
    factors = [m.pi[path[0]], m.B[path[0], observations[0]]]
    for i in range(1, len(path)):
        factors.extend((m.A[path[i - 1], path[i]], m.B[path[i], observations[i]]))
    if any(probability == 0 for probability in factors):
        return -math.inf
    return sum(math.log(float(probability)) for probability in factors)


def test_seeded_models_match_exhaustive_search():
    for seed in range(5):
        rng = np.random.default_rng(seed)
        T, W = 3 + seed % 2, 5
        m = model(rng.random(T), rng.random((T, T)), rng.random((T, W)),
                  vocab=["a", "b", "c", "d", "<UNK>"])
        m.pi /= m.pi.sum(); m.A /= m.A.sum(axis=1, keepdims=True); m.B /= m.B.sum(axis=1, keepdims=True)
        for n in range(1, 6):
            words = ["abcd"[i % 4] for i in range(n)]
            result = viterbi_with_trace(words, m)
            expected_score, expected_path = brute(m, words)
            assert result.log_prob == pytest.approx(expected_score)
            assert tuple(result.tag_indices) == expected_path
            returned_path_score = raw_path_log_probability(m, words, result.tag_indices)
            assert result.log_prob == pytest.approx(returned_path_score)


def test_raw_path_score_handles_zero_probability():
    m = model([0.0, 1.0], [[0.5, 0.5], [0.5, 0.5]], np.full((2, 4), 0.25))
    assert raw_path_log_probability(m, ["a"], [0]) == -math.inf


def test_hand_computed_trace_and_single_token():
    m = model([0.6, 0.4], [[0.7, 0.3], [0.2, 0.8]],
              [[0.5, 0.4, 0.05, 0.05], [0.1, 0.6, 0.2, 0.1]],
              tags=["N", "V"])
    r = viterbi_with_trace(["a", "b"], m)
    assert np.allclose(r.V, [[np.log(.3), np.log(.04)],
                             [np.log(.3*.7*.4), np.log(.3*.3*.6)]])
    assert r.backpointers.tolist() == [[-1, -1], [0, 0]]
    assert r.tags == ["N", "N"]
    one = viterbi_with_trace(["b"], m)
    assert one.V.shape == (1, 2) and one.tags == ["N"]


def test_empty_types_and_output_contract():
    m = model([.5, .5], [[.5, .5], [.5, .5]], np.full((2, 4), .25))
    assert viterbi([], m) == []
    assert viterbi(["a"], m) == ["T0"]
    out = viterbi(["a", "b"], m)
    assert isinstance(out, list) and all(type(x) is str for x in out)
    assert len(out) == 2 and set(out) <= set(m.tags)
    with pytest.raises(TypeError): viterbi("ab", m)
    with pytest.raises(TypeError): viterbi(["a", 2], m)


def test_oov_and_literal_unk():
    m = model([.5, .5], [[.8, .2], [.2, .8]], np.full((2, 4), .25))
    a = viterbi_with_trace(["mystery"], m)
    b = viterbi_with_trace(["<UNK>"], m)
    assert a.tags == b.tags and a.observation_indices == b.observation_indices
    assert a.unk_mask == [True] and b.unk_mask == [True]
    assert viterbi_with_trace(["አማርኛ"], m).unk_mask == [True]


def test_ties_choose_lowest_tag_and_calls_do_not_mutate_model():
    m = model([.5, .5], [[.5, .5], [.5, .5]], np.full((2, 4), .25))
    original = [x.copy() for x in (m.pi, m.A, m.B)]
    assert viterbi(["a", "b"], m) == ["T0", "T0"]
    a = viterbi(["a"], m); viterbi(["b", "c"], m)
    assert viterbi(["a"], m) == a
    assert all(np.array_equal(x, y) for x, y in zip(original, (m.pi, m.A, m.B)))


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_nonfinite_score_raises(bad):
    m = SimpleNamespace(tags=["A", "B"], vocab=["x", "<UNK>"], unk_index=1,
                        log_pi=np.array([bad, bad]), log_A=np.zeros((2, 2)),
                        log_B=np.zeros((2, 2)), word_to_index=lambda word: 0)
    with pytest.raises(ValueError, match="non-finite"):
        viterbi(["a"], m)


def test_inconsistent_shape_raises():
    m = SimpleNamespace(tags=["A", "B"], vocab=["x", "<UNK>"], unk_index=1,
                        log_pi=np.zeros(2), log_A=np.zeros((2, 3)),
                        log_B=np.zeros((2, 2)), word_to_index=lambda word: 0)
    with pytest.raises(ValueError, match="shapes"):
        viterbi(["a"], m)


def test_long_sequence_stays_in_log_space():
    m = model([.5, .5], [[.9, .1], [.1, .9]], np.full((2, 4), .25))
    words = ["a"] * 1000
    r = viterbi_with_trace(words, m)
    product = m.pi[r.tag_indices[0]] * m.B[r.tag_indices[0], 0]
    for i in range(1, len(words)):
        product *= m.A[r.tag_indices[i-1], r.tag_indices[i]] * m.B[r.tag_indices[i], 0]
    assert np.isfinite(r.log_prob) and product == 0.0 and len(r.tags) == 1000


def test_saved_model_validation_integration():
    if not ( __import__('pathlib').Path('outputs/model/model.npz').exists() and
             __import__('pathlib').Path('outputs/model/model_meta.json').exists()):
        pytest.skip("saved model artifact is absent")
    m = load_model("outputs/model")
    from src.hmm.data import load_tsv
    sentences = load_tsv("data/processed/validation/validation.tsv")[:4]
    for sent in sentences:
        words = [w for w, _ in sent]
        tags = viterbi(words, m)
        assert len(tags) == len(words) and set(tags) <= set(m.tags)
