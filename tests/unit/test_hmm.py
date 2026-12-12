import numpy as np

from src.hmm.estimator import UNK, build_vocab, count, estimate
from src.hmm.model_io import load_model, save_model

TRAIN = [
    [("a", "X"), ("b", "Y"), ("c", "X")],
    [("a", "Y"), ("d", "X")],
    [("b", "X")],
]


def test_probabilities_sum_to_one():
    for alpha in (1, 0.1, 0.01):
        m = estimate(TRAIN, k=1, alpha=alpha)
        assert np.isclose(m.pi.sum(), 1)
        assert np.allclose(m.A.sum(axis=1), 1)
        assert np.allclose(m.B.sum(axis=1), 1)


def test_unsmoothed_relative_frequencies():
    m = estimate(TRAIN, k=0, alpha=0)
    x, y = m.tag_index["X"], m.tag_index["Y"]
    assert np.isclose(m.pi[x], 2 / 3) and np.isclose(m.pi[y], 1 / 3)
    # transitions: X->Y once, Y->X once, Y->? none beyond; X total successors = 1
    assert np.isclose(m.A[x, y], 1.0)


def test_no_transition_across_sentences():
    tags = ["X", "Y"]
    _, trans, _, _ = count(TRAIN, tags, ["a", "b", "c", "d"])
    # within-sentence bigrams: (X,Y), (Y,X), (Y,X) -> 3 in total, not 4 or 5
    assert trans.sum() == 3


def test_unknown_words_use_unk_and_vocab_rule():
    assert build_vocab(TRAIN, k=1) == ["a", "b"]       # frequency > 1
    m = estimate(TRAIN, k=1, alpha=0.1)
    assert m.vocab[-1] == UNK
    assert m.word_to_index("never-seen") == m.unk_index
    assert m.is_unknown("c") and not m.is_unknown("a")


def test_save_and_load_roundtrip(tmp_path):
    m = estimate(TRAIN, k=1, alpha=0.1)
    save_model(m, tmp_path)
    m2 = load_model(tmp_path)
    assert m2.tags == m.tags and m2.vocab == m.vocab
    assert np.allclose(m2.A, m.A) and np.allclose(m2.B, m.B)
    assert m2.alpha == 0.1 and m2.k == 1
