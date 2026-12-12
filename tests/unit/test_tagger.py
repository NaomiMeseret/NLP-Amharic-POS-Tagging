from pathlib import Path

import numpy as np
import pytest

from src.hmm.estimator import HMMModel, UNK
from src.integration.model_loader import load_trained_model
from src.integration.tagger import (
    is_unknown_token,
    tag_sentence,
    tag_sentence_detailed,
    tag_sentences,
)


def _make_sample_model() -> HMMModel:
    """Create an HMMModel matching estimator.py's structure."""
    tags = ["NOUN", "VERB", "PRON", "ADV", "ADP"]
    vocab = ["እኔ", "ዛሬ", "ወደ", "ትምህርት ቤት", "መጽሐፍ", "አነባለሁ", "ሄድኩ።", UNK]
    T = len(tags)
    V1 = len(vocab)

    pi = np.full(T, 1.0 / T, dtype=float)
    pi[tags.index("PRON")] = 0.6

    A = np.full((T, T), 0.05, dtype=float)
    A[tags.index("PRON"), tags.index("NOUN")] = 0.5
    A[tags.index("NOUN"), tags.index("VERB")] = 0.6
    A[tags.index("ADV"), tags.index("ADP")] = 0.5
    A[tags.index("ADP"), tags.index("NOUN")] = 0.6
    A = A / A.sum(axis=1, keepdims=True)

    B = np.full((T, V1), 1e-4, dtype=float)
    B[tags.index("PRON"), vocab.index("እኔ")] = 0.8
    B[tags.index("ADV"), vocab.index("ዛሬ")] = 0.7
    B[tags.index("ADP"), vocab.index("ወደ")] = 0.7
    B[tags.index("NOUN"), vocab.index("ትምህርት ቤት")] = 0.5
    B[tags.index("NOUN"), vocab.index("መጽሐፍ")] = 0.7
    B[tags.index("VERB"), vocab.index("አነባለሁ")] = 0.8
    B[tags.index("VERB"), vocab.index("ሄድኩ።")] = 0.8
    B[:, vocab.index(UNK)] = 0.05
    B = B / B.sum(axis=1, keepdims=True)

    return HMMModel(
        tags=tags,
        vocab=vocab,
        pi=pi,
        A=A,
        B=B,
        alpha=0.1,
        k=1,
    )


def test_multiword_tokenization_with_real_viterbi():
    model = _make_sample_model()
    sentence = "እኔ ዛሬ ወደ ትምህርት ቤት ሄድኩ።"

    pairs = tag_sentence(sentence, model)

    expected_tokens = ["እኔ", "ዛሬ", "ወደ", "ትምህርት ቤት", "ሄድኩ።"]
    assert [word for word, _ in pairs] == expected_tokens
    assert len(pairs) == len(expected_tokens)
    assert all(tag in model.tags for _, tag in pairs)


def test_unknown_word_preserved_and_flagged():
    model = _make_sample_model()
    sentence = "እኔ ያልታወቀቃል አነባለሁ"

    detailed = tag_sentence_detailed(sentence, model)

    assert len(detailed) == 3
    assert detailed[0]["word"] == "እኔ"
    assert detailed[0]["is_unknown"] is False
    assert is_unknown_token("እኔ", model) is False

    assert detailed[1]["word"] == "ያልታወቀቃል"
    assert detailed[1]["is_unknown"] is True
    assert detailed[1]["tag"] in model.tags
    assert is_unknown_token("ያልታወቀቃል", model) is True

    assert detailed[2]["word"] == "አነባለሁ"
    assert detailed[2]["is_unknown"] is False


def test_tag_sentences_batch_and_empty_input():
    model = _make_sample_model()
    sentences = [
        "እኔ መጽሐፍ አነባለሁ",
        "   ",
        "እኔ ያልታወቀቃል",
    ]

    results = tag_sentences(sentences, model)

    assert len(results) == 3
    assert len(results[0]) == 3
    assert results[1] == []
    assert len(results[2]) == 2
    assert all(tag in model.tags for sent in results for _, tag in sent)


def test_invalid_sentence_type_raises():
    model = _make_sample_model()
    with pytest.raises(TypeError):
        tag_sentence(123, model)  # type: ignore[arg-type]


@pytest.mark.skipif(
    not (
        Path("outputs/model/model.npz").exists()
        and Path("outputs/model/model_meta.json").exists()
    ),
    reason="Saved model files not yet present in outputs/model/",
)
def test_real_saved_model_end_to_end():
    model = load_trained_model("outputs/model")
    sentence = "እኔ መጽሐፍ አነባለሁ።"
    pairs = tag_sentence(sentence, model)

    assert len(pairs) > 0
    for word, tag in pairs:
        assert isinstance(word, str) and len(word) > 0
        assert tag in model.tags