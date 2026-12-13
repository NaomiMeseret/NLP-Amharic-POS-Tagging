from src.evaluation import metrics
from src.evaluation.baseline import MostFrequentTagBaseline


def test_baseline_known_and_unknown_words():
    train = [[("a", "N"), ("b", "V"), ("a", "N")], [("a", "ADJ"), ("c", "N")]]
    model = MostFrequentTagBaseline().fit(train)
    assert model.default_tag == "N"
    assert model.predict(["a", "b", "zzz"]) == ["N", "V", "N"]


def test_baseline_tie_is_alphabetical():
    model = MostFrequentTagBaseline().fit([[("x", "V"), ("x", "N")]])
    assert model.predict(["x"]) == ["N"]


def test_evaluate_accuracy_split():
    r = metrics.evaluate(["N", "V", "N", "ADJ"], ["N", "N", "N", "ADJ"],
                         [True, False, True, False])
    assert r["accuracy"] == 0.75
    assert r["known_accuracy"] == 1.0
    assert r["unknown_accuracy"] == 0.5
    assert set(r["per_tag"]["tag"]) == {"ADJ", "N", "V"}


def test_confusion_rows_sum_to_one():
    counts, normed = metrics.confusion(["N", "N", "V"], ["N", "V", "V"])
    assert abs(normed.loc["N"].sum() - 1) < 1e-9
    top = metrics.top_confusions(counts)
    assert list(top.iloc[0][["gold", "predicted", "count"]]) == ["N", "V", 1]
