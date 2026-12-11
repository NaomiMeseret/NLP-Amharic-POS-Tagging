
from src.preprocessing.splitter import (
    split_articles,
    validate_split
)


def make_articles(count):
    return [
        {
            "article_id": f"article_{i}",
            "sentences": []
        }
        for i in range(count)
    ]


def test_split_has_no_article_leakage():
    articles = make_articles(100)

    train, validation, test = split_articles(
        articles,
        seed=42
    )

    assert len(train) == 80
    assert len(validation) == 10
    assert len(test) == 10

    assert validate_split(train, validation, test)


def test_split_is_reproducible():
    articles = make_articles(100)

    first = split_articles(articles, seed=42)
    second = split_articles(articles, seed=42)

    first_ids = [
        [a["article_id"] for a in dataset]
        for dataset in first
    ]

    second_ids = [
        [a["article_id"] for a in dataset]
        for dataset in second
    ]

    assert first_ids == second_ids
