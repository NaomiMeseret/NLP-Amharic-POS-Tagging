import random


def split_articles(articles, seed=42):
    """Split articles into 80% train, 10% validation, 10% test."""

    shuffled = list(articles)
    random.Random(seed).shuffle(shuffled)

    total = len(shuffled)
    train_end = int(total * 0.80)
    validation_end = train_end + int(total * 0.10)

    train = shuffled[:train_end]
    validation = shuffled[train_end:validation_end]
    test = shuffled[validation_end:]

    return train, validation, test


def validate_split(train, validation, test):
    """Check that article IDs do not overlap."""

    train_ids = {a["article_id"] for a in train}
    validation_ids = {a["article_id"] for a in validation}
    test_ids = {a["article_id"] for a in test}

    assert train_ids.isdisjoint(validation_ids)
    assert train_ids.isdisjoint(test_ids)
    assert validation_ids.isdisjoint(test_ids)

    return True
