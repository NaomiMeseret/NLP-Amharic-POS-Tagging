"""Most-frequent-tag baseline (Task 5).

Known word   -> the tag it had most often in the training set.
Unknown word -> the most frequent tag in the training set overall.
Ties are broken alphabetically so the result is reproducible.
"""
from collections import Counter, defaultdict


def _most_frequent(counter):
    return min(counter.items(), key=lambda kv: (-kv[1], kv[0]))[0]


class MostFrequentTagBaseline:
    def fit(self, sentences):
        """sentences: list of sentences, each a list of (word, tag)."""
        word_tags = defaultdict(Counter)
        tag_counts = Counter()
        for sent in sentences:
            for word, tag in sent:
                word_tags[word][tag] += 1
                tag_counts[tag] += 1
        self.lexicon = {w: _most_frequent(c) for w, c in word_tags.items()}
        self.default_tag = _most_frequent(tag_counts)
        return self

    def predict(self, words):
        return [self.lexicon.get(w, self.default_tag) for w in words]