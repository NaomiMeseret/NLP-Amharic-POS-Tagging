def tokenize(text: str, vocabulary=None):
    """
    Shared tokenizer for training/evaluation, the integrated tagger, and GPAC.
    Uses longest-match segmentation for multiword expressions present in `vocabulary`,
    falling back to whitespace splitting when `vocabulary` is None or empty.
    """
    if not isinstance(text, str):
        raise TypeError("Input must be a string")

    words = text.split()
    if not vocabulary:
        return words

    vocab_by_len = {}
    for entry in vocabulary:
        parts = entry.split()
        if parts:
            vocab_by_len.setdefault(len(parts), set()).add(entry)

    max_len = max(vocab_by_len, default=1)
    tokens = []
    i = 0
    while i < len(words):
        matched = None
        for length in range(min(max_len, len(words) - i), 0, -1):
            candidate = " ".join(words[i:i + length])
            if candidate in vocab_by_len.get(length, set()):
                matched = candidate
                i += length
                break
        if matched is not None:
            tokens.append(matched)
        else:
            tokens.append(words[i])
            i += 1
    return tokens
