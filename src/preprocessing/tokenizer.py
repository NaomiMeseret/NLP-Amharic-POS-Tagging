import re


_L = r"[\u1200-\u135A]"  # Ethiopic letters
_W = r"[\w\u135D-\u135F]"  # Include Ethiopic combining marks

TOKEN_RE = re.compile(
    rf"""
    (?<!\w)(?:{_L}{{1,2}}[./])+{_L}+       # Amharic abbreviations: ዓ.ም, ት/ቤት
    | {_W}+(?:(?<=\d)[.,:/](?=\d){_W}+)* # Words and numbers such as 3.5, 1,000
    | ፡፡ | \.\.\.                       # Combined marks and ellipsis
    | [^\w\s]                            # Other punctuation, one per token
    """,
    re.VERBOSE,
)


def tokenize(text: str, vocabulary=None) -> list[str]:
    """Tokenize text while preserving Ethiopic abbreviations and decimals.

    Punctuation is normally returned as standalone tokens. Ethiopic forms
    matching the abbreviation rule (for example, ``ዓ.ም`` and ``ት/ቤት``),
    numeric separators (for example, ``3.5``), and ellipses are kept together.
    When a vocabulary is supplied, adjacent tokens are greedily merged into
    the longest matching multiword vocabulary entry.
    """
    if not isinstance(text, str):
        raise TypeError("Input must be a string")

    words = TOKEN_RE.findall(text)

    # Only multiword vocabulary entries matter for merging.
    mwes = {}
    for entry in vocabulary or ():
        if not isinstance(entry, str) or not any(char.isspace() for char in entry):
            continue
        parts = tuple(TOKEN_RE.findall(entry))
        if len(parts) > 1:
            mwes[parts] = entry

    if not mwes:
        return words

    max_len = max(map(len, mwes))
    tokens = []
    i = 0
    while i < len(words):
        for n in range(min(max_len, len(words) - i), 1, -1):
            match = mwes.get(tuple(words[i:i + n]))
            if match is not None:
                tokens.append(match)
                i += n
                break
        else:
            tokens.append(words[i])
            i += 1
    return tokens
