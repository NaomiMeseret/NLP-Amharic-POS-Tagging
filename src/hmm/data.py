"""Read the processed WIC TSV files (Sentence ID, Word, POS tag) into sentences."""
import csv
from pathlib import Path


def load_tsv(path):
    """Return a list of sentences; each sentence is a list of (word, tag).

    Sentence boundaries come from the Sentence ID column, so word order and
    boundaries are kept exactly as Task 1 produced them.
    """
    sentences, current, last_id = [], None, None
    with open(Path(path), encoding="utf-8", newline="") as f:
        for row in csv.reader(f, delimiter="\t"):
            if not row or row[0] == "Sentence ID":
                continue
            sid, word, tag = row[0], row[1], row[2]
            if sid != last_id:
                current = []
                sentences.append(current)
                last_id = sid
            current.append((word, tag))
    return sentences
