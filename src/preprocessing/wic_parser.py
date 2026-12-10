import json
import re
from pathlib import Path

SENTENCE_ENDINGS = {"።", "!", "?", "፧"}


def is_sentence_end(word: str, tag: str) -> bool:
    return tag == "PUNC" and word in SENTENCE_ENDINGS


def parse_wic(input_path, output_dir):
    """
    Parse the WIC vertical corpus into articles and sentences of (word, tag) pairs.
    Preserves original word order, sentence boundaries, and WIC POS tags.
    Logs malformed/recovered rows instead of silently discarding them.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    articles = []
    errors = []

    current_article = None
    current_sentence = []
    sentence_number = 0

    def finish_sentence():
        nonlocal current_sentence, sentence_number
        if current_article is not None and current_sentence:
            sentence_number += 1
            current_article["sentences"].append({
                "sentence_id": sentence_number,
                "tokens": current_sentence.copy()
            })
        current_sentence = []

    def finish_article():
        nonlocal current_article, sentence_number
        if current_article is not None:
            finish_sentence()
            articles.append(current_article)
        current_article = None
        sentence_number = 0

    with open(input_path, "r", encoding="utf-8", errors="replace") as file:
        for line_number, line in enumerate(file, start=1):
            line = line.rstrip("\r\n")
            if not line.strip():
                continue

            stripped = line.strip()

            doc_match = re.match(r'^<doc\s+id="([^"]+)"', stripped)
            if doc_match:
                finish_article()
                current_article = {
                    "article_id": doc_match.group(1),
                    "sentences": []
                }
                continue

            if stripped == "</doc>":
                finish_article()
                continue

            if stripped.startswith("<") and stripped.endswith(">"):
                continue

            if current_article is None:
                errors.append({
                    "line": line_number,
                    "reason": "Token outside an article",
                    "content": line
                })
                continue

            columns = line.split("\t")

            if len(columns) == 3:
                word, tag, _transliteration = columns
                if not word.strip() or not tag.strip():
                    errors.append({
                        "line": line_number,
                        "reason": "Empty word or POS tag",
                        "content": line
                    })
                    continue
                token = {"word": word.strip(), "tag": tag.strip()}
            elif len(columns) == 2 and columns[0].strip() == "።":
                token = {"word": "።", "tag": "PUNC"}
                errors.append({
                    "line": line_number,
                    "reason": "Recovered missing PUNC tag",
                    "content": line
                })
            else:
                errors.append({
                    "line": line_number,
                    "reason": f"Unexpected number of columns: {len(columns)}",
                    "content": line
                })
                continue

            current_sentence.append(token)
            if is_sentence_end(token["word"], token["tag"]):
                finish_sentence()

    finish_article()

    with open(output_dir / "parsed_articles.json", "w", encoding="utf-8") as f:
        json.dump(articles, f, ensure_ascii=False, indent=2)

    with open(output_dir / "parsing_errors.json", "w", encoding="utf-8") as f:
        json.dump(errors, f, ensure_ascii=False, indent=2)

    return articles, errors
