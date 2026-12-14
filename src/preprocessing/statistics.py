from collections import Counter
import csv
from pathlib import Path


def calculate_statistics(articles):
    word_counts = Counter()
    tag_counts = Counter()
    sentences = 0
    tokens = 0

    for article in articles:
        for sentence in article["sentences"]:
            sentences += 1

            for token in sentence["tokens"]:
                tokens += 1
                word_counts[token["word"]] += 1
                tag_counts[token["tag"]] += 1

    return {
        "articles": len(articles),
        "sentences": sentences,
        "tokens": tokens,
        "unique_words": len(word_counts),
        "unique_tags": len(tag_counts),
        "tag_counts": tag_counts,
        "word_counts": word_counts
    }


def save_statistics(datasets, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    summary_path = output_dir / "dataset_summary.csv"
    tag_path = output_dir / "tag_inventory.csv"

    all_tag_counts = Counter()

    with open(summary_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "Dataset", "Articles", "Sentences",
            "Tokens", "Unique words", "Unique tags"
        ])

        for name, articles in datasets.items():
            stats = calculate_statistics(articles)

            writer.writerow([
                name,
                stats["articles"],
                stats["sentences"],
                stats["tokens"],
                stats["unique_words"],
                stats["unique_tags"]
            ])

            # "overall" duplicates the union of the three split datasets.
            # Keep it in the summary table, but count tags from the splits only.
            if name != "overall":
                all_tag_counts.update(stats["tag_counts"])

    total_tokens = sum(all_tag_counts.values())

    with open(tag_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["POS tag", "Count", "Percentage"])

        for tag, count in all_tag_counts.most_common():
            percentage = count / total_tokens * 100
            writer.writerow([tag, count, round(percentage, 4)])

    return summary_path, tag_path
