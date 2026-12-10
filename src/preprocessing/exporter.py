import csv
from pathlib import Path


def export_tsv(article_list, output_path):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(
        output_path,
        "w",
        encoding="utf-8",
        newline=""
    ) as f:
        writer = csv.writer(
            f,
            delimiter="\t",
            lineterminator="\n"
        )

        writer.writerow(["Sentence ID", "Word", "POS tag"])

        for article in article_list:
            for sentence in article["sentences"]:
                sentence_id = (
                    f"{article['article_id']}_"
                    f"{sentence['sentence_id']:04d}"
                )

                for token in sentence["tokens"]:
                    writer.writerow([
                        sentence_id,
                        token["word"],
                        token["tag"]
                    ])
