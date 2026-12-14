
from pathlib import Path
import re
import csv

from src.integration.model_loader import load_trained_model
from src.integration.tagger import tag_sentence_detailed

GPAC_PATH = Path("data/raw/GPAC.txt")
OUTPUT_DIR = Path("outputs/gpac")

MIN_SENTENCES = 500


def extract_sentences(path, limit=MIN_SENTENCES):
    """Extract sentences incrementally without loading the full corpus."""
    sentences = []
    buffer = ""

    with path.open("r", encoding="utf-8", errors="replace") as file:
        while len(sentences) < limit:
            chunk = file.read(1024 * 1024)
            if not chunk:
                break

            buffer += chunk
            parts = re.split(r"(?:፡፡|[።፧!?]+)", buffer)

            # Keep the final incomplete sentence for the next chunk.
            buffer = parts.pop()

            for part in parts:
                sentence = " ".join(part.split())
                if len(sentence.split()) >= 2:
                    sentences.append(sentence)

                if len(sentences) >= limit:
                    break

    return sentences


def main():
    if not GPAC_PATH.exists():
        raise FileNotFoundError(f"GPAC file not found: {GPAC_PATH}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Extracting GPAC sentences...")
    sentences = extract_sentences(GPAC_PATH)

    print(f"Extracted {len(sentences)} sentences.")

    if len(sentences) < MIN_SENTENCES:
        raise ValueError(
            f"Only {len(sentences)} sentences extracted; "
            f"at least {MIN_SENTENCES} are required."
        )

    print("Loading trained HMM model...")
    model = load_trained_model()

    predictions_path = OUTPUT_DIR / "gpac_tagged.tsv"
    unknown_counts = {}
    total_tokens = 0
    unknown_tokens = 0

    with predictions_path.open(
        "w", encoding="utf-8", newline=""
    ) as output_file:
        writer = csv.writer(output_file, delimiter="\t")
        writer.writerow(["Sentence ID", "Word", "Predicted tag"])

        for sentence_id, sentence in enumerate(sentences, start=1):
            results = tag_sentence_detailed(sentence, model)

            for item in results:
                word = item["word"]
                tag = item["tag"]

                writer.writerow([sentence_id, word, tag])

                total_tokens += 1
                if item["is_unknown"]:
                    unknown_tokens += 1
                    unknown_counts[word] = unknown_counts.get(word, 0) + 1

    unknown_path = OUTPUT_DIR / "unknown_words.csv"
    with unknown_path.open(
        "w", encoding="utf-8", newline=""
    ) as output_file:
        writer = csv.writer(output_file)
        writer.writerow(["Word", "Frequency"])

        for word, frequency in sorted(
            unknown_counts.items(),
            key=lambda item: item[1],
            reverse=True
        ):
            writer.writerow([word, frequency])

    unknown_percentage = (
        100 * unknown_tokens / total_tokens if total_tokens else 0
    )

    print("\nGPAC processing complete.")
    print(f"Sentences processed: {len(sentences)}")
    print(f"Total tokens: {total_tokens}")
    print(f"Unknown tokens: {unknown_tokens}")
    print(f"Unknown token percentage: {unknown_percentage:.2f}%")
    print(f"Predictions: {predictions_path}")
    print(f"Unknown words: {unknown_path}")


if __name__ == "__main__":
    main()
