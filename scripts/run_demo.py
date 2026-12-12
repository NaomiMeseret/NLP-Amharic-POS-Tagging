import csv
from pathlib import Path

from src.integration.model_loader import load_trained_model
from src.integration.tagger import tag_sentence_detailed

DEMO_SENTENCES: list[tuple[int, str]] = [
    (1, "እኔ ዛሬ ጠዋት ቡና ጠጣሁ።"),
    (2, "ይህንን ድርጊት የሚፈጽሙ አካላት በቁጥጥር ሥር እየዋሉ መሆኑንም አስታውቀዋል።"),
    (3, "ዝናብ ስለዘነበ መንገዱ ረጠበ።"),
    (4, "የኢትዮጵያ አቪዬሽን ዩኒቨርሲቲ በተለያዩ ሙያዎች ያሰለጠናቸውን 1,718 ተማሪዎች አስመርቋል። "),
    (5, "ነገ ወደ ገበያ እንሄዳለን።"),
]

PROCESSED_SPLITS: list[Path] = [
    Path("data/processed/train/train.tsv"),
    Path("data/processed/validation/validation.tsv"),
    Path("data/processed/test/test.tsv"),
]


def verify_not_in_wic(sentences: list[tuple[int, str]]) -> None:
    corpus_blob = "\n".join(
        p.read_text(encoding="utf-8") for p in PROCESSED_SPLITS if p.exists()
    )
    if not corpus_blob:
        return
    for sid, sent in sentences:
        if sent in corpus_blob:
            raise AssertionError(
                f"Demo sentence {sid} already appears in processed WIC splits: {sent}"
            )


def generate_demo_tsv(
    model_dir: str | Path = "outputs/model",
    output_path: str | Path = "outputs/demonstrations/tagger_demo.tsv",
    sentences: list[tuple[int, str]] = DEMO_SENTENCES,
) -> Path:
    verify_not_in_wic(sentences)
    model = load_trained_model(model_dir)

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    total_tokens = 0
    unknown_rows: list[tuple[int, str, str]] = []

    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(["sentence_id", "sentence", "word", "predicted_tag", "status"])
        for sid, sent in sentences:
            for row in tag_sentence_detailed(sent, model):
                total_tokens += 1
                if row["is_unknown"]:
                    unknown_rows.append((sid, row["word"], row["tag"]))
                writer.writerow([sid, sent, row["word"], row["tag"], row["status"]])

    print(f"Wrote {out_path} ({total_tokens} tokens across {len(sentences)} sentences)")
    if unknown_rows:
        print("Unknown (<UNK>) words detected:")
        for sid, word, tag in unknown_rows:
            print(f"  - Sentence {sid}: {word!r} -> {tag}")
    else:
        print(
            "Warning: No <UNK> words triggered; try adding an unseen word to sentence 4."
        )

    return out_path


if __name__ == "__main__":
    generate_demo_tsv()