
import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]

ANNOTATION_PATH = (
    PROJECT_ROOT / "data" / "rsicd" / "dataset_rsicd.json"
)


def normalize_caption(text):
    """Normalize case and whitespace."""
    return " ".join(text.lower().split())


def get_captions(record):
    return [
        normalize_caption(sentence["raw"])
        for sentence in record["sentences"]
    ]


def caption_signature(record):
    """Five captions treated as an order-independent multiset."""
    return tuple(sorted(get_captions(record)))


def main():
    with ANNOTATION_PATH.open(encoding="utf-8") as f:
        records = json.load(f)["images"]

    splits = {
        name: [
            record for record in records
            if record["split"] == name
        ]
        for name in ("train", "val", "test")
    }

    # Build reference sets from training data only.
    train_caption_set = {
        caption
        for record in splits["train"]
        for caption in get_captions(record)
    }

    train_signature_set = {
        caption_signature(record)
        for record in splits["train"]
    }

    print("=== RSICD Caption Overlap Audit ===")
    print("Train images:", len(splits["train"]))
    print("Unique training captions:", len(train_caption_set))

    for split_name in ("val", "test"):
        split_records = splits[split_name]

        any_overlap_ids = []
        full_match_ids = []
        clean_ids = []

        for record in split_records:
            image_id = record["imgid"]
            refs = get_captions(record)

            # Criterion 1: At least one identical caption.
            has_overlap = any(
                caption in train_caption_set
                for caption in refs
            )

            # Criterion 2: All five captions match
            # a training image, ignoring their order.
            full_match = (
                caption_signature(record)
                in train_signature_set
            )

            if has_overlap:
                any_overlap_ids.append(image_id)
            else:
                clean_ids.append(image_id)

            if full_match:
                full_match_ids.append(image_id)

        total = len(split_records)

        print(f"\n=== {split_name.upper()} ===")
        print("Total images:", total)

        print(
            "Any-caption overlap:",
            len(any_overlap_ids),
            f"({len(any_overlap_ids) / total:.2%})"
        )

        print(
            "Full five-caption match:",
            len(full_match_ids),
            f"({len(full_match_ids) / total:.2%})"
        )

        print(
            "Clean images (no identical captions):",
            len(clean_ids),
            f"({len(clean_ids) / total:.2%})"
        )

        assert len(any_overlap_ids) + len(clean_ids) == total
        assert len(full_match_ids) <= len(any_overlap_ids)


if __name__ == "__main__":
    main()
