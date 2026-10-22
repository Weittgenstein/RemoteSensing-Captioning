import json
from pathlib import Path
from collections import Counter
from statistics import mean

from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "rsicd"
ANNOTATIONS_PATH = DATA_DIR / "dataset_rsicd.json"


def main():
    with open(ANNOTATIONS_PATH, encoding="utf-8") as f:
        metadata = json.load(f)

    records = metadata["images"]

    # Index the actual image files.
    image_paths = {}
    for path in DATA_DIR.rglob("*"):
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg"}:
            if path.name in image_paths:
                raise ValueError(f"Duplicate filename: {path.name}")
            image_paths[path.name] = path

    # Verify correspondence between annotations and images.
    filenames = {record["filename"] for record in records}
    missing = filenames - image_paths.keys()
    extra = image_paths.keys() - filenames

    print("=== Dataset Integrity ===")
    print("Annotated images:", len(records))
    print("Image files:", len(image_paths))
    print("Missing image files:", len(missing))
    print("Unreferenced image files:", len(extra))

    assert len(filenames) == len(records), "Duplicate annotated filenames"
    assert not missing, f"Missing images: {list(missing)[:5]}"
    assert not extra, f"Unexpected images: {list(extra)[:5]}"

    # Verify every image can be decoded.
    image_sizes = Counter()

    for path in image_paths.values():
        with Image.open(path) as image:
            image.load()
            image_sizes[image.size] += 1

    print("\n=== Image Properties ===")
    print("Image sizes:", image_sizes)

    # Dataset splits.
    split_counts = Counter(record["split"] for record in records)

    print("\n=== Dataset Splits ===")
    for split, count in sorted(split_counts.items()):
        print(f"{split}: {count}")

    # Caption statistics.
    caption_lengths = []
    unique_caption_counts = Counter()

    for record in records:
        sentences = record["sentences"]

        caption_lengths.extend(
            len(sentence["tokens"]) for sentence in sentences
        )

        unique_caption_counts[
            len({sentence["raw"] for sentence in sentences})
        ] += 1

    print("\n=== Caption Statistics ===")
    print("Total captions:", len(caption_lengths))
    print("Average caption length:", round(mean(caption_lengths), 2))
    print("Minimum length:", min(caption_lengths))
    print("Maximum length:", max(caption_lengths))

    print("\nUnique captions per image:")
    for count, frequency in sorted(unique_caption_counts.items()):
        print(f"{count} unique captions: {frequency} images")


if __name__ == "__main__":
    main()
