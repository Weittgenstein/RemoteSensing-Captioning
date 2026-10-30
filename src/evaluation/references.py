
import json
from pathlib import Path

from src.evaluation.overlap_audit import normalize_caption


PROJECT_ROOT = Path(__file__).resolve().parents[2]

ANNOTATION_PATH = (
    PROJECT_ROOT / "data" / "rsicd" / "dataset_rsicd.json"
)


def load_reference_sets(split="val"):
    """Load references and deterministic overlap subsets.

    Returns:
        references: image_id (str) -> five raw captions
        groups: full / clean / overlapping image IDs
    """

    if split not in {"val", "test"}:
        raise ValueError(f"Invalid evaluation split: {split}")

    with ANNOTATION_PATH.open(encoding="utf-8") as f:
        records = json.load(f)["images"]

    # Build the training-caption lookup set.
    train_captions = {
        normalize_caption(sentence["raw"])
        for record in records
        if record["split"] == "train"
        for sentence in record["sentences"]
    }

    references = {}
    clean_ids = []
    overlapping_ids = []

    for record in records:
        if record["split"] != split:
            continue

        image_id = str(record["imgid"])

        if image_id in references:
            raise ValueError(f"Duplicate image ID: {image_id}")

        refs = [
            sentence["raw"]
            for sentence in record["sentences"]
        ]

        if len(refs) != 5:
            raise ValueError(
                f"Image {image_id} has {len(refs)} references"
            )

        # Preserve all five original references,
        # including duplicates.
        references[image_id] = refs

        has_overlap = any(
            normalize_caption(ref) in train_captions
            for ref in refs
        )

        if has_overlap:
            overlapping_ids.append(image_id)
        else:
            clean_ids.append(image_id)

    groups = {
        "full": list(references.keys()),
        "clean": clean_ids,
        "overlapping": overlapping_ids,
    }

    assert (
        len(clean_ids) + len(overlapping_ids)
        == len(references)
    )

    return references, groups


if __name__ == "__main__":
    for split in ("val", "test"):
        references, groups = load_reference_sets(split)

        print(f"\n=== {split.upper()} ===")
        print("Total references:", len(references))

        for name, ids in groups.items():
            print(f"{name}: {len(ids)} images")

        first_id = groups["full"][0]

        print("Example image ID:", first_id)
        print("Example references:", references[first_id])
