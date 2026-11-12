
import argparse
import json
from pathlib import Path

import src.finetuning.meteor_fix
from src.evaluation.references import load_reference_sets
from src.evaluation.metrics import compute_coco_metrics

def load_predictions(path):
    with Path(path).open(encoding="utf-8") as f:
        predictions = json.load(f)

    if not isinstance(predictions, dict):
        raise ValueError(
            "Predictions must be a JSON object: "
            "image_id -> generated caption"
        )

    if not all(
        isinstance(caption, str)
        for caption in predictions.values()
    ):
        raise ValueError(
            "Every prediction must be a caption string"
        )

    return predictions


def evaluate(predictions_path, split):
    references, groups = load_reference_sets(split)
    predictions = load_predictions(predictions_path)

    # Require exactly one prediction for each image.
    expected_ids = set(references)
    actual_ids = set(predictions)

    if expected_ids != actual_ids:
        missing = expected_ids - actual_ids
        extra = actual_ids - expected_ids

        raise ValueError(
            f"Prediction ID mismatch: "
            f"{len(missing)} missing, {len(extra)} extra"
        )

    # Evaluate the complete official split.
    full_scores, full_per_image = compute_coco_metrics(
        references,
        predictions,
    )

    results = {
        "split": split,
        "full": {
            "num_images": len(groups["full"]),
            "metrics": full_scores,
        },
    }

    if split == "val":
        clean_ids = groups["clean"]

        clean_references = {
            image_id: references[image_id]
            for image_id in clean_ids
        }

        clean_predictions = {
            image_id: predictions[image_id]
            for image_id in clean_ids
        }

        # Recompute corpus-level metrics for Clean Validation.
        clean_scores, _ = compute_coco_metrics(
            clean_references,
            clean_predictions,
        )

        # Important:
        # Replace Clean CIDEr with the mean of per-image
        # CIDEr scores computed on Full Validation.
        # This keeps the CIDEr IDF corpus fixed.
        clean_scores["CIDEr"] = sum(
            full_per_image[image_id]["CIDEr"]
            for image_id in clean_ids
        ) / len(clean_ids)

        results["clean"] = {
            "num_images": len(clean_ids),
            "metrics": clean_scores,
        }

    return results


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--predictions",
        required=True,
        help="Path to predictions JSON",
    )

    parser.add_argument(
        "--split",
        choices=["val", "test"],
        default="val",
    )

    parser.add_argument(
        "--output",
        default=None,
        help="Optional path to save evaluation results",
    )

    args = parser.parse_args()

    results = evaluate(args.predictions, args.split)

    print("\n=== Unified Caption Evaluation ===")

    for group_name in ("full", "clean"):
        if group_name not in results:
            continue

        group = results[group_name]

        print(
            f"\n{group_name.upper()} "
            f"({group['num_images']} images)"
        )

        for metric, score in group["metrics"].items():
            print(f"{metric}: {score:.4f}")

    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(
            parents=True, exist_ok=True
        )

        with output_path.open("w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)

        print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()
