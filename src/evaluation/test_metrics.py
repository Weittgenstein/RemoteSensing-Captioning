
from src.evaluation.references import load_reference_sets
from src.evaluation.metrics import compute_coco_metrics


def main():
    # Load the official validation references.
    references, groups = load_reference_sets("val")

    # Select 20 images for a quick functionality test.
    sample_ids = groups["full"][:20]

    sample_references = {
        image_id: references[image_id]
        for image_id in sample_ids
    }

    # Use the first reference as a simulated prediction.
    # This is NOT a real model evaluation.
    sample_predictions = {
        image_id: references[image_id][0]
        for image_id in sample_ids
    }

    # Evaluate.
    overall, per_image = compute_coco_metrics(
        sample_references,
        sample_predictions,
    )

    print("\n=== COCO Metrics Functionality Test ===")

    for metric, score in overall.items():
        print(f"{metric}: {score:.4f}")

    print("\nEvaluated images:", len(per_image))

    # Basic assertions.
    expected_metrics = {
        "BLEU-1",
        "BLEU-2",
        "BLEU-3",
        "BLEU-4",
        "METEOR",
        "ROUGE-L",
        "CIDEr",
    }

    assert set(overall) == expected_metrics
    assert len(per_image) == 20

    print("\nAll basic checks passed!")


if __name__ == "__main__":
    main()
