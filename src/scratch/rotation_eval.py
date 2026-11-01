import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.data.rsicd_dataset import RSICDDataset, collate_raw_batch
from src.evaluation.evaluate import evaluate
from src.scratch.augmentations import orientation_views
from src.scratch.baseline_model import ScratchBaseline
from src.scratch.train_baseline import (
    configure_precision,
    decode_caption,
    get_autocast_context,
    load_checkpoint,
    prepare_images,
)


# Names follow the order returned by orientation_views(..., "d4").
VIEW_NAMES = [
    "rot0", "rot90", "rot180", "rot270",
    "flip_rot0", "flip_rot90", "flip_rot180", "flip_rot270",
]


@torch.no_grad()
def predict_all_views(model, loader, itos, device, num_views, use_bf16):
    """Greedy captions for every view: view name -> {image_id: caption}."""
    model.eval()
    predictions = {name: {} for name in VIEW_NAMES[:num_views]}

    for batch in loader:
        images = prepare_images(batch["images"], device)
        views = orientation_views(images, "d4")[:num_views]

        for name, view in zip(VIEW_NAMES, views):
            with get_autocast_context(device, use_bf16):
                generated = model.generate(view)

            for image_id, token_ids in zip(batch["image_ids"], generated):
                predictions[name][str(image_id)] = decode_caption(
                    token_ids, itos
                )

    return predictions


def main():
    parser = argparse.ArgumentParser(
        description="Caption quality and consistency under image rotation"
    )

    parser.add_argument("--checkpoint", required=True)
    parser.add_argument(
        "--name",
        required=True,
        help="Model label used in output files, e.g. v1 or v1_d4",
    )
    parser.add_argument(
        "--include-flips",
        action="store_true",
        help="Also evaluate the four mirrored views (8 views in total)",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument(
        "--precision",
        choices=["auto", "bf16", "fp32"],
        default="auto",
    )
    parser.add_argument("--output-dir", default="runs/rotation_eval")

    args = parser.parse_args()

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    use_bf16 = configure_precision(device, args.precision)

    checkpoint = load_checkpoint(args.checkpoint)
    itos = checkpoint["itos"]
    config = checkpoint["model_config"]

    model = ScratchBaseline(
        vocab_size=config["vocab_size"],
        d_model=config["d_model"],
        max_len=config["max_len"],
    ).to(device)

    model.load_state_dict(checkpoint["model_state"])

    num_views = 8 if args.include_flips else 4

    print("=== Rotation Robustness Test ===")
    print("Model:", args.name, "| Checkpoint:", args.checkpoint)
    print("Checkpoint epoch:", checkpoint.get("epoch"))
    print("Views:", VIEW_NAMES[:num_views])

    dataset = RSICDDataset("val")

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_raw_batch,
        num_workers=args.num_workers,
    )

    predictions = predict_all_views(
        model, loader, itos, device, num_views, use_bf16
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    original = predictions["rot0"]
    rows = []

    for name in VIEW_NAMES[:num_views]:
        view_predictions = predictions[name]

        path = output_dir / f"{args.name}_{name}_predictions.json"
        with path.open("w", encoding="utf-8") as f:
            json.dump(view_predictions, f, indent=2, ensure_ascii=False)

        results = evaluate(str(path), split="val")

        same = sum(
            view_predictions[i] == original[i] for i in original
        )

        row = {
            "model": args.name,
            "checkpoint_epoch": checkpoint.get("epoch"),
            "view": name,
            "same_caption_as_original": same / len(original),
            "metrics": {
                group: results[group]["metrics"]
                for group in ("full", "clean")
            },
        }
        rows.append(row)

        print(
            f"{name:>12} | same as original: "
            f"{row['same_caption_as_original']:.1%} | "
            f"Full CIDEr {row['metrics']['full']['CIDEr']:.4f} | "
            f"Clean CIDEr {row['metrics']['clean']['CIDEr']:.4f} | "
            f"Full BLEU-4 {row['metrics']['full']['BLEU-4']:.4f}"
        )

    # Spread of scores across views: a robust model has a small range.
    for group in ("full", "clean"):
        scores = [r["metrics"][group]["CIDEr"] for r in rows]
        print(
            f"{group.upper()} CIDEr across views: "
            f"mean {sum(scores) / len(scores):.4f}, "
            f"min {min(scores):.4f}, max {max(scores):.4f}"
        )

    # Example images whose caption changes with rotation.
    changed = [
        i for i in original
        if any(predictions[n][i] != original[i] for n in predictions)
    ]
    examples = {
        i: {n: predictions[n][i] for n in predictions}
        for i in changed[:10]
    }

    summary_path = output_dir / f"{args.name}_rotation_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(
            {"views": rows, "changed_examples": examples},
            f,
            indent=2,
            ensure_ascii=False,
        )

    print("\nSummary saved:", summary_path)


if __name__ == "__main__":
    main()
