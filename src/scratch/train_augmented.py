"""Train the Baseline v1 architecture with orientation augmentation.

This is a controlled experiment against Baseline v1:
- Same model (ScratchBaseline, ~3.53M parameters, random initialisation).
- Same vocabulary, optimiser, learning rate, batch size, epochs and seed.
- Same checkpoint selection (minimum Full Validation loss) and evaluation.
- Only difference: training images are randomly rotated / flipped.

Validation images are never augmented.

The script reuses train_baseline.main() and only wraps its training batch
preparation, so the two runs share exactly the same pipeline.

Example:
    python -u -m src.scratch.train_augmented \
        --augment d4 \
        --epochs 15 \
        --batch-size 32 \
        --lr 3e-4 \
        --precision bf16 \
        --output-dir runs/scratch_d4
"""

import argparse
import json
import sys
from pathlib import Path

import src.scratch.train_baseline as base
from src.scratch.augmentations import MODES, random_orientation


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Baseline v1 + orientation augmentation. "
            "All other arguments are passed to train_baseline."
        ),
        add_help=False,
    )

    parser.add_argument(
        "--augment",
        choices=sorted(MODES),
        default="d4",
        help="Orientation augmentation applied to training images",
    )

    aug_args, remaining = parser.parse_known_args()

    if "-h" in remaining or "--help" in remaining:
        parser.print_help()
        print("\n--- train_baseline arguments ---")

    original_prepare_batch = base.prepare_batch

    def prepare_batch_augmented(batch, stoi, device, training):
        # Only training batches are augmented.
        if training and aug_args.augment != "none":
            batch = dict(batch)
            batch["images"] = [
                random_orientation(image, aug_args.augment)
                for image in batch["images"]
            ]

        return original_prepare_batch(batch, stoi, device, training)

    # run_epoch() looks up prepare_batch from the module at call time.
    base.prepare_batch = prepare_batch_augmented

    print(f"=== Orientation augmentation: {aug_args.augment} ===")

    # Record the augmentation setting next to the checkpoints.
    output_dir = Path("runs/scratch_baseline")
    for i, arg in enumerate(remaining):
        if arg == "--output-dir" and i + 1 < len(remaining):
            output_dir = Path(remaining[i + 1])
        elif arg.startswith("--output-dir="):
            output_dir = Path(arg.split("=", 1)[1])

    config_path = output_dir / "augment_config.json"
    is_help = "-h" in remaining or "--help" in remaining

    # A resumed run must keep its original augmentation.
    if "--resume" in remaining and config_path.exists():
        with config_path.open(encoding="utf-8") as f:
            previous = json.load(f)["augment"]

        if previous != aug_args.augment:
            raise ValueError(
                f"This run was trained with --augment {previous}. "
                "Resume with the same setting."
            )

    # train_baseline refuses to overwrite an existing run without
    # --resume; do not overwrite that run's record either.
    existing_run = (
        "--resume" not in remaining
        and (
            (output_dir / "best.pt").exists()
            or (output_dir / "latest.pt").exists()
        )
    )

    if not is_help and not existing_run:
        output_dir.mkdir(parents=True, exist_ok=True)

        with config_path.open("w", encoding="utf-8") as f:
            json.dump(
                {
                    "augment": aug_args.augment,
                    "num_transforms": len(MODES[aug_args.augment]),
                    "applied_to": "training images only",
                    "train_baseline_args": remaining,
                },
                f,
                indent=2,
            )

    sys.argv = [sys.argv[0]] + remaining
    base.main()


if __name__ == "__main__":
    main()
