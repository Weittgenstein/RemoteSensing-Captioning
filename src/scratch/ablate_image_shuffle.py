
import argparse
import json
import random
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset, Subset

from src.data.rsicd_dataset import (
    RSICDDataset,
    collate_raw_batch,
)
from src.evaluation.references import load_reference_sets
from src.scratch.resnet_model import build_model
from src.scratch.train_baseline import run_epoch


class ShuffledImagesDataset(Dataset):
    """Replace images while keeping original captions and IDs."""

    def __init__(self, base_dataset, seed):
        self.base = base_dataset
        n = len(base_dataset)

        if n < 2:
            raise ValueError("At least two images are required")

        order = list(range(n))
        random.Random(seed).shuffle(order)

        # Construct a permutation without fixed points.
        # Every image is replaced by a different image.
        self.permutation = [0] * n

        for i, original_idx in enumerate(order):
            replacement_idx = order[(i + 1) % n]
            self.permutation[original_idx] = replacement_idx

        assert all(
            i != self.permutation[i]
            for i in range(n)
        )

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        original = self.base[index]
        replacement = self.base[self.permutation[index]]

        # Keep the original caption references and image ID.
        # Replace only the image tensor source.
        return {
            **original,
            "image": replacement["image"],
        }


def make_loader(dataset, batch_size, num_workers, device):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_raw_batch,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )


def evaluate_loss(model, dataset, stoi, args, device, bf16):
    loader = make_loader(
        dataset,
        args.batch_size,
        args.num_workers,
        device,
    )

    return run_epoch(
        model=model,
        loader=loader,
        stoi=stoi,
        device=device,
        optimizer=None,
        use_bf16=bf16,
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--checkpoint",
        required=True,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
    )

    parser.add_argument(
        "--num-workers",
        type=int,
        default=2,
    )

    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[42, 43, 44],
    )

    parser.add_argument(
        "--output",
        default="runs/scratch_baseline/shuffle_ablation.json",
    )

    args = parser.parse_args()

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    bf16 = (
        device.type == "cuda"
        and torch.cuda.is_bf16_supported()
    )

    # --------------------------------------------------
    # 1. Load the trained baseline
    # --------------------------------------------------

    checkpoint = torch.load(
        args.checkpoint,
        map_location="cpu",
        weights_only=True,
    )

    # v1 or v2, from the checkpoint's "architecture" key.
    model = build_model(
        checkpoint["model_config"]
    ).to(device)

    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    itos = checkpoint["itos"]
    stoi = {token: i for i, token in enumerate(itos)}

    print("Device:", device)
    print("BF16:", bf16)
    print("Checkpoint epoch:", checkpoint["epoch"])

    # --------------------------------------------------
    # 2. Load validation dataset
    # --------------------------------------------------

    val_dataset = RSICDDataset("val")

    _, groups = load_reference_sets("val")
    clean_ids = set(groups["clean"])

    clean_indices = [
        i
        for i, record in enumerate(val_dataset.records)
        if str(record["imgid"]) in clean_ids
    ]

    assert len(val_dataset) == 1094
    assert len(clean_indices) == 496

    print("Full Validation:", len(val_dataset))
    print("Clean Validation:", len(clean_indices))

    # --------------------------------------------------
    # 3. Normal image-caption pairing
    # --------------------------------------------------

    print("\n=== Normal Validation ===")

    normal_full = evaluate_loss(
        model, val_dataset, stoi, args, device, bf16
    )

    normal_clean = evaluate_loss(
        model,
        Subset(val_dataset, clean_indices),
        stoi, args, device, bf16,
    )

    print(f"Full Loss:  {normal_full:.4f}")
    print(f"Clean Loss: {normal_clean:.4f}")

    # --------------------------------------------------
    # 4. Shuffled image-caption pairing
    # --------------------------------------------------

    results = []

    for seed in args.seeds:
        print(f"\n=== Shuffled Images: Seed {seed} ===")

        # Shuffle over the complete validation dataset,
        # not separately inside each batch or category.
        shuffled = ShuffledImagesDataset(
            val_dataset, seed=seed
        )

        shuffled_full = evaluate_loss(
            model, shuffled, stoi, args, device, bf16
        )

        shuffled_clean = evaluate_loss(
            model,
            Subset(shuffled, clean_indices),
            stoi, args, device, bf16,
        )

        full_delta = shuffled_full - normal_full
        clean_delta = shuffled_clean - normal_clean

        print(
            f"Full Loss:  {shuffled_full:.4f} "
            f"(Delta: {full_delta:+.4f})"
        )

        print(
            f"Clean Loss: {shuffled_clean:.4f} "
            f"(Delta: {clean_delta:+.4f})"
        )

        results.append({
            "seed": seed,
            "full_loss": shuffled_full,
            "clean_loss": shuffled_clean,
            "full_delta": full_delta,
            "clean_delta": clean_delta,
        })

    # --------------------------------------------------
    # 5. Summary
    # --------------------------------------------------

    mean_full = sum(
        result["full_loss"]
        for result in results
    ) / len(results)

    mean_clean = sum(
        result["clean_loss"]
        for result in results
    ) / len(results)

    print("\n=== Image-Shuffling Ablation Summary ===")
    print(f"Normal Full Loss:   {normal_full:.4f}")
    print(f"Shuffled Full Loss: {mean_full:.4f}")
    print(f"Full Delta:         {mean_full - normal_full:+.4f}")

    print(f"\nNormal Clean Loss:   {normal_clean:.4f}")
    print(f"Shuffled Clean Loss: {mean_clean:.4f}")
    print(f"Clean Delta:         {mean_clean - normal_clean:+.4f}")

    # --------------------------------------------------
    # 6. Save results
    # --------------------------------------------------

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    report = {
        "checkpoint_epoch": checkpoint["epoch"],
        "num_full": len(val_dataset),
        "num_clean": len(clean_indices),
        "normal": {
            "full_loss": normal_full,
            "clean_loss": normal_clean,
        },
        "shuffled": results,
        "mean_shuffled": {
            "full_loss": mean_full,
            "clean_loss": mean_clean,
        },
    }

    with output_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\nResults saved to:", output_path)


if __name__ == "__main__":
    main()
