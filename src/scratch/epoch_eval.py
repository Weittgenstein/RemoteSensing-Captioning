import argparse
import json
import re
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.data.rsicd_dataset import RSICDDataset, collate_raw_batch
from src.evaluation.evaluate import evaluate
from src.scratch.beam_search import caption_statistics
from src.scratch.resnet_model import build_model
from src.scratch.train_baseline import (
    configure_precision,
    load_checkpoint,
    predict_validation,
)


# ---------------------------------------------------------
# Per-epoch validation scores
# ---------------------------------------------------------
#
# Decodes every epoch snapshot written by train_v2_epochs.py
# with greedy decoding (same as the official v1/v2 results)
# and scores it with the unified Full / Clean evaluation.
#
# This answers whether the epoch with the lowest validation
# loss is also the epoch with the best captions.

EPOCH_FILE = re.compile(r"epoch_(\d+)\.pt$")


def find_snapshots(run_dir):
    snapshots = []

    for path in sorted((run_dir / "epochs").glob("epoch_*.pt")):
        match = EPOCH_FILE.search(path.name)

        if match:
            snapshots.append((int(match.group(1)), path))

    if not snapshots:
        raise FileNotFoundError(
            f"No epoch snapshots in {run_dir / 'epochs'}. "
            "Train with src.scratch.train_v2_epochs first."
        )

    return snapshots


def load_summary(path):
    if not path.exists():
        return []

    with path.open(encoding="utf-8") as f:
        return json.load(f)


def save_json(data, path):
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def selection_report(summary):
    """Best epoch under each selection criterion."""
    def best(key, group=None, lowest=False):
        def value(row):
            return row[key] if group is None else row["metrics"][group][key]

        row = (min if lowest else max)(summary, key=value)

        return {"epoch": row["epoch"], "value": value(row)}

    return {
        "min_val_loss": best("val_loss", lowest=True),
        "max_full_cider": best("CIDEr", "full"),
        "max_clean_cider": best("CIDEr", "clean"),
        "max_clean_bleu4": best("BLEU-4", "clean"),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Score every epoch snapshot of a v2 run"
    )

    parser.add_argument(
        "--run-dir",
        required=True,
        help="Output directory of train_v2_epochs.py, e.g. runs/v2_initial_epochs",
    )

    parser.add_argument(
        "--output",
        required=True,
        help="Summary JSON, e.g. results/v2_checkpoint_selection/v2_initial_epochs.json",
    )

    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)

    parser.add_argument(
        "--precision",
        choices=["auto", "bf16", "fp32"],
        default="auto",
    )

    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    output_path = Path(args.output)
    prediction_dir = run_dir / "epoch_predictions"
    prediction_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    use_bf16 = configure_precision(device, args.precision)

    # Validation split only: the Test Set is reserved.
    dataset = RSICDDataset("val")

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_raw_batch,
        num_workers=args.num_workers,
    )

    summary = load_summary(output_path)
    done = {row["epoch"] for row in summary}

    print("=== Per-epoch evaluation ===")
    print("Run directory:", run_dir)
    print("Device:", device, "| BF16:", use_bf16)

    for epoch, path in find_snapshots(run_dir):
        if epoch in done:
            print(f"Epoch {epoch:02d}: already scored, skipped")
            continue

        checkpoint = load_checkpoint(path)

        model = build_model(checkpoint["model_config"]).to(device)
        model.load_state_dict(checkpoint["model_state"])

        predictions = predict_validation(
            model=model,
            loader=loader,
            itos=checkpoint["itos"],
            device=device,
            use_bf16=use_bf16,
        )

        if len(predictions) != len(dataset):
            raise RuntimeError(
                f"Incomplete predictions for epoch {epoch}: "
                f"{len(predictions)}/{len(dataset)}"
            )

        prediction_path = prediction_dir / f"epoch_{epoch:02d}.json"
        save_json(predictions, prediction_path)

        results = evaluate(str(prediction_path), split="val")

        row = {
            "epoch": epoch,
            "train_loss": checkpoint["train_loss"],
            "val_loss": checkpoint["val_loss"],
            "caption_stats": caption_statistics(predictions),
            "metrics": {
                group: results[group]["metrics"]
                for group in ("full", "clean")
            },
        }

        summary = [r for r in summary if r["epoch"] != epoch]
        summary.append(row)
        summary.sort(key=lambda r: r["epoch"])

        # Saved after every epoch, so an interrupted run can resume.
        save_json(summary, output_path)

        print(
            f"Epoch {epoch:02d} | val loss {row['val_loss']:.4f} | "
            f"Full CIDEr {row['metrics']['full']['CIDEr']:.4f} | "
            f"Clean CIDEr {row['metrics']['clean']['CIDEr']:.4f} | "
            f"unique {row['caption_stats']['unique_captions']}",
            flush=True,
        )

        del model
        torch.cuda.empty_cache()

    report = selection_report(summary)

    print("\n=== Checkpoint selection ===")

    for criterion, best in report.items():
        print(f"{criterion:16s} epoch {best['epoch']:02d} ({best['value']:.4f})")

    print("\nSummary saved:", output_path)


if __name__ == "__main__":
    main()
