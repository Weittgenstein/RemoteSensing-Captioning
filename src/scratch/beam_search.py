"""Decoding experiments for trained from-scratch checkpoints.

Generates captions from a saved checkpoint (best.pt) with:
- greedy decoding (beam size 1, identical to the baseline's generate());
- beam search with optional length normalisation;
- optional orientation test-time augmentation (TTA): at each decoding step
  the next-token log-probabilities are averaged over rotated / flipped
  views of the same image.

No retraining is involved. Each configuration is scored with the shared
unified evaluation pipeline (Full and Clean Validation).

Example (Baseline v1 checkpoint, validation split):
    python -u -m src.scratch.beam_search \
        --checkpoint runs/scratch_baseline/best.pt \
        --beam-sizes 1 3 5 \
        --output-dir runs/decoding_v1

With length normalisation and TTA:
    python -u -m src.scratch.beam_search \
        --checkpoint runs/scratch_d4/best.pt \
        --beam-sizes 3 \
        --length-penalty 0.7 \
        --tta d4 \
        --output-dir runs/decoding_d4
"""

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.data.rsicd_dataset import RSICDDataset, collate_raw_batch
from src.evaluation.evaluate import evaluate
from src.scratch.augmentations import MODES, orientation_views
from src.scratch.baseline_model import (
    ScratchBaseline,
    PAD_ID,
    BOS_ID,
    EOS_ID,
)
from src.scratch.train_baseline import (
    configure_precision,
    decode_caption,
    get_autocast_context,
    load_checkpoint,
    prepare_images,
)


# ---------------------------------------------------------
# Beam search
# ---------------------------------------------------------

def normalised_score(log_prob, length, length_penalty):
    """Score used to rank finished hypotheses.

    length_penalty = 0 -> raw sum of log-probabilities (favours short
    captions); larger values -> average log-probability per token.
    """
    if length_penalty == 0:
        return log_prob

    return log_prob / (length ** length_penalty)


@torch.no_grad()
def beam_search_single(
    model,
    memory,
    beam_size,
    max_len,
    length_penalty=0.0,
    use_bf16=False,
):
    """Beam search for one image.

    Args:
        memory: [V, N, D] visual tokens for V views of the same image
            (V = 1 without test-time augmentation).

    Returns:
        Token IDs of the best hypothesis, without BOS / EOS.
    """
    device = memory.device
    num_views = memory.size(0)

    # Each hypothesis: (token list starting with BOS, summed log-prob).
    beams = [([BOS_ID], 0.0)]
    finished = []

    for _ in range(max_len - 1):
        num_beams = len(beams)

        tokens = torch.tensor(
            [seq for seq, _ in beams],
            dtype=torch.long,
            device=device,
        )

        # Pair every view with every beam: [V * K, ...]
        view_memory = (
            memory.unsqueeze(1)
            .expand(-1, num_beams, -1, -1)
            .reshape(num_views * num_beams, *memory.shape[1:])
        )

        view_tokens = (
            tokens.unsqueeze(0)
            .expand(num_views, -1, -1)
            .reshape(num_views * num_beams, -1)
        )

        with get_autocast_context(device, use_bf16):
            logits = model.decode_tokens(view_memory, view_tokens)

        log_probs = F.log_softmax(logits[:, -1].float(), dim=-1)

        # Average log-probabilities over views: [K, vocab]
        log_probs = log_probs.view(
            num_views, num_beams, -1
        ).mean(dim=0)

        # Never generate padding or a second start token.
        log_probs[:, PAD_ID] = float("-inf")
        log_probs[:, BOS_ID] = float("-inf")

        beam_scores = torch.tensor(
            [score for _, score in beams],
            device=device,
        )

        candidates = (beam_scores.unsqueeze(1) + log_probs).view(-1)
        vocab_size = log_probs.size(1)

        top_scores, top_indices = candidates.topk(
            min(2 * beam_size, candidates.numel())
        )

        new_beams = []

        for score, index in zip(
            top_scores.tolist(), top_indices.tolist()
        ):
            beam_index, token = divmod(index, vocab_size)
            sequence = beams[beam_index][0] + [token]

            if token == EOS_ID:
                # Length counts generated words plus EOS.
                finished.append(
                    (sequence, score, len(sequence) - 1)
                )
            else:
                new_beams.append((sequence, score))

            if len(new_beams) == beam_size:
                break

        beams = new_beams

        if len(finished) >= beam_size or not beams:
            break

    # Fall back to unfinished hypotheses at the length limit.
    if not finished:
        finished = [
            (seq, score, len(seq) - 1) for seq, score in beams
        ]

    best_sequence = max(
        finished,
        key=lambda item: normalised_score(
            item[1], item[2], length_penalty
        ),
    )[0]

    return best_sequence[1:]


# ---------------------------------------------------------
# Prediction loop
# ---------------------------------------------------------

@torch.no_grad()
def generate_predictions(
    model,
    loader,
    itos,
    device,
    beam_size,
    length_penalty,
    tta,
    use_bf16,
):
    model.eval()
    predictions = {}

    for batch in loader:
        images = prepare_images(batch["images"], device)

        # Exact baseline behaviour for plain greedy decoding.
        if beam_size == 1 and tta == "none":
            with get_autocast_context(device, use_bf16):
                generated = model.generate(images)

            for image_id, token_ids in zip(
                batch["image_ids"], generated
            ):
                predictions[str(image_id)] = decode_caption(
                    token_ids, itos
                )
            continue

        views = orientation_views(images, tta)

        with get_autocast_context(device, use_bf16):
            # [V, B, N, D]
            memory = torch.stack(
                [model.encode_images(view) for view in views]
            )

        for i, image_id in enumerate(batch["image_ids"]):
            token_ids = beam_search_single(
                model,
                memory[:, i],
                beam_size=beam_size,
                max_len=model.max_len,
                length_penalty=length_penalty,
                use_bf16=use_bf16,
            )

            predictions[str(image_id)] = decode_caption(
                token_ids, itos
            )

    return predictions


def caption_statistics(predictions):
    """Simple diversity statistics of generated captions."""
    captions = list(predictions.values())
    words = [caption.split() for caption in captions]

    return {
        "mean_length": sum(map(len, words)) / len(words),
        "unique_captions": len(set(captions)),
        "unique_caption_ratio": len(set(captions)) / len(captions),
        "vocabulary_used": len({w for ws in words for w in ws}),
    }


# ---------------------------------------------------------
# Main
# ---------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Greedy / beam-search / TTA decoding experiments"
    )

    parser.add_argument("--checkpoint", required=True)

    parser.add_argument(
        "--split",
        choices=["val", "test"],
        default="val",
    )

    parser.add_argument(
        "--allow-test",
        action="store_true",
        help=(
            "Required for --split test. The Test Set is reserved "
            "for the final, frozen model comparison."
        ),
    )

    parser.add_argument(
        "--beam-sizes",
        type=int,
        nargs="+",
        default=[1, 3, 5],
    )

    parser.add_argument(
        "--length-penalty",
        type=float,
        default=0.0,
        help="0 = raw log-prob; e.g. 0.7 or 1.0 favours longer captions",
    )

    parser.add_argument(
        "--tta",
        choices=sorted(MODES),
        default="none",
        help="Orientation test-time augmentation",
    )

    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)

    parser.add_argument(
        "--precision",
        choices=["auto", "bf16", "fp32"],
        default="auto",
    )

    parser.add_argument(
        "--output-dir",
        default="runs/decoding",
    )

    args = parser.parse_args()

    if args.split == "test" and not args.allow_test:
        parser.error(
            "Test Set evaluation requires --allow-test "
            "(reserved for the final frozen comparison)."
        )

    if any(size < 1 for size in args.beam_sizes):
        parser.error("beam sizes must be positive")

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
    model.eval()

    print("=== Decoding Experiments ===")
    print("Checkpoint:", args.checkpoint)
    print("Checkpoint epoch:", checkpoint.get("epoch"))
    print("Device:", device, "| BF16:", use_bf16)
    print("Split:", args.split)
    print("Beam sizes:", args.beam_sizes)
    print("Length penalty:", args.length_penalty)
    print("TTA:", args.tta)

    dataset = RSICDDataset(args.split)

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_raw_batch,
        num_workers=args.num_workers,
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    summary_path = output_dir / f"{args.split}_decoding_summary.json"

    if summary_path.exists():
        with summary_path.open(encoding="utf-8") as f:
            summary = json.load(f)
    else:
        summary = []

    for beam_size in args.beam_sizes:
        name = (
            f"{args.split}_beam{beam_size}"
            f"_lp{args.length_penalty:g}"
            f"_tta-{args.tta}"
        )

        print(f"\n--- {name} ---")

        start = time.perf_counter()

        predictions = generate_predictions(
            model,
            loader,
            itos,
            device,
            beam_size=beam_size,
            length_penalty=args.length_penalty,
            tta=args.tta,
            use_bf16=use_bf16,
        )

        elapsed = time.perf_counter() - start

        if len(predictions) != len(dataset):
            raise RuntimeError(
                f"Incomplete predictions: "
                f"{len(predictions)}/{len(dataset)}"
            )

        prediction_path = output_dir / f"{name}_predictions.json"

        with prediction_path.open("w", encoding="utf-8") as f:
            json.dump(predictions, f, indent=2, ensure_ascii=False)

        results = evaluate(str(prediction_path), split=args.split)

        with (output_dir / f"{name}_metrics.json").open(
            "w", encoding="utf-8"
        ) as f:
            json.dump(results, f, indent=2)

        row = {
            "name": name,
            "checkpoint": str(args.checkpoint),
            "checkpoint_epoch": checkpoint.get("epoch"),
            "beam_size": beam_size,
            "length_penalty": args.length_penalty,
            "tta": args.tta,
            "seconds": round(elapsed, 1),
            "caption_stats": caption_statistics(predictions),
            "metrics": {
                group: results[group]["metrics"]
                for group in ("full", "clean")
                if group in results
            },
        }

        # Replace an earlier run with the same name.
        summary = [r for r in summary if r["name"] != name]
        summary.append(row)

        with summary_path.open("w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

        print(f"Time: {elapsed:.1f}s")
        print("Caption stats:", row["caption_stats"])

        for group, metrics in row["metrics"].items():
            print(
                f"{group.upper():>5} | "
                + " | ".join(
                    f"{k}: {v:.4f}" for k, v in metrics.items()
                )
            )

        for image_id in list(predictions)[:3]:
            print(f"  {image_id}: {predictions[image_id]}")

    print("\nSummary saved:", summary_path)


if __name__ == "__main__":
    main()
