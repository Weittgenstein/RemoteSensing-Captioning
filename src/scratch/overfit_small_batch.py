import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence

from src.data.rsicd_dataset import RSICDDataset
from src.scratch.baseline_model import PAD_ID
from src.scratch.resnet_model import ARCHITECTURES, build_model
from src.scratch.train_baseline import (
    D_MODEL,
    MAX_LEN,
    build_vocabulary,
    configure_precision,
    decode_caption,
    encode_caption,
    get_autocast_context,
    prepare_images,
    set_seed,
)


def teacher_forced_loss(model, images, tokens, use_bf16):
    device = images.device

    with get_autocast_context(device, use_bf16):
        logits = model(images, tokens[:, :-1])

    return F.cross_entropy(
        logits.float().reshape(-1, logits.size(-1)),
        tokens[:, 1:].reshape(-1),
        ignore_index=PAD_ID,
    )


def main():
    parser = argparse.ArgumentParser(
        description="Small-batch overfitting test"
    )
    parser.add_argument(
        "--architecture",
        choices=sorted(ARCHITECTURES),
        default="v2_resnet18",
    )
    parser.add_argument("--num-images", type=int, default=8)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--precision",
        choices=["auto", "bf16", "fp32"],
        default="auto",
    )
    parser.add_argument(
        "--max-final-loss",
        type=float,
        default=0.1,
        help="Pass threshold for the final evaluation-mode loss",
    )
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--output", default=None)

    args = parser.parse_args()

    set_seed(args.seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    use_bf16 = configure_precision(device, args.precision)

    #built from training captions only.
    train_dataset = RSICDDataset("train")
    stoi, itos = build_vocabulary(train_dataset)

    samples = [train_dataset[i] for i in range(args.num_images)]

    images = prepare_images([s["image"] for s in samples], device)

    # One fixed target per image
    targets = [s["references"][0] for s in samples]
    tokens = pad_sequence(
        [encode_caption(caption, stoi) for caption in targets],
        batch_first=True,
        padding_value=PAD_ID,
    ).to(device)

    model = build_model({
        "architecture": args.architecture,
        "vocab_size": len(itos),
        "d_model": D_MODEL,
        "max_len": MAX_LEN,
    }).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=1e-4,
    )

    print("=== Small-Batch Overfitting Test ===")
    print("Architecture:", args.architecture)
    print("Device:", device, "| BF16:", use_bf16)
    print("Parameters:", f"{sum(p.numel() for p in model.parameters()):,}")
    print("Images:", args.num_images, "| Steps:", args.steps,
          "| Learning rate:", args.lr)
    print()

    history = []
    start = time.perf_counter()

    for step in range(1, args.steps + 1):
        model.train()

        loss = teacher_forced_loss(model, images, tokens, use_bf16)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        history.append({"step": step, "train_loss": loss.item()})

        if step == 1 or step % args.log_every == 0:
            print(f"Step {step:4d} | Loss {loss.item():.4f}", flush=True)

    elapsed = time.perf_counter() - start

    # Evaluation mode
    model.eval()

    with torch.no_grad():
        eval_loss = teacher_forced_loss(
            model, images, tokens, use_bf16
        ).item()

        with get_autocast_context(device, use_bf16):
            generated = model.generate(images)

    predictions = [decode_caption(ids, itos) for ids in generated]

    expected = [
        decode_caption(encode_caption(c, stoi)[1:].tolist(), itos)
        for c in targets
    ]

    exact = sum(p == e for p, e in zip(predictions, expected))

    print("\n=== Generated vs Target ===")
    for i, (p, e) in enumerate(zip(predictions, expected)):
        mark = "OK  " if p == e else "DIFF"
        print(f"[{mark}] {samples[i]['filename']}")
        print(f"   target:    {e}")
        print(f"   generated: {p}")

    passed = eval_loss <= args.max_final_loss and exact == len(samples)

    print("\n=== Summary ===")
    print(f"Initial train loss:  {history[0]['train_loss']:.4f}")
    print(f"Final train loss:    {history[-1]['train_loss']:.4f}")
    print(f"Final eval loss:     {eval_loss:.4f}"
          f"  (threshold {args.max_final_loss})")
    print(f"Exact caption match: {exact}/{len(samples)}")
    print(f"Time: {elapsed:.1f}s")
    print("RESULT:", "PASS" if passed else "FAIL")

    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)

        with output.open("w", encoding="utf-8") as f:
            json.dump({
                "architecture": args.architecture,
                "num_images": args.num_images,
                "steps": args.steps,
                "lr": args.lr,
                "seed": args.seed,
                "bf16": use_bf16,
                "final_eval_loss": eval_loss,
                "exact_match": exact,
                "passed": passed,
                "seconds": round(elapsed, 1),
                "history": history,
                "examples": [
                    {
                        "filename": s["filename"],
                        "target": e,
                        "generated": p,
                    }
                    for s, e, p in zip(samples, expected, predictions)
                ],
            }, f, indent=2, ensure_ascii=False)

        print("Saved:", output)

    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
