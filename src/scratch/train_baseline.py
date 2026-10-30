
import argparse
import json
import random
import shutil
from collections import Counter
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader

from src.data.rsicd_dataset import (
    RSICDDataset,
    collate_raw_batch,
)
from src.evaluation.evaluate import evaluate
from src.scratch.baseline_model import (
    ScratchBaseline,
    PAD_ID,
    BOS_ID,
    EOS_ID,
    UNK_ID,
)


MAX_LEN = 40
D_MODEL = 256
SPECIAL_TOKENS = ["<pad>", "<bos>", "<eos>", "<unk>"]


# ---------------------------------------------------------
# 1. Reproducibility
# ---------------------------------------------------------

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_rng_state():
    """Save random generator states for checkpoint resume."""
    np_state = np.random.get_state()

    state = {
        "python": random.getstate(),
        "numpy": (
            np_state[0],
            np_state[1].tolist(),
            int(np_state[2]),
            int(np_state[3]),
            float(np_state[4]),
        ),
        "torch": torch.get_rng_state(),
    }

    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()

    return state


def restore_rng_state(state):
    """Restore RNG state saved at an epoch boundary."""
    random.setstate(state["python"])

    np_state = state["numpy"]

    np.random.set_state((
        np_state[0],
        np.asarray(np_state[1], dtype=np.uint32),
        np_state[2],
        np_state[3],
        np_state[4],
    ))

    torch.set_rng_state(state["torch"])

    if torch.cuda.is_available() and "cuda" in state:
        cuda_states = state["cuda"]

        if len(cuda_states) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all(cuda_states)
        else:
            print(
                "Warning: CUDA device count changed. "
                "CUDA RNG state was not restored."
            )


# ---------------------------------------------------------
# 2. Vocabulary and tokenization
# ---------------------------------------------------------

def build_vocabulary(train_dataset, min_freq=2):
    """Build vocabulary using training references only."""
    counter = Counter()

    for record in train_dataset.records:
        for sentence in record["sentences"]:
            counter.update(sentence["raw"].lower().split())

    words = sorted(
        word for word, count in counter.items()
        if count >= min_freq
    )

    itos = SPECIAL_TOKENS + words
    stoi = {
        word: idx
        for idx, word in enumerate(itos)
    }

    return stoi, itos


def encode_caption(caption, stoi):
    words = caption.lower().split()[:MAX_LEN - 2]

    return torch.tensor(
        [BOS_ID]
        + [stoi.get(word, UNK_ID) for word in words]
        + [EOS_ID],
        dtype=torch.long,
    )


def decode_caption(token_ids, itos):
    words = []

    for token_id in token_ids:
        if token_id == EOS_ID:
            break

        if token_id not in (PAD_ID, BOS_ID):
            words.append(itos[token_id])

    return " ".join(words)


# ---------------------------------------------------------
# 3. Data preprocessing
# ---------------------------------------------------------

def prepare_images(images, device):
    tensors = []

    for image in images:
        array = np.asarray(
            image, dtype=np.uint8
        ).copy()

        tensor = (
            torch.from_numpy(array)
            .permute(2, 0, 1)
            .float()
            / 255.0
        )

        tensors.append(tensor)

    return torch.stack(tensors).to(device)


def prepare_batch(batch, stoi, device, training):
    images = prepare_images(batch["images"], device)

    # Training: randomly choose one of five references.
    # Validation: consistently use the first reference.
    captions = [
        random.choice(refs) if training else refs[0]
        for refs in batch["references"]
    ]

    tokens = pad_sequence(
        [
            encode_caption(caption, stoi)
            for caption in captions
        ],
        batch_first=True,
        padding_value=PAD_ID,
    ).to(device)

    return images, tokens


# ---------------------------------------------------------
# 4. Mixed precision
# ---------------------------------------------------------

def get_autocast_context(device, use_bf16):
    if use_bf16:
        return torch.autocast(
            device_type="cuda",
            dtype=torch.bfloat16,
        )

    return nullcontext()


def configure_precision(device, precision):
    bf16_supported = (
        device.type == "cuda"
        and torch.cuda.is_bf16_supported()
    )

    if precision == "bf16" and not bf16_supported:
        raise RuntimeError(
            "BF16 requested, but the current GPU "
            "does not support BF16."
        )

    if precision == "fp32":
        return False

    return bf16_supported


# ---------------------------------------------------------
# 5. Training and validation
# ---------------------------------------------------------

def run_epoch(
    model,
    loader,
    stoi,
    device,
    optimizer=None,
    use_bf16=False,
):
    training = optimizer is not None
    model.train(training)

    total_loss = 0.0
    total_tokens = 0

    for batch in loader:
        images, tokens = prepare_batch(
            batch, stoi, device, training
        )

        decoder_input = tokens[:, :-1]
        targets = tokens[:, 1:]

        with torch.set_grad_enabled(training):
            with get_autocast_context(device, use_bf16):
                logits = model(images, decoder_input)

                loss_sum = F.cross_entropy(
                    logits.reshape(
                        -1, logits.size(-1)
                    ),
                    targets.reshape(-1),
                    ignore_index=PAD_ID,
                    reduction="sum",
                )

                token_count = targets.ne(PAD_ID).sum()
                loss = loss_sum / token_count

            if training:
                optimizer.zero_grad(set_to_none=True)

                loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=1.0,
                )

                optimizer.step()

        total_loss += loss_sum.item()
        total_tokens += token_count.item()

    return total_loss / total_tokens


# ---------------------------------------------------------
# 6. Caption generation
# ---------------------------------------------------------

@torch.no_grad()
def predict_validation(
    model,
    loader,
    itos,
    device,
    use_bf16=False,
):
    model.eval()
    predictions = {}

    for batch in loader:
        images = prepare_images(
            batch["images"], device
        )

        with get_autocast_context(device, use_bf16):
            generated = model.generate(images)

        for image_id, token_ids in zip(
            batch["image_ids"], generated
        ):
            predictions[str(image_id)] = decode_caption(
                token_ids, itos
            )

    return predictions


# ---------------------------------------------------------
# 7. Checkpoint and backup utilities
# ---------------------------------------------------------

def atomic_save_checkpoint(state, path):
    """Write a checkpoint before replacing the target."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    temporary = path.with_name(
        f".{path.name}.tmp"
    )

    try:
        torch.save(state, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def backup_file(source, backup_dir):
    """Copy a completed file to persistent storage."""
    if backup_dir is None:
        return

    source = Path(source)
    backup_dir = Path(backup_dir)

    backup_dir.mkdir(parents=True, exist_ok=True)

    destination = backup_dir / source.name

    if source.resolve() == destination.resolve():
        return

    temporary = destination.with_name(
        f".{destination.name}.tmp"
    )

    try:
        shutil.copy2(source, temporary)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def load_checkpoint(path):
    """Load a trusted, locally created training checkpoint."""
    return torch.load(
        path,
        map_location="cpu",
        weights_only=True,
    )


# ---------------------------------------------------------
# 8. Main training pipeline
# ---------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Train a CNN-Transformer RSICD baseline"
    )

    parser.add_argument(
        "--epochs", type=int, default=15
    )

    parser.add_argument(
        "--batch-size", type=int, default=32
    )

    parser.add_argument(
        "--lr", type=float, default=3e-4
    )

    parser.add_argument(
        "--seed", type=int, default=42
    )

    parser.add_argument(
        "--num-workers", type=int, default=2
    )

    parser.add_argument(
        "--precision",
        choices=["auto", "bf16", "fp32"],
        default="auto",
    )

    parser.add_argument(
        "--output-dir",
        default="runs/scratch_baseline",
    )

    parser.add_argument(
        "--backup-dir",
        default=None,
        help="Persistent directory for checkpoint backups",
    )

    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from latest checkpoint",
    )

    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1:
        parser.error("epochs and batch-size must be positive")

    if args.lr <= 0 or args.num_workers < 0:
        parser.error("lr must be positive; workers >= 0")

    set_seed(args.seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    use_bf16 = configure_precision(
        device, args.precision
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    backup_dir = (
        Path(args.backup_dir)
        if args.backup_dir
        else None
    )

    if backup_dir is not None:
        backup_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

    best_path = output_dir / "best.pt"
    latest_path = output_dir / "latest.pt"
    history_path = output_dir / "history.json"

    print("=== From-Scratch Baseline ===")
    print("Device:", device)

    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    print("BF16 enabled:", use_bf16)
    print("Batch size:", args.batch_size)
    print("Epochs:", args.epochs)
    print("Output directory:", output_dir)

    if backup_dir:
        print("Backup directory:", backup_dir)

    # --------------------------------------------------
    # Dataset
    # --------------------------------------------------

    train_dataset = RSICDDataset("train")
    val_dataset = RSICDDataset("val")

    stoi, itos = build_vocabulary(train_dataset)

    print("Training images:", len(train_dataset))
    print("Validation images:", len(val_dataset))
    print("Vocabulary size:", len(itos))

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_raw_batch,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_raw_batch,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    # --------------------------------------------------
    # Model
    # --------------------------------------------------

    model = ScratchBaseline(
        vocab_size=len(itos),
        d_model=D_MODEL,
        max_len=MAX_LEN,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=1e-4,
    )

    num_params = sum(
        p.numel()
        for p in model.parameters()
    )

    print("Model parameters:", num_params)

    training_config = {
        "seed": args.seed,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "max_len": MAX_LEN,
        "d_model": D_MODEL,
    }

    model_config = {
        "vocab_size": len(itos),
        "d_model": D_MODEL,
        "max_len": MAX_LEN,
    }

    # --------------------------------------------------
    # Resume
    # --------------------------------------------------

    start_epoch = 1
    best_val_loss = float("inf")
    best_epoch = 0
    history = []

    if args.resume:
        resume_path = latest_path

        # Persistent backup is preferred when available.
        if backup_dir is not None:
            backup_latest = backup_dir / "latest.pt"

            if backup_latest.exists():
                resume_path = backup_latest

        if not resume_path.exists():
            raise FileNotFoundError(
                f"No checkpoint available: {resume_path}"
            )

        checkpoint = load_checkpoint(resume_path)

        if checkpoint["itos"] != itos:
            raise ValueError(
                "Vocabulary mismatch. Cannot safely resume."
            )

        if checkpoint["training_config"] != training_config:
            raise ValueError(
                "Training configuration mismatch. "
                "Use the original seed, batch size, "
                "learning rate, and model dimensions."
            )

        model.load_state_dict(
            checkpoint["model_state"]
        )

        optimizer.load_state_dict(
            checkpoint["optimizer_state"]
        )

        start_epoch = checkpoint["epoch"] + 1
        best_val_loss = checkpoint["best_val_loss"]
        best_epoch = checkpoint["best_epoch"]
        history = checkpoint["history"]

        # Restore best checkpoint from persistent storage.
        if backup_dir is not None:
            backup_best = backup_dir / "best.pt"

            if backup_best.exists():
                if backup_best.resolve() != best_path.resolve():
                    shutil.copy2(backup_best, best_path)

        if not best_path.exists():
            raise FileNotFoundError(
                "Best checkpoint is missing. "
                "Restore best.pt before resuming."
            )

        saved_best = load_checkpoint(best_path)

        if saved_best["epoch"] != best_epoch:
            raise RuntimeError(
                "best.pt and latest.pt are inconsistent. "
                "Check the checkpoint backups."
            )

        if "rng_state" in checkpoint:
            restore_rng_state(checkpoint["rng_state"])
        else:
            print(
                "Warning: RNG state missing from checkpoint."
            )

        print(
            f"Resuming from epoch {start_epoch} "
            f"(previous best: epoch {best_epoch})"
        )

    else:
        # Prevent accidental overwriting of a previous run.
        if best_path.exists() or latest_path.exists():
            raise FileExistsError(
                "Existing checkpoints found in output-dir. "
                "Use --resume or choose another output-dir."
            )

        if backup_dir is not None:
            if (
                (backup_dir / "best.pt").exists()
                or (backup_dir / "latest.pt").exists()
            ):
                raise FileExistsError(
                    "Backup directory already contains checkpoints. "
                    "Use --resume or another backup-dir."
                )

    # --------------------------------------------------
    # Training loop
    # --------------------------------------------------

    for epoch in range(start_epoch, args.epochs + 1):

        train_loss = run_epoch(
            model=model,
            loader=train_loader,
            stoi=stoi,
            device=device,
            optimizer=optimizer,
            use_bf16=use_bf16,
        )

        val_loss = run_epoch(
            model=model,
            loader=val_loader,
            stoi=stoi,
            device=device,
            use_bf16=use_bf16,
        )

        print(
            f"Epoch {epoch:02d}/{args.epochs} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f}",
            flush=True,
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
        })

        # ----------------------------------------------
        # Best checkpoint
        # ----------------------------------------------

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch

            best_state = {
                "model_state": model.state_dict(),
                "itos": itos,
                "epoch": epoch,
                "val_loss": val_loss,
                "model_config": model_config,
            }

            atomic_save_checkpoint(
                best_state, best_path
            )

            backup_file(best_path, backup_dir)

            print(
                f"  Saved best checkpoint "
                f"(epoch {epoch})",
                flush=True,
            )

        # ----------------------------------------------
        # Latest checkpoint for training resume
        # ----------------------------------------------

        latest_state = {
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "itos": itos,
            "epoch": epoch,
            "best_epoch": best_epoch,
            "best_val_loss": best_val_loss,
            "history": history,
            "training_config": training_config,
            "model_config": model_config,
            "rng_state": get_rng_state(),
        }

        atomic_save_checkpoint(
            latest_state, latest_path
        )

        backup_file(latest_path, backup_dir)

        with history_path.open(
            "w", encoding="utf-8"
        ) as f:
            json.dump(history, f, indent=2)

        backup_file(history_path, backup_dir)

    # --------------------------------------------------
    # Load best checkpoint
    # --------------------------------------------------

    checkpoint = load_checkpoint(best_path)

    model.load_state_dict(
        checkpoint["model_state"]
    )

    print("\n=== Best Checkpoint ===")
    print("Best epoch:", checkpoint["epoch"])
    print(
        "Best Val Loss:",
        f"{checkpoint['val_loss']:.4f}",
    )

    # --------------------------------------------------
    # Generate validation captions
    # --------------------------------------------------

    print("\nGenerating validation captions...")

    predictions = predict_validation(
        model=model,
        loader=val_loader,
        itos=itos,
        device=device,
        use_bf16=use_bf16,
    )

    if len(predictions) != len(val_dataset):
        raise RuntimeError(
            "Incomplete validation predictions: "
            f"{len(predictions)}/{len(val_dataset)}"
        )

    prediction_path = (
        output_dir / "val_predictions.json"
    )

    with prediction_path.open(
        "w", encoding="utf-8"
    ) as f:
        json.dump(
            predictions,
            f,
            indent=2,
            ensure_ascii=False,
        )

    backup_file(prediction_path, backup_dir)

    print("Saved predictions:", prediction_path)

    # Show a few qualitative examples.
    print("\n=== Sample Predictions ===")

    for image_id in list(predictions.keys())[:5]:
        print(
            f"Image {image_id}: "
            f"{predictions[image_id]}"
        )

    # --------------------------------------------------
    # Unified Full/Clean Validation Evaluation
    # --------------------------------------------------

    print("\nRunning unified evaluation...")

    results = evaluate(
        str(prediction_path),
        split="val",
    )

    metrics_path = output_dir / "val_metrics.json"

    with metrics_path.open(
        "w", encoding="utf-8"
    ) as f:
        json.dump(results, f, indent=2)

    backup_file(metrics_path, backup_dir)

    print("\n=== Baseline Evaluation ===")

    for group_name in ("full", "clean"):
        group = results[group_name]

        print(
            f"\n{group_name.upper()} "
            f"({group['num_images']} images)"
        )

        for name, score in group["metrics"].items():
            print(f"{name}: {score:.4f}")

    print("\nTraining and evaluation completed.")
    print("Results directory:", output_dir)


if __name__ == "__main__":
    main()
