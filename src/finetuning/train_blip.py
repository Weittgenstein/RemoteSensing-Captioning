"""
Track B: BLIP on RSICD (zero-shot baseline and fine-tuning).

Location:  src/finetuning/train_blip.py      Run from the repository root.

Modes
  Zero-shot baseline (no training):
      python -m src.finetuning.train_blip --zero_shot --output_dir runs/blip_zeroshot
  Fine-tuning:
      python -m src.finetuning.train_blip --output_dir runs/blip_base_full --epochs 8
  Re-generate / re-evaluate predictions of an existing fine-tuned run:
      python -m src.finetuning.train_blip --predict_only --output_dir runs/blip_base_full

Evaluation follows the team protocol (docs/EVALUATION_PIPELINE.md):
  * predictions are saved as {"<imgid>": "caption", ...} for every image in the split
  * reported metrics come from the shared pipeline src.evaluation.evaluate
    (PTB tokenisation, COCO BLEU/METEOR/ROUGE-L/CIDEr, Full + Clean validation)
  * the test set is used only when --eval_test is passed, after configurations are frozen

During fine-tuning, a fast internal CIDEr on Full validation (no Java) picks the best
epoch; the selected checkpoint is then evaluated with the shared pipeline.
"""

import argparse
import json
import math
import random
import re
import sys
import time
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from transformers import (
    BlipForConditionalGeneration,
    BlipProcessor,
    get_cosine_schedule_with_warmup,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.rsicd_dataset import RSICDDataset, collate_raw_batch  # noqa: E402


# --------------------------------------------------------------------------
# Arguments
# --------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description="BLIP on RSICD (Track B)")

    # mode
    p.add_argument("--zero_shot", action="store_true",
                   help="No training: evaluate the pretrained --model_name as-is")
    p.add_argument("--predict_only", action="store_true",
                   help="No training: evaluate output_dir/best")
    p.add_argument("--eval_test", action="store_true",
                   help="Also predict and evaluate the TEST split (final runs only)")
    p.add_argument("--skip_shared_eval", action="store_true",
                   help="Only write prediction files; run src.evaluation.evaluate yourself")

    # paths / model
    p.add_argument("--data_dir", default=None, help="Defaults to <repo>/data/rsicd")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--model_name", default="Salesforce/blip-image-captioning-base")

    # training
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--grad_accum", type=int, default=2)
    p.add_argument("--lr", type=float, default=3e-5, help="LR for text decoder / other params")
    p.add_argument("--vision_lr", type=float, default=1e-5, help="LR for the ViT encoder")
    p.add_argument("--weight_decay", type=float, default=0.05)
    p.add_argument("--warmup_ratio", type=float, default=0.05)
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--freeze_vision", action="store_true", help="Ablation: train decoder only")
    p.add_argument("--patience", type=int, default=3, help="Early stopping on val CIDEr")
    p.add_argument("--track_val_loss", action="store_true",
                   help="Also record teacher-forced validation loss every epoch (Track A protocol: "
                        "first reference caption, token-averaged). Does not change training.")

    # data strategy
    p.add_argument("--caption_sampling", choices=["random", "all"], default="random",
                   help="random: 1 random caption per image per epoch; "
                        "all: every (deduplicated) caption is its own sample")
    p.add_argument("--no_rotate_aug", action="store_true",
                   help="Disable 90-degree rotation + flip augmentation")
    p.add_argument("--prompt", default="",
                   help='Optional text prefix, e.g. "a remote sensing image of"')
    p.add_argument("--max_text_len", type=int, default=40)

    # generation
    p.add_argument("--num_beams", type=int, default=3)
    p.add_argument("--max_gen_len", type=int, default=30)
    p.add_argument("--min_gen_len", type=int, default=5)
    p.add_argument("--repetition_penalty", type=float, default=1.2)
    p.add_argument("--eval_batch_size", type=int, default=32)
    p.add_argument("--val_limit", type=int, default=None,
                   help="Debug only: per-epoch validation on the first N images")

    # misc
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", action="store_true", help="Resume training from output_dir/last.pt")
    return p.parse_args()


# --------------------------------------------------------------------------
# Utilities
# --------------------------------------------------------------------------
def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def clean_caption(text):
    """Lowercase, tidy spacing, drop the trailing ' .' common in RSICD."""
    text = text.lower().strip()
    text = re.sub(r"\s+([.,!?;:])", r"\1", text)
    text = re.sub(r"\s+", " ", text)
    return text.rstrip(" .")


def quick_tokenize(text):
    """Pure-Python tokeniser for the fast per-epoch check (no Java)."""
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    return " ".join(tokens) if tokens else "a"


def pick_amp_dtype():
    if not torch.cuda.is_available():
        return None
    major, _ = torch.cuda.get_device_capability()
    return torch.bfloat16 if major >= 8 else torch.float16


ROTATIONS = [None, Image.Transpose.ROTATE_90, Image.Transpose.ROTATE_180, Image.Transpose.ROTATE_270]


def dihedral_augment(image):
    """Random element of the dihedral group D4 (4 rotations x optional flip)."""
    op = random.choice(ROTATIONS)
    if op is not None:
        image = image.transpose(op)
    if random.random() < 0.5:
        image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    return image


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
class CaptionTrainSet(Dataset):
    """Wraps the shared RSICDDataset to yield (image, caption) training pairs."""

    def __init__(self, base: RSICDDataset, sampling: str, augment: bool):
        self.base = base
        self.augment = augment
        self.captions = []
        for record in base.records:
            caps = [clean_caption(s["raw"]) for s in record["sentences"]]
            caps = [c for c in dict.fromkeys(caps) if c]  # dedupe, keep order
            self.captions.append(caps)

        if sampling == "all":
            self.index = [(i, j) for i, caps in enumerate(self.captions) for j in range(len(caps))]
        else:
            self.index = [(i, None) for i in range(len(self.captions))]

    def __len__(self):
        return len(self.index)

    def __getitem__(self, k):
        i, j = self.index[k]
        image = self.base[i]["image"]
        caps = self.captions[i]
        caption = caps[j] if j is not None else random.choice(caps)
        if self.augment:
            image = dihedral_augment(image)
        return image, caption


def make_train_collate(processor, prompt, max_len, bos_id):
    prompt_len = len(processor.tokenizer(prompt).input_ids) - 1 if prompt else 0

    def collate(batch):
        images, caps = zip(*batch)
        texts = [f"{prompt} {c}" if prompt else c for c in caps]
        enc = processor(
            images=list(images), text=texts,
            padding="longest", truncation=True, max_length=max_len,
            return_tensors="pt",
        )
        enc["input_ids"][:, 0] = bos_id  # BLIP decoder starts with [DEC]
        labels = enc["input_ids"].clone()
        labels[enc["attention_mask"] == 0] = -100
        if prompt_len:
            labels[:, :prompt_len] = -100
        enc["labels"] = labels
        return enc

    return collate


# --------------------------------------------------------------------------
# Generation
# --------------------------------------------------------------------------
@torch.no_grad()
def generate_captions(model, processor, dataset, args, device, amp_dtype, limit=None):
    """Returns (predictions, references), both keyed by str(imgid)."""
    model.eval()
    loader = DataLoader(dataset, batch_size=args.eval_batch_size, shuffle=False,
                        num_workers=args.num_workers, collate_fn=collate_raw_batch)
    preds, refs = {}, {}
    for batch in loader:
        images = batch["images"]
        if args.prompt:
            inputs = processor(images=images, text=[args.prompt] * len(images), return_tensors="pt")
        else:
            inputs = processor(images=images, return_tensors="pt")
        inputs = inputs.to(device)

        with torch.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
            out = model.generate(
                **inputs,
                num_beams=args.num_beams,
                max_length=args.max_gen_len,
                min_length=args.min_gen_len,
                repetition_penalty=args.repetition_penalty,
            )
        texts = processor.batch_decode(out, skip_special_tokens=True)

        for img_id, text, ref in zip(batch["image_ids"], texts, batch["references"]):
            text = text.strip()
            if args.prompt and text.lower().startswith(args.prompt.lower()):
                text = text[len(args.prompt):].strip()
            preds[str(img_id)] = clean_caption(text) or "a"
            refs[str(img_id)] = ref

        if limit is not None and len(preds) >= limit:
            break
    return preds, refs


def quick_cider(preds, refs):
    """Fast CIDEr for per-epoch model selection only (not for reporting)."""
    from pycocoevalcap.cider.cider import Cider
    gts = {k: [quick_tokenize(r) for r in refs[k]] for k in preds}
    res = {k: [quick_tokenize(preds[k])] for k in preds}
    score, _ = Cider().compute_score(gts, res)
    return float(score)


@torch.no_grad()
def validation_loss(model, collate, dataset, args, device, amp_dtype, clean_ids=None):
    """Teacher-forced loss on the first reference caption of every validation image,
    averaged over caption tokens (same protocol as Track A's validation loss).

    Plain cross-entropy, as in BLIP's training loss and in Track A. The loader has its own
    random generator, so recording this does not change the training run.
    """
    model.eval()
    loader = DataLoader(
        dataset, batch_size=args.eval_batch_size, shuffle=False, num_workers=args.num_workers,
        generator=torch.Generator().manual_seed(0),
        collate_fn=lambda b: ([s["image_id"] for s in b],
                              collate([(s["image"], clean_caption(s["references"][0]) or "a") for s in b])),
    )
    totals = {g: [0.0, 0] for g in ("full", "clean")}  # summed loss, tokens
    for image_ids, enc in loader:
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
            logits = model(pixel_values=enc["pixel_values"], input_ids=enc["input_ids"],
                           attention_mask=enc["attention_mask"]).logits
        logp = torch.log_softmax(logits[:, :-1].float(), dim=-1)
        targets = enc["labels"][:, 1:]
        mask = targets != -100
        nll = -logp.gather(-1, targets.clamp(min=0).unsqueeze(-1)).squeeze(-1)
        per_nll = (nll * mask).sum(1).tolist()
        per_tok = mask.sum(1).tolist()
        for i, image_id in enumerate(image_ids):
            groups = ("full", "clean") if clean_ids and str(image_id) in clean_ids else ("full",)
            for g in groups:
                totals[g][0] += per_nll[i]
                totals[g][1] += per_tok[i]
    out = {"val_loss": totals["full"][0] / totals["full"][1]}
    if totals["clean"][1]:
        out["clean_val_loss"] = totals["clean"][0] / totals["clean"][1]
    return out


def save_predictions(preds, path):
    ordered = {k: preds[k] for k in sorted(preds, key=int)}
    path.write_text(json.dumps(ordered, indent=2, ensure_ascii=False))


# --------------------------------------------------------------------------
# Shared evaluation
# --------------------------------------------------------------------------
def shared_evaluate(pred_path, split, out_path):
    """Run the team's src.evaluation pipeline on a prediction file."""
    import src.finetuning.meteor_fix  # noqa: F401  (Colab METEOR stray-line fix)
    from src.evaluation.evaluate import evaluate

    results = evaluate(str(pred_path), split)
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\n=== Shared evaluation: {split} ===")
    for group in ("full", "clean"):
        if group in results:
            g = results[group]
            print(f"{group.upper()} ({g['num_images']} images)")
            for metric, score in g["metrics"].items():
                print(f"  {metric:<8} {score:.4f}")
    print(f"Saved to {out_path}")


def predict_and_evaluate(model, processor, args, device, amp_dtype, out_dir):
    splits = ["val"] + (["test"] if args.eval_test else [])
    for split in splits:
        dataset = RSICDDataset(split=split, data_dir=args.data_dir)
        print(f"\nGenerating captions for {split} ({len(dataset)} images) ...")
        preds, _ = generate_captions(model, processor, dataset, args, device, amp_dtype)
        pred_path = out_dir / f"{split}_predictions.json"
        save_predictions(preds, pred_path)
        print(f"Saved {len(preds)} predictions to {pred_path}")
        for k in list(preds)[:3]:
            print(f"    [{k}] {preds[k]}")

        if args.skip_shared_eval:
            print(f"Evaluate with:\n  python -m src.evaluation.evaluate --predictions {pred_path} "
                  f"--split {split} --output {out_dir / f'{split}_metrics.json'}")
        else:
            shared_evaluate(pred_path, split, out_dir / f"{split}_metrics.json")


# --------------------------------------------------------------------------
# Optimizer
# --------------------------------------------------------------------------
def build_param_groups(model, lr, vision_lr, weight_decay):
    groups = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_vision = name.startswith("vision_model.")
        no_decay = p.ndim < 2 or "norm" in name.lower() or name.endswith(".bias")
        groups.setdefault((is_vision, no_decay), []).append(p)
    return [
        {"params": ps,
         "lr": vision_lr if is_vision else lr,
         "weight_decay": 0.0 if no_decay else weight_decay}
        for (is_vision, no_decay), ps in groups.items()
    ]


# --------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------
def train(args, device, amp_dtype, out_dir):
    processor = BlipProcessor.from_pretrained(args.model_name)
    model = BlipForConditionalGeneration.from_pretrained(args.model_name).to(device)
    if args.freeze_vision:
        for p in model.vision_model.parameters():
            p.requires_grad = False

    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable params: {n_train / 1e6:.1f}M")

    train_base = RSICDDataset(split="train", data_dir=args.data_dir)
    val_set = RSICDDataset(split="val", data_dir=args.data_dir)
    train_set = CaptionTrainSet(train_base, args.caption_sampling, augment=not args.no_rotate_aug)
    bos_id = model.config.text_config.bos_token_id
    train_loader = DataLoader(
        train_set, batch_size=args.batch_size, shuffle=True, drop_last=True,
        num_workers=args.num_workers, pin_memory=True,
        collate_fn=make_train_collate(processor, args.prompt, args.max_text_len, bos_id),
    )
    print(f"Train samples/epoch: {len(train_set)} ({args.caption_sampling}) | Val images: {len(val_set)}")

    clean_ids = None
    if args.track_val_loss:
        loss_collate = make_train_collate(processor, args.prompt, args.max_text_len, bos_id)
        try:
            from src.evaluation.references import load_reference_sets
            clean_ids = {str(i) for i in load_reference_sets("val")[1]["clean"]}
        except Exception as error:  # noqa: BLE001
            print(f"[warn] Clean Validation ids unavailable, recording Full val loss only: {error}")

    optimizer = torch.optim.AdamW(
        build_param_groups(model, args.lr, args.vision_lr, args.weight_decay))
    steps_per_epoch = math.ceil(len(train_loader) / args.grad_accum)
    total_steps = steps_per_epoch * args.epochs
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, int(args.warmup_ratio * total_steps), total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype == torch.float16)

    start_epoch, best_cider, best_epoch, bad_epochs, history = 0, -1.0, None, 0, []
    ckpt_path = out_dir / "last.pt"
    if args.resume and ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        scaler.load_state_dict(ckpt["scaler"])
        start_epoch, best_cider = ckpt["epoch"] + 1, ckpt["best_cider"]
        best_epoch = ckpt.get("best_epoch")
        bad_epochs, history = ckpt["bad_epochs"], ckpt["history"]
        print(f"Resumed after epoch {ckpt['epoch'] + 1}, best quick CIDEr {best_cider:.4f}")

    for epoch in range(start_epoch, args.epochs):
        model.train()
        t0, running, n_batches = time.time(), 0.0, 0
        optimizer.zero_grad(set_to_none=True)

        for step, batch in enumerate(train_loader):
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            with torch.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
                loss = model(**batch).loss / args.grad_accum
            scaler.scale(loss).backward()

            if (step + 1) % args.grad_accum == 0 or step + 1 == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            running += loss.item() * args.grad_accum
            n_batches += 1
            if (step + 1) % 100 == 0:
                print(f"  epoch {epoch + 1} step {step + 1}/{len(train_loader)} "
                      f"loss {running / n_batches:.4f}")

        train_loss = running / max(n_batches, 1)

        preds, refs = generate_captions(model, processor, val_set, args, device, amp_dtype,
                                        limit=args.val_limit)
        cider = quick_cider(preds, refs)
        record = {"epoch": epoch + 1, "train_loss": train_loss, "quick_val_cider": cider}
        if args.track_val_loss:
            record.update(validation_loss(model, loss_collate, val_set, args, device, amp_dtype, clean_ids))
        record["minutes"] = (time.time() - t0) / 60
        history.append(record)
        extra = "".join(f" | {k} {record[k]:.4f}" for k in ("val_loss", "clean_val_loss")
                        if k in record)
        print(f"Epoch {epoch + 1}: loss {train_loss:.4f} | quick val CIDEr {cider:.4f}{extra}")
        for k in list(preds)[:3]:
            print(f"    [{k}] pred: {preds[k]}\n          ref : {refs[k][0]}")

        if cider > best_cider:
            best_cider, best_epoch, bad_epochs = cider, epoch + 1, 0
            model.save_pretrained(out_dir / "best")
            processor.save_pretrained(out_dir / "best")
            print(f"  -> new best (epoch {best_epoch}) saved")
        else:
            bad_epochs += 1

        (out_dir / "history.json").write_text(json.dumps(history, indent=2))
        torch.save({
            "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
            "epoch": epoch, "best_cider": best_cider, "best_epoch": best_epoch,
            "bad_epochs": bad_epochs, "history": history,
        }, ckpt_path)

        if bad_epochs >= args.patience:
            print(f"Early stopping: no improvement for {args.patience} epochs")
            break

    print(f"\nTraining done. Best epoch {best_epoch} (quick val CIDEr {best_cider:.4f})")
    run_info = json.loads((out_dir / "run_info.json").read_text())
    run_info.update({"best_epoch": best_epoch, "checkpoint_selection": "max quick Full-val CIDEr"})
    (out_dir / "run_info.json").write_text(json.dumps(run_info, indent=2))


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main():
    sys.stdout.reconfigure(line_buffering=True)
    args = parse_args()
    set_seed(args.seed)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = pick_amp_dtype()
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(f"Device: {gpu} | AMP dtype: {amp_dtype}")

    mode = "zero_shot" if args.zero_shot else "predict_only" if args.predict_only else "finetune"
    if mode != "predict_only":
        run_info = {"mode": mode, "gpu": gpu, "torch": torch.__version__, **vars(args)}
        (out_dir / "run_info.json").write_text(json.dumps(run_info, indent=2))

    if mode == "finetune":
        train(args, device, amp_dtype, out_dir)
        torch.cuda.empty_cache()

    model_dir = args.model_name if mode == "zero_shot" else out_dir / "best"
    print(f"\nLoading {model_dir} for final predictions")
    processor = BlipProcessor.from_pretrained(model_dir)
    model = BlipForConditionalGeneration.from_pretrained(model_dir).to(device)
    predict_and_evaluate(model, processor, args, device, amp_dtype, out_dir)


if __name__ == "__main__":
    main()
