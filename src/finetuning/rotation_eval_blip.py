"""
Rotation robustness of a BLIP captioning model on RSICD validation.

Same protocol and output format as Track A's src/scratch/rotation_eval.py:
every validation image is captioned in each D4 orientation, each view is scored
with the unified evaluation pipeline, and caption consistency is the share of
images whose caption is identical to the caption for the original orientation.

Location:  src/finetuning/rotation_eval_blip.py      Run from the repository root.

    python -m src.finetuning.rotation_eval_blip \
        --model_dir /content/drive/MyDrive/rsicd_runs/v2_blip_base_full/best \
        --name blip_base_full --include_flips \
        --output_dir /content/drive/MyDrive/rsicd_runs/rotation_eval

Each view's predictions are saved as soon as they are generated. If the run is
interrupted (e.g. Colab GPU quota), re-run the same command: finished views are
reused and only the missing ones are generated.
"""

import argparse
import json
import sys
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader
from transformers import BlipForConditionalGeneration, BlipProcessor

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.rsicd_dataset import RSICDDataset, collate_raw_batch  # noqa: E402
from src.finetuning.train_blip import clean_caption, pick_amp_dtype  # noqa: E402

_T = Image.Transpose

# Same names and order as src/scratch/rotation_eval.py. Rotations are
# counter-clockwise (torch.rot90 on H, W == PIL ROTATE_*); "flip_" views mirror
# left-right after rotating (torch.flip on W == PIL FLIP_LEFT_RIGHT).
VIEWS = [
    ("rot0", None),
    ("rot90", _T.ROTATE_90),
    ("rot180", _T.ROTATE_180),
    ("rot270", _T.ROTATE_270),
    ("flip_rot0", None),
    ("flip_rot90", _T.ROTATE_90),
    ("flip_rot180", _T.ROTATE_180),
    ("flip_rot270", _T.ROTATE_270),
]


def transform(image, name, rotation):
    if rotation is not None:
        image = image.transpose(rotation)
    if name.startswith("flip_"):
        image = image.transpose(_T.FLIP_LEFT_RIGHT)
    return image


@torch.no_grad()
def predict_view(model, processor, loader, name, rotation, args, device, amp_dtype):
    predictions = {}
    for batch in loader:
        images = [transform(img, name, rotation) for img in batch["images"]]
        inputs = processor(images=images, return_tensors="pt").to(device)
        with torch.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
            out = model.generate(
                **inputs,
                num_beams=args.num_beams,
                max_length=args.max_gen_len,
                min_length=args.min_gen_len,
                repetition_penalty=args.repetition_penalty,
            )
        texts = processor.batch_decode(out, skip_special_tokens=True)
        for image_id, text in zip(batch["image_ids"], texts):
            predictions[str(image_id)] = clean_caption(text) or "a"
    return predictions


def checkpoint_epoch(model_dir):
    info = Path(model_dir).parent / "run_info.json"
    if info.exists():
        return json.loads(info.read_text()).get("best_epoch")
    return None


def main():
    sys.stdout.reconfigure(line_buffering=True)
    p = argparse.ArgumentParser(description="BLIP caption quality and consistency under rotation")
    p.add_argument("--model_dir", required=True,
                   help="Fine-tuned checkpoint folder (.../best) or a Hugging Face model name")
    p.add_argument("--name", required=True, help="Model label used in output files")
    p.add_argument("--include_flips", action="store_true",
                   help="Also evaluate the four mirrored views (8 views in total)")
    p.add_argument("--output_dir", default="runs/rotation_eval")
    p.add_argument("--data_dir", default=None)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--num_workers", type=int, default=2)
    # Defaults match the Track B evaluation settings (train_blip.py)
    p.add_argument("--num_beams", type=int, default=3)
    p.add_argument("--max_gen_len", type=int, default=30)
    p.add_argument("--min_gen_len", type=int, default=5)
    p.add_argument("--repetition_penalty", type=float, default=1.2)
    p.add_argument("--skip_shared_eval", action="store_true",
                   help="Only generate predictions (debugging)")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = pick_amp_dtype()
    views = VIEWS if args.include_flips else VIEWS[:4]
    epoch = checkpoint_epoch(args.model_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=== Rotation Robustness Test (BLIP) ===")
    print(f"Model: {args.name} | Checkpoint: {args.model_dir} | Epoch: {epoch}")
    print(f"Views: {[v for v, _ in views]} | Beams: {args.num_beams} | Device: {device}")

    processor = model = None
    dataset = RSICDDataset(split="val", data_dir=args.data_dir)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, collate_fn=collate_raw_batch)

    predictions = {}
    for name, rotation in views:
        path = out_dir / f"{args.name}_{name}_predictions.json"
        if path.exists():
            predictions[name] = json.loads(path.read_text(encoding="utf-8"))
            if len(predictions[name]) == len(dataset):
                print(f"{name:>12} | reusing {path.name}")
                continue
        if model is None:
            processor = BlipProcessor.from_pretrained(args.model_dir)
            model = BlipForConditionalGeneration.from_pretrained(args.model_dir).to(device).eval()
        print(f"{name:>12} | generating captions ...")
        predictions[name] = predict_view(model, processor, loader, name, rotation,
                                         args, device, amp_dtype)
        path.write_text(json.dumps(predictions[name], indent=2, ensure_ascii=False), encoding="utf-8")

    if args.skip_shared_eval:
        print("Predictions saved; shared evaluation skipped.")
        return

    import src.finetuning.meteor_fix  # noqa: F401  (Colab METEOR stray-line fix)
    from src.evaluation.evaluate import evaluate

    original = predictions["rot0"]
    rows = []
    for name, _ in views:
        results = evaluate(str(out_dir / f"{args.name}_{name}_predictions.json"), split="val")
        same = sum(predictions[name][i] == original[i] for i in original)
        row = {
            "model": args.name,
            "checkpoint_epoch": epoch,
            "view": name,
            "num_beams": args.num_beams,
            "same_caption_as_original": same / len(original),
            "metrics": {g: results[g]["metrics"] for g in ("full", "clean")},
        }
        rows.append(row)
        print(f"{name:>12} | same as original: {row['same_caption_as_original']:.1%} | "
              f"Full CIDEr {row['metrics']['full']['CIDEr']:.4f} | "
              f"Clean CIDEr {row['metrics']['clean']['CIDEr']:.4f} | "
              f"Full BLEU-4 {row['metrics']['full']['BLEU-4']:.4f}")

    for group in ("full", "clean"):
        scores = [r["metrics"][group]["CIDEr"] for r in rows]
        print(f"{group.upper()} CIDEr across views: mean {sum(scores) / len(scores):.4f}, "
              f"min {min(scores):.4f}, max {max(scores):.4f}")
    rotated = [r["same_caption_as_original"] for r in rows if r["view"] != "rot0"]
    print(f"Mean consistency over rotated views: {sum(rotated) / len(rotated):.1%}")

    changed = [i for i in original if any(predictions[n][i] != original[i] for n in predictions)]
    examples = {i: {n: predictions[n][i] for n in predictions} for i in changed[:10]}
    summary_path = out_dir / f"{args.name}_rotation_summary.json"
    summary_path.write_text(json.dumps({"views": rows, "changed_examples": examples},
                                       indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nSummary saved:", summary_path)


if __name__ == "__main__":
    main()
