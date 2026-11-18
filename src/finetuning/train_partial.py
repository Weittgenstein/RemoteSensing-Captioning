"""
Examples
  Decoder-only (no augmentation):
      python -m src.finetuning.train_partial --partial_mode decoder_only \\
          --run_name partial_frozen_ViT

  LoRA:
      python -m src.finetuning.train_partial --partial_mode lora --run_name partial_lora

  Ablation with rotation augmentation:
      python -m src.finetuning.train_partial --partial_mode decoder_only \\
          --run_name frozen_ViT_rotation --rotate_aug

  Robustness challenges on an existing best/ checkpoint:
      python -m src.finetuning.train_partial --challenges_only \\
          --run_name partial_frozen_ViT
"""
from __future__ import annotations
import argparse
import json
import math
import random
import re
import sys
import time
from pathlib import Path
import gc
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from tqdm.auto import tqdm
from transformers import (
    BlipForConditionalGeneration,
    BlipProcessor,
    get_cosine_schedule_with_warmup,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.rsicd_dataset import RSICDDataset, collate_raw_batch
from src.evaluation.evaluate import evaluate
from src.evaluation.metrics import compute_coco_metrics
from src.evaluation.references import load_reference_sets

RESULTS = Path(PROJECT_ROOT/"results")
RESULTS.mkdir(parents=True, exist_ok=True)

# evaluation metrics used in unified evaluation pipeline
METRICS = ["BLEU-1", "BLEU-2", "BLEU-3", "BLEU-4", "METEOR", "ROUGE-L", "CIDEr"]
MODEL = "Salesforce/blip-image-captioning-base"
# D4 dihedral group for augmentation
ROTATIONS = [None, Image.Transpose.ROTATE_90, Image.Transpose.ROTATE_180, Image.Transpose.ROTATE_270]
VIEWS = [
    ("rot0", None),
    ("rot90", Image.Transpose.ROTATE_90),
    ("rot180", Image.Transpose.ROTATE_180),
    ("rot270", Image.Transpose.ROTATE_270),
    ("flip_rot0", None),
    ("flip_rot90", Image.Transpose.ROTATE_90),
    ("flip_rot180", Image.Transpose.ROTATE_180),
    ("flip_rot270", Image.Transpose.ROTATE_270),
]
VIEW_ROTATIONS = dict(VIEWS)
CHALLENGE_SPLIT = "val"
ROTATION_DIR = RESULTS/"rotation_eval"
SCALES = [0.75, 1.0, 1.25]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Training configuration
@dataclass
class PartialTrainConfig:
    model_name: str = MODEL
    data_dir: str | None = None
    output_dir: str = str(RESULTS/"blip_partial_freeze_encoder")
    # decoder_only: freeze ViT, train MED. Lora: freeze all, PEFT on attention Query/Value
    partial_mode: str = "decoder_only"
    epochs: int = 8
    patience: int = 3
    batch_size: int = 16
    grad_accum: int = 2
    decoder_lr: float = 3e-5
    weight_decay: float = 0.05
    warmup_ratio: float = 0.05
    max_grad_norm: float = 1.0
    # ablation
    rotate_aug: bool = False
    scale_aug: bool = False
    scale_range: tuple = (0.75, 1.25)
    scale_prob: float = 0.5
    balanced_sampling: bool = False
    max_text_len: int = 40
    caption_sampling: str = "random"
    num_workers: int = 2
    seed: int = 42

    # decoding params matching with zero-shot
    num_beams: int = 3
    max_gen_len: int = 30
    min_gen_len: int = 5
    repetition_penalty: float = 1.2
    eval_batch_size: int = 32

    # LoRA params
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_lr: float = 1e-4

    eval_test_after_train: bool = False
    run_challenges_after_train: bool = False

    def get_run_info(self):
        return {
            "checkpoint_selection": "max Full-val CIDEr (PTB tokenzier + CIDEr)",
            **asdict(self)
        }
    
    def get_decode_args(self):  
        return dict(
            num_beams = self.num_beams,
            max_length = self.max_gen_len,
            min_length = self.min_gen_len,
            repetition_penalty = self.repetition_penalty
        )
    
def make_new_config(partial_mode, run_name, results_dir, **overrides):
    results_dir = Path(results_dir) if results_dir else RESULTS
    return PartialTrainConfig(partial_mode=partial_mode, output_dir=str(results_dir/run_name), **overrides)

def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def pick_amp_dtype():
    if not torch.cuda.is_available():
        return None
    major, _ = torch.cuda.get_device_capability()
    return torch.bfloat16 if major >= 8 else torch.float16

def clean_caption(caption):
    caption = caption.lower().strip()
    caption = re.sub(r"\s+([.,!?;:])", r"\1", caption)
    caption = re.sub(r"\s+", " ", caption)
    return caption.rstrip(" .")

def val_cider_ptb(preds, refs):
    # PTB CIDEr used on val generations which is used to pick best of each epoch
    from pycocoevalcap.cider.cider import Cider
    from pycocoevalcap.tokenizer.ptbtokenizer import PTBTokenizer

    if set(preds) != set(refs):
        raise ValueError("Sets of prediction ids mismatch with reference ids")
    
    ids = sorted(preds.keys())
    gts = {i : [{"caption": c} for c in refs[i]] for i in ids}
    res = {i : [{"caption": preds[i]}] for i in ids}

    token = PTBTokenizer()
    gts = token.tokenize(gts)
    res = token.tokenize(res)
    score, _ = Cider().compute_score(gts, res)
    return float(score)

def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))

def full_clean_table(run_dir):
    res = load_json(run_dir / "val_metrics.json")
    return pd.DataFrame({
        "Metric": METRICS,
        "Full Validation": [res["full"]["metrics"][m] for m in METRICS],
        "Clean Validation": [res["clean"]["metrics"][m] for m in METRICS],
    })

def dihedral_augment(image):
    op = random.choice(ROTATIONS)
    if op is not None:
        image = image.transpose(op)
    if random.random() < 0.5:
        image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    return image

def scene_category(filename):
    return filename.rsplit(".", 1)[0].rsplit("_", 1)[0].lower()

def scale_augment(image, scale_range=(0.75, 1.25)):
    s = random.uniform(*scale_range)
    w, h = image.size
    nw, nh = max(1, int(w * s)), max(1, int(h * s))
    resized = image.resize((nw, nh), Image.BICUBIC)
    canvas = Image.new("RGB", (w, h), (0,0,0))
    canvas.paste(resized, ((w - nw) // 2, (h - nh) // 2))
    return canvas

# wrapper for training set with different augmentation options
class CaptionTrainSet(Dataset):
    def __init__(self, split, data_dir, sampling="random", rotate_aug=True,
                scale_aug=False, scale_range=(0.75, 1.25), scale_prob=0.5):
        self.base = RSICDDataset(split=split, data_dir=data_dir)
        self.rotate_aug = rotate_aug and split == "train"
        self.scale_aug = scale_aug and split == "train"
        self.scale_range = scale_range
        self.scale_prob = scale_prob
        
        self.captions = []
        self.categories = []
        for record in self.base.records:
            caps = [clean_caption(s["raw"]) for s in record["sentences"]]
            caps = [c for c in dict.fromkeys(caps) if c]
            self.captions.append(caps)
            self.categories.append(scene_category(record["filename"]))

        if sampling == "all":
            self.index = [(i, j) for i, caps in enumerate(self.captions) for j in range(len(caps))]
        else:
            self.index = [(i, None) for i in range(len(self.captions))]
        self.index_categories = [self.categories[i] for i, _ in self.index]
    
    def __len__(self):
        return len(self.index)

    def __getitem__(self, k):
        i, j = self.index[k]
        sample = self.base[i]
        image = sample["image"]
        if self.rotate_aug:
            image = dihedral_augment(image)
        if self.scale_aug and random.random() < self.scale_prob:
            image = scale_augment(image, self.scale_range)
        caps = self.captions[i]
        caption = caps[j] if j is not None else random.choice(caps)
        return {"image": image, "caption": caption, "image_id": sample["image_id"]}

# get fixed transformed dataset
class EvalTransformDataset(Dataset):
    def __init__(self, split, data_dir, view="rot0", scale=1.0):
        self.base = RSICDDataset(split=split, data_dir=data_dir)
        self.rotation = VIEW_ROTATIONS[view]
        self.flip = view.startswith("flip_")
        self.scale = scale

    def __len__(self):
        return len(self.base)
    
    def __transform(self, img):
        if self.rotation is not None:
            img = img.transpose(self.rotation)
        if self.flip:
            img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)

        if self.scale != 1.0:
            w, h = img.size
            nw, nh = max(1, int(w * self.scale)), max(1, int(h * self.scale))
            img = img.resize((nw, nh), Image.BICUBIC)

            canvas = Image.new("RGB", (w, h), (0, 0, 0))
            canvas.paste(img, ((w - nw) // 2, (h - nh) // 2))
            img = canvas
        
        return img
    
    def __getitem__(self, index):
        s = self.base[index]
        return {
            "image_id": s["image_id"],
            "filename": s["filename"],
            "image": self.__transform(s["image"]),
            "references": s["references"]
        }
    
def load_blip_checkpoint(checkpt_dir, base_model=MODEL, partial_mode=None):
    checkpt_dir = Path(checkpt_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if (checkpt_dir/"adapter_config.json").is_file():
        from peft import PeftModel

        processor = BlipProcessor.from_pretrained(checkpt_dir)
        base = BlipForConditionalGeneration.from_pretrained(base_model)
        model = PeftModel.from_pretrained(base, checkpt_dir)
    else:
        processor = BlipProcessor.from_pretrained(checkpt_dir)
        model = BlipForConditionalGeneration.from_pretrained(checkpt_dir)

    model.to(device).eval()
    return processor, model, device

@torch.no_grad()
def predict_on_dataset(model, processor, dataset, config, device):
    amp = pick_amp_dtype()
    loader = DataLoader(
        dataset,
        batch_size=config.eval_batch_size,
        num_workers=config.num_workers,
        collate_fn=collate_raw_batch
    )

    preds = {}
    for batch in tqdm(loader, desc="generate", leave=False):
      inputs = processor(images = batch["images"], return_tensors = "pt").to(device)

      with torch.autocast("cuda", dtype=amp, enabled=amp is not None):
        generated_ids = model.generate(
          **inputs,
          **config.get_decode_args()
        )

      captions = processor.batch_decode(generated_ids, skip_special_tokens=True)

      for image_id, caption in zip(batch["image_ids"], captions):
        preds[str(int(image_id))] = clean_caption(caption.strip()) or "a"

    return preds

def predict_split(model, processor, split, config, device, view="rot0", scale=1.0):
    if view == "rot0" and scale == 1.0:
        dataset = RSICDDataset(split=split, data_dir=config.data_dir)
    else:
        dataset = EvalTransformDataset(split, config.data_dir, view, scale)
    return predict_on_dataset(model, processor, dataset, config, device)

def save_predictions(preds, pred_path):
    ordered_preds = {k: preds[k] for k in sorted(preds, key=int)}
    pred_path.write_text(json.dumps(ordered_preds, ensure_ascii=False), encoding="utf-8")

def evaluate_split(model, processor, split, config, device, output_dir):
    output_dir = Path(output_dir)
    preds = predict_split(model, processor, split, config, device)
    pred_path = output_dir/f"{split}_predictions.json"
    save_predictions(preds, pred_path)

    metrics = evaluate(str(pred_path), split)
    (output_dir/f"{split}_metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    print(f"{split} FULL CIDEr: {metrics['full']['metrics']['CIDEr']:.4f}")
    return metrics


# Robustness evaluation protocol
def metrics_on_subset(references, predictions, image_ids):
    sub_refs = {i: references[i] for i in image_ids}
    sub_preds = {i: predictions[i] for i in image_ids}
    scores, _ = compute_coco_metrics(sub_refs, sub_preds)
    return scores

def shared_metrics(pred_path, split):
    results = evaluate(str(pred_path), split)
    return {g: results[g]["metrics"] for g in ("full", "clean") if g in results}

def cached_predictions(path, num_images, generate):
    if path.exists():
        preds = load_json(path)
        if len(preds) == num_images:
            return preds

    preds = generate()
    save_predictions(preds, path)
    return preds

def same_caption_rate(preds, original):
    return sum(preds[i] == original[i] for i in original) / len(original)

# getting metrics for different categories for analysis
def category_metrics(references, preds, filenames, min_n):
    _, per_image = compute_coco_metrics(references, preds)
    by_category = defaultdict(list)
    for img_id in references:
        by_category[scene_category(filenames[img_id])].append(img_id)

    report = {}
    for category, ids in sorted(by_category.items(), key=lambda x: -len(x[1])):
        if len(ids) < min_n:
            continue
        scores = metrics_on_subset(references, preds, ids)
        scores["CIDEr"] = sum(per_image[i]["CIDEr"] for i in ids) / len(ids)
        report[category] = {"num_images": len(ids), "metrics": scores}
    return report

# ablation runs
def run_ambiguity_challenges(model, processor, config, device, output_dir, split=CHALLENGE_SPLIT,
                             checkpoint_epoch=None, include_flips=True, min_n=5,
                             rotation_dir=None):
    output_dir = Path(output_dir)
    rotation_dir = Path(rotation_dir) if rotation_dir else ROTATION_DIR
    name = output_dir.name
    tag = name if split == "val" else f"{name}_{split}"
    rotation_dir.mkdir(parents=True, exist_ok=True)

    references, _ = load_reference_sets(split)
    filenames = {str(r["imgid"]): r["filename"]
                 for r in RSICDDataset(split=split, data_dir=config.data_dir).records}
    views = VIEWS if include_flips else VIEWS[:4]

    # compare rotated and/or flipped images with original image to see changes
    rotation_preds, rows = {}, []
    for view, _ in views:
        path = rotation_dir/f"{tag}_{view}_predictions.json"
        rotation_preds[view] = cached_predictions(
            path, len(references),
            lambda: predict_split(model, processor, split, config, device, view=view))
    original = rotation_preds["rot0"]

    for view, _ in views:
        row = {
            "model": name,
            "checkpoint_epoch": checkpoint_epoch,
            "view": view,
            "num_beams": config.num_beams,
            "same_caption_as_original": same_caption_rate(rotation_preds[view], original),
            "metrics": shared_metrics(rotation_dir/f"{tag}_{view}_predictions.json", split),
        }
        rows.append(row)
        print(f"{view:>12} | same as original: {row['same_caption_as_original']:.1%} | "
              f"Full CIDEr {row['metrics']['full']['CIDEr']:.4f}")

    changed = [i for i in original if any(rotation_preds[v][i] != original[i] for v in rotation_preds)]
    examples = {i: {v: rotation_preds[v][i] for v in rotation_preds} for i in changed[:10]}
    (rotation_dir/f"{tag}_rotation_summary.json").write_text(
        json.dumps({"views": rows, "changed_examples": examples}, ensure_ascii=False),
        encoding="utf-8")
    rotated = [r["same_caption_as_original"] for r in rows if r["view"] != "rot0"]
    print(f"Mean consistency over rotated views: {sum(rotated) / len(rotated):.1%}")

    # scale differences
    scale_report = {}
    for scale in SCALES:
        if scale == 1.0:
            scale_report[str(scale)] = {"same_caption_as_original": 1.0, "metrics": rows[0]["metrics"]}
            continue
        path = output_dir/f"{split}_scale{scale}_predictions.json"
        preds = cached_predictions(
            path, len(references),
            lambda: predict_split(model, processor, split, config, device, scale=scale))
        scale_report[str(scale)] = {
            "same_caption_as_original": same_caption_rate(preds, original),
            "metrics": shared_metrics(path, split),
        }
        print(f"scale {scale:>5} | same as original: {scale_report[str(scale)]['same_caption_as_original']:.1%} | "
              f"Full CIDEr {scale_report[str(scale)]['metrics']['full']['CIDEr']:.4f}")

    report = {
        "split": split,
        "model": name,
        "checkpoint_epoch": checkpoint_epoch,
        "num_beams": config.num_beams,
        "rotation": {r["view"]: {"same_caption_as_original": r["same_caption_as_original"],
                                "metrics": r["metrics"]} for r in rows},
        "scale": scale_report,
        "category": category_metrics(references, original, filenames, min_n),
    }
    (output_dir/f"{split}_challenges.json").write_text(json.dumps(report), encoding="utf-8")
    return report

# Training loop
def build_model(config):
    processor = BlipProcessor.from_pretrained(config.model_name)
    model = BlipForConditionalGeneration.from_pretrained(config.model_name)
    if config.partial_mode == "decoder_only":
        for param in model.vision_model.parameters():
            param.requires_grad = False
    elif config.partial_mode == "lora":
        from peft import LoraConfig, get_peft_model

        for param in model.parameters():
            param.requires_grad = False

        model = get_peft_model(
            model,
            LoraConfig(
                r=config.lora_r,
                lora_alpha=config.lora_alpha,
                lora_dropout=config.lora_dropout,
                bias="none",
                target_modules=["query", "value"]
            )
        )
    else:
        raise ValueError(config.partial_mode)
    
    num = sum(param.numel() for param in model.parameters() if param.requires_grad)
    print(f"Trainable params: {num/1e6:.2f}M {config.partial_mode}")
    return model, processor

def make_collator(processor, max_len, bos_id):
    def collate(batch):
        images = [b["image"] for b in batch]
        captions = [b["caption"] for b in batch]
        enc = processor(
            images=images,
            text=captions,
            padding="longest",
            truncation=True,
            max_length=max_len,
            return_tensors = "pt"
        )

        # HuggingFace BLIP needs BOS to be at position 0
        enc["input_ids"][:, 0] = bos_id
        labels = enc["input_ids"].clone()
        # ensures padding does not contribute to loss
        labels[enc["attention_mask"] == 0] = -100
        enc["labels"] = labels
        return enc
    return collate

def build_optimiser(model, config):
    if config.partial_mode == "lora":
        params = [p for p in model.parameters() if p.requires_grad]
        return torch.optim.AdamW(params, lr=config.lora_lr, weight_decay=config.weight_decay)
    
    groups = {}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        # decoder-only: no weight decay on bias and LayerNorm
        no_decay_param = param.ndim < 2 or "norm" in name.lower() or name.endswith("bias")
        groups.setdefault(no_decay_param, []).append(param)
    
    return torch.optim.AdamW(
        [{"params": params, "lr": config.decoder_lr, "weight_decay": 0.0 if no_decay else config.weight_decay}
         for no_decay, params in groups.items()]
    )

@torch.no_grad()
def val_preds_and_refs(model, processor, val_set, config, device, amp):
    loader = DataLoader(
        val_set,
        batch_size=config.eval_batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        collate_fn=collate_raw_batch
    )

    model.eval()
    preds, refs = {}, {}

    for batch in tqdm(loader, desc="val generate", leave=False):
        inputs = processor(images=batch["images"], return_tensors="pt").to(device)
        with torch.autocast("cuda", dtype=amp, enabled=amp is not None):
            out = model.generate(**inputs, **config.get_decode_args())

        captions = processor.batch_decode(out, skip_special_tokens=True)
        for img_id, caption, ref in zip(batch["image_ids"], captions, batch["references"]):
            preds[str(int(img_id))] = clean_caption(caption.strip()) or "a"
            refs[str(int(img_id))] = ref

    return preds, refs

# using a balanced sample for ablation study on category balance
def make_balanced_sampler(train_dataset, seed):
    counts = Counter(train_dataset.index_categories)
    weights = torch.tensor([1.0/counts[c] for c in train_dataset.index_categories], dtype=torch.double)
    generator = torch.Generator().manual_seed(seed)
    return WeightedRandomSampler(weights, num_samples=len(weights), replacement=True, generator=generator)

def train_partial(config):
    set_seed(config.seed)
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir/"run_info.json").write_text(json.dumps(config.get_run_info()), encoding="utf-8")

    amp = pick_amp_dtype()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, processor = build_model(config)
    model.to(device)
    bos_id = model.config.text_config.bos_token_id

    train_dataset = CaptionTrainSet("train", config.data_dir, config.caption_sampling, config.rotate_aug,
                                   config.scale_aug, config.scale_range, config.scale_prob)
    val_dataset = RSICDDataset(split="val", data_dir=config.data_dir)

    sampler = make_balanced_sampler(train_dataset, config.seed) if config.balanced_sampling else None
    
    train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=sampler is None, sampler=sampler,
                              drop_last=True, num_workers=config.num_workers, pin_memory=torch.cuda.is_available(),
                              collate_fn=make_collator(processor, config.max_text_len, bos_id))
    optimizer = build_optimiser(model, config)
    steps_per_epoch = math.ceil(len(train_loader) / config.grad_accum)
    total_steps = steps_per_epoch * config.epochs
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(config.warmup_ratio * total_steps), total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled= amp==torch.float16)

    best_cider, best_epoch, bad_epochs = -1.0, None, 0
    history = []
    best_dir = output_dir/"best"

    # training each epoch and selecting best based on CIDEr score
    for epoch in range(config.epochs):
        model.train()
        t0, running_loss, num_batches = time.time(), 0.0, 0
        optimizer.zero_grad(set_to_none=True)

        for step, batch in enumerate(tqdm(train_loader, desc=f"epoch {epoch + 1} train")):
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            with torch.autocast("cuda", dtype=amp, enabled=amp is not None):
                loss = model(**batch).loss / config.grad_accum
            
            scaler.scale(loss).backward()
            if (step + 1) % config.grad_accum == 0 or (step + 1) == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    [param for param in model.parameters() if param.requires_grad],
                    config.max_grad_norm
                )

                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            running_loss += loss.item() * config.grad_accum
            num_batches += 1

        train_loss = running_loss / max(num_batches, 1)
        preds, refs = val_preds_and_refs(model, processor, val_dataset, config, device, amp)
        cider = val_cider_ptb(preds, refs)

        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "val_cider_ptb": cider,
            "minutes": (time.time() - t0) / 60
        })

        print(f"Epoch {epoch + 1}: loss={train_loss:.4f} val_CIDEr={cider:.4f}")

        if cider > best_cider:
            best_cider, best_epoch, bad_epochs = cider, epoch + 1, 0
            best_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(best_dir)
            processor.save_pretrained(best_dir)
            print(f"saved best/ (epoch {best_epoch})")
        else:
            bad_epochs += 1

        (output_dir/"history.json").write_text(json.dumps(history), encoding="utf-8")
        if bad_epochs >= config.patience:
            print(f"Early stop; patience={config.patience}")
            break

    info = load_json(output_dir/"run_info.json")
    info.update({"best_epoch": best_epoch, "best_val_cider": best_cider})
    (output_dir/"run_info.json").write_text(json.dumps(info), encoding="utf-8")

    processor, model, device = load_blip_checkpoint(best_dir, config.model_name, config.partial_mode)
    evaluate_split(model, processor, "val", config, device, output_dir)

    if config.eval_test_after_train:
        evaluate_split(model, processor, "test", config, device, output_dir)
    if config.run_challenges_after_train:
        run_ambiguity_challenges(model, processor, config, device, output_dir, checkpoint_epoch=best_epoch)

    return output_dir

def parse_args():
    p = argparse.ArgumentParser(description="Partial BLIP fine-tuning")
    p.add_argument("--partial_mode", choices=["decoder_only", "lora"], default="decoder_only")
    p.add_argument("--run_name", required=True)
    p.add_argument("--results_dir", default=str(RESULTS))
    p.add_argument("--data_dir", default=None)
    p.add_argument("--model_name", default=MODEL)
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--patience", type=int, default=3)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--grad_accum", type=int, default=2)
    p.add_argument("--decoder_lr", type=float, default=3e-5)
    p.add_argument("--lora_lr", type=float, default=1e-4)
    p.add_argument("--rotate_aug", action="store_true")
    p.add_argument("--scale_aug", action="store_true")
    p.add_argument("--balanced_sampling", action="store_true")
    p.add_argument("--eval_test_after_train", action="store_true")
    p.add_argument("--run_challenges_after_train", action="store_true")
    p.add_argument(
        "--challenges_only",
        action="store_true",
        help="Skip training; run robustness challenges on results_dir/run_name/best",
    )
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main():
    sys.stdout.reconfigure(line_buffering=True)
    args = parse_args()
    results_dir = Path(args.results_dir)
    config = make_new_config(
        args.partial_mode,
        args.run_name,
        results_dir=results_dir,
        model_name=args.model_name,
        data_dir=args.data_dir,
        epochs=args.epochs,
        patience=args.patience,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        decoder_lr=args.decoder_lr,
        lora_lr=args.lora_lr,
        rotate_aug=args.rotate_aug,
        scale_aug=args.scale_aug,
        balanced_sampling=args.balanced_sampling,
        eval_test_after_train=args.eval_test_after_train,
        run_challenges_after_train=args.run_challenges_after_train,
        seed=args.seed,
    )

    if args.challenges_only:
        run_dir = results_dir / args.run_name
        best_dir = run_dir / "best"
        info_path = run_dir / "run_info.json"
        epoch = load_json(info_path).get("best_epoch") if info_path.exists() else None
        processor, model, device = load_blip_checkpoint(
            best_dir, config.model_name, config.partial_mode
        )
        try:
            run_ambiguity_challenges(
                model,
                processor,
                config,
                device,
                run_dir,
                checkpoint_epoch=epoch,
                rotation_dir=results_dir / "rotation_eval",
            )
        finally:
            del model
            gc.collect()
            torch.cuda.empty_cache()
        return

    train_partial(config)

if __name__ == "__main__":
    main()