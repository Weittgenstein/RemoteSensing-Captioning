# RSICD Data Pipeline

## 1. Overview

This document describes the shared data pipeline for the Remote Sensing Image Captioning project.

Both the **From-Scratch** and **VLM Fine-tuning** tracks use the same dataset and predefined train/validation/test splits to ensure consistent and reproducible experiments.

## 2. Dataset

**Dataset:** Remote Sensing Image Captioning Dataset (RSICD)

**Source:** https://github.com/201528014227051/RSICD_optimal

| Split | Images |
|---|---:|
| Train | 8,734 |
| Validation | 1,094 |
| Test | 1,093 |
| Total | 10,921 |

Each image has a resolution of 224 × 224 pixels and five reference captions.

We retain the original dataset splits and annotations. Note that multiple reference captions for the same image may be identical.

## 3. Local Data Setup

Download the following files from the dataset repository:

- `dataset_rsicd.json`
- `RSICD_images.zip`

Place the annotations and extracted images under:

`data/rsicd/`

The data directory is excluded from Git tracking. Each team member should download the dataset locally.

The shared Dataset class automatically searches for image files under the data directory.

## 4. Shared Dataset Interface

**Module:** `src/data/rsicd_dataset.py`

The `RSICDDataset` class provides a unified interface for loading images and their reference captions.

Usage:

```python
from src.data.rsicd_dataset import RSICDDataset

train_dataset = RSICDDataset(split="train")
val_dataset = RSICDDataset(split="val")
test_dataset = RSICDDataset(split="test")

sample = train_dataset[0]

print(sample["image_id"])
print(sample["filename"])
print(sample["image"].size)
print(sample["references"])
```

Each sample returns:

| Field | Type | Description |
|---|---|---|
| `image_id` | `int` | Unique image identifier |
| `filename` | `str` | Image filename |
| `image` | `PIL.Image` | RGB image |
| `references` | `list[str]` | Five reference captions |

## 5. DataLoader Usage

Use `collate_raw_batch()` to batch multiple samples.

```python
from torch.utils.data import DataLoader

from src.data.rsicd_dataset import (
    RSICDDataset,
    collate_raw_batch,
)

dataset = RSICDDataset(split="train")

loader = DataLoader(
    dataset,
    batch_size=4,
    shuffle=True,
    collate_fn=collate_raw_batch,
)

batch = next(iter(loader))

images = batch["images"]
references = batch["references"]
image_ids = batch["image_ids"]
```

The batch contains:

| Field | Type |
|---|---|
| `image_ids` | `list[int]` |
| `filenames` | `list[str]` |
| `images` | `list[PIL.Image]` |
| `references` | `list[list[str]]` |

**Important:** The DataLoader returns raw PIL images and reference captions, not preprocessed model tensors.

## 6. Model-Specific Preprocessing

The two tracks share the same data-loading interface but may use different preprocessing methods.

**Track A — From Scratch**

- Custom image transformations and normalization
- Custom vocabulary and tokenization
- Caption padding and attention masks
- Training sample preparation

**Track B — VLM Fine-tuning**

- Pretrained model-specific image processor
- Corresponding tokenizer
- Model-specific training labels and batch preparation

Both tracks should preserve `image_id` for unified evaluation.

## 7. Dataset and Evaluation Rules

- Use the predefined RSICD train/validation/test splits.
- Do not create independent random splits.
- Use training data for model fitting.
- Use validation data for model selection and hyperparameter tuning.
- Reserve the test set for final evaluation.
- Preserve all five original reference captions for evaluation.
- Record any model-specific caption preprocessing or sampling strategy.

## 8. Dataset Verification

The dataset inspection script is available at:

`src/data/inspect_dataset.py`

Run it from the project root:

```bash
python src/data/inspect_dataset.py
```

Current verification results:

- 10,921 annotated images and corresponding image files
- No missing or unreferenced image files
- All images have resolution 224 × 224
- 54,605 reference captions
- No empty captions
- Average caption length: 10.55 tokens

## 9. Unified Evaluation

A shared evaluation pipeline will be provided under `src/evaluation/`.

Both model tracks will generate captions associated with their original image IDs, allowing evaluation against the same reference captions and metrics.

The evaluation interface and metric implementations will be documented separately when completed.