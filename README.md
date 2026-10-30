# RemoteSensing-Captioning

Remote sensing image caption generation using **from-scratch CNN–Transformer architectures** and **pretrained vision-language models (VLMs)**.

This project investigates two complementary approaches to generating natural-language descriptions of remote sensing imagery: training an image captioning model from scratch and adapting a pretrained vision-language model through fine-tuning.

Developed as part of **COMP9444 Neural Networks and Deep Learning** at the University of New South Wales (UNSW).

## 1. Project Overview

Remote sensing image captioning aims to automatically describe the visual content of aerial and satellite imagery, including buildings, roads, vegetation, land use, and spatial relationships.

Unlike conventional image captioning, remote sensing imagery presents challenges such as varying object scales, dense scenes, and complex spatial arrangements.

Our primary research question is:

**How does training a CNN–Transformer captioning model from scratch compare with adapting a pretrained vision-language model for remote sensing image caption generation?**

The project follows two parallel development tracks:

| Track | Approach | Description |
|---|---|---|
| A | From Scratch | Randomly initialized CNN Encoder and Transformer Decoder |
| B | Pretrained VLM | Baseline inference and fine-tuning of pretrained vision-language models |

Both tracks use the same dataset splits and a unified evaluation framework to support reproducible comparisons.

## 2. Methodology

### Track A — From-Scratch CNN–Transformer

**Baseline v1 — Completed**

We implemented a lightweight CNN–Transformer encoder-decoder architecture with:

1. **CNN Encoder:** Four convolutional stages using batch normalization and GELU activation.
2. **Visual Token Representation:** Converts 224 × 224 RGB images into 196 spatial visual tokens with a dimension of 256.
3. **Transformer Decoder:** Two decoder layers with masked self-attention and cross-attention to visual features.
4. **Output Projection:** Predicts next-token logits over a training-derived vocabulary.
5. **Autoregressive Generation:** Generates captions using greedy decoding.

The model contains **3,527,267 trainable parameters**, all randomly initialized.

Training and evaluation have been completed using the full RSICD training and validation splits.

The baseline is retained as a fixed reference model for subsequent experiments.

**Improved Models — Planned**

The next experiment will investigate a randomly initialized ResNet18 encoder paired with a Transformer decoder.

The objective is to evaluate whether stronger visual representation learning improves caption quality relative to Baseline v1.

Future improvements will be treated as separate models rather than replacements for the baseline.

See [From-Scratch Baseline Documentation](docs/SCRATCH_BASELINE.md) for implementation details, training configuration, and experimental results.

### Track B — Pretrained Vision-Language Model

This track investigates the adaptation of pretrained VLMs to the RSICD dataset.

The experimental workflow includes:

1. Baseline inference using a pretrained model.
2. Fine-tuning on RSICD training data.
3. Validation-based checkpoint selection.
4. Evaluation using the shared caption evaluation pipeline.

The final comparison will examine caption quality, training requirements, and the advantages and limitations of both approaches.

Track B development and integration are ongoing.

## 3. Dataset

We use the **Remote Sensing Image Captioning Dataset (RSICD)**.

Dataset source: [RSICD GitHub Repository](https://github.com/201528014227051/RSICD_optimal)

### Dataset Statistics

| Property | Value |
|---|---|
| Total images | 10,921 |
| Image resolution | 224 × 224 |
| Captions per image | 5 |
| Total caption annotations | 54,605 |
| Training images | 8,734 |
| Validation images | 1,094 |
| Test images | 1,093 |
| Average caption length | 10.55 words |

The original training, validation, and test splits are preserved.

### Shared Data Pipeline

The shared data module provides:

- RSICD annotation loading and split selection.
- Image loading in RGB format.
- Five reference captions per image.
- Original image IDs and filenames.
- A PyTorch-compatible Dataset and DataLoader interface.
- Dataset integrity checks and exploratory data analysis.

Main implementation:

`src/data/rsicd_dataset.py`

Example:

```python
from torch.utils.data import DataLoader
from src.data.rsicd_dataset import (
    RSICDDataset,
    collate_raw_batch,
)

dataset = RSICDDataset("train")

loader = DataLoader(
    dataset,
    batch_size=4,
    shuffle=True,
    collate_fn=collate_raw_batch,
)

batch = next(iter(loader))
```

The shared loader returns raw images and reference captions. Model-specific preprocessing, image transforms, and tokenization are handled separately by each model track.

For details, see [Data Pipeline Documentation](docs/DATA_PIPELINE.md).

## 4. Exploratory Data Analysis

The initial EDA includes:

- Dataset split distribution and integrity checks.
- Caption length distribution.
- Caption diversity per image.
- Visual inspection of representative images and their five reference captions.

A notable characteristic of RSICD is the presence of repeated caption annotations.

### Caption Diversity

| Unique captions per image | Number of images |
|---|---:|
| 1 | 4,853 |
| 2 | 1,667 |
| 3 | 2,182 |
| 4 | 1,495 |
| 5 | 724 |

These observations motivated further analysis of caption diversity, cross-split reference overlap, and evaluation reliability.

EDA code, figures, and qualitative examples are included in:

`notebooks/Project_Notebook.ipynb`

## 5. Unified Evaluation Pipeline

Both model tracks use a shared evaluation implementation based on **COCO Caption Evaluation**, using `pycocoevalcap` and PTB tokenization.

The evaluation pipeline has been verified through both reference-based functionality tests and integration with actual model-generated captions.

### Evaluation Metrics

| Metric | Description |
|---|---|
| BLEU-1/2/3/4 | N-gram matching at different levels |
| METEOR | Word-level matching with linguistic flexibility |
| ROUGE-L | Longest-common-subsequence similarity |
| CIDEr | Consensus-based similarity using weighted n-grams |

All model outputs are evaluated through the same implementation to maintain consistency across both tracks.

### Cross-Split Caption Overlap Audit

A data quality audit identified substantial exact reference-caption overlap between RSICD training and validation data.

Two criteria were examined:

- **Any-caption overlap:** At least one of the five validation reference captions matches a training caption.
- **Full five-caption match:** All five reference captions match those of a training image, ignoring caption order.

Matching is case-insensitive and whitespace-normalized, with punctuation preserved.

The audit found:

| Validation category | Images | Percentage |
|---|---:|---:|
| Full Validation | 1,094 | 100.00% |
| Any-caption overlap | 598 | 54.66% |
| Full five-caption match | 197 | 18.01% |
| Clean Validation | 496 | 45.34% |

These findings concern reference-text overlap. They do not independently establish image duplication or data leakage.

### Validation Strategy

We support three validation groups:

| Group | Images | Description |
|---|---:|---|
| Full | 1,094 | Complete official validation split |
| Clean | 496 | No exact reference-caption overlap with training data |
| Overlapping | 598 | At least one reference-caption overlap with training data |

**Full Validation is the primary evaluation and checkpoint-selection set.**

Clean Validation provides supplementary diagnostic analysis and does not replace the original validation split.

For Full/Clean comparisons, CIDEr uses consistent reference-corpus statistics derived from Full Validation.

The official Test Set remains unchanged and is reserved for final evaluation.

### Prediction Format

Each model produces a JSON object mapping original RSICD image IDs to generated captions:

```json
{
  "318": "an airport with several runways .",
  "319": "several buildings surrounded by trees ."
}
```

Requirements:

- Use RSICD `imgid` values as string keys.
- Provide exactly one generated caption per image.
- Include every image in the selected evaluation split.
- Do not include additional image IDs.
- Use the shared evaluation pipeline for reported results.

### Running Evaluation

Validation:

```bash
python -m src.evaluation.evaluate \
    --predictions outputs/val_predictions.json \
    --split val \
    --output outputs/val_metrics.json
```

This computes Full and Clean Validation metrics.

Final Test Set evaluation, after model configurations are frozen:

```bash
python -m src.evaluation.evaluate \
    --predictions outputs/test_predictions.json \
    --split test \
    --output outputs/test_metrics.json
```

For the complete methodology, installation requirements, and evaluation API, see [Evaluation Pipeline Documentation](docs/EVALUATION_PIPELINE.md).

## 6. From-Scratch Baseline Experiments

### Baseline Architecture and Training

The first official Track A baseline uses:

| Configuration | Value |
|---|---|
| Encoder | Four-stage CNN |
| Decoder | Two-layer Transformer |
| Attention heads | 4 |
| Model dimension | 256 |
| Feed-forward dimension | 1,024 |
| Visual tokens | 196 |
| Vocabulary size | 1,891 |
| Model parameters | 3,527,267 |
| Optimizer | AdamW |
| Learning rate | 3e-4 |
| Batch size | 32 |
| Total epochs | 15 |
| Random seed | 42 |
| Hardware | NVIDIA A100 40GB |
| Precision | BF16 |
| Caption decoding | Greedy search |

The model was trained using teacher-forced cross-entropy loss.

One of five reference captions was randomly selected for each training image. Validation loss was computed consistently using the first reference caption.

The training pipeline supports checkpoint saving and resumption.

### Training Results

Training loss decreased from 2.7728 at Epoch 1 to 1.0589 at Epoch 15.

Validation loss reached its minimum at Epoch 10 before increasing in later epochs, suggesting overfitting.

**Selected Checkpoint: Epoch 10**

**Best Full Validation Loss: 2.6058**

The checkpoint was selected using teacher-forced Full Validation loss, independently of the final Test Set.

### Baseline Caption Evaluation

The selected checkpoint achieved:

| Metric | Full Validation (1,094) | Clean Validation (496) |
|---|---:|---:|
| BLEU-1 | 0.5687 | 0.5138 |
| BLEU-2 | 0.4259 | 0.3468 |
| BLEU-3 | 0.3320 | 0.2450 |
| BLEU-4 | 0.2639 | 0.1772 |
| METEOR | 0.2763 | 0.2266 |
| ROUGE-L | 0.4934 | 0.3805 |
| CIDEr | 1.3618 | 0.7344 |

These scores are **Validation results**, not final Test Set results.

The differences between Full and Clean Validation warrant further investigation but cannot be attributed exclusively to reference-caption overlap.

### Qualitative Analysis

Visual inspection showed that the model can generate grammatically plausible captions but sometimes produces incorrect scene descriptions.

For example, certain airport images were incorrectly described as beaches, railway stations, or storage tanks.

These errors suggest limitations in visual representation learning and/or image–text alignment.

### Image-Shuffling Ablation

To investigate whether the model depends on visual information, we performed an image-shuffling ablation.

The original image-caption correspondence was disrupted by randomly permuting input images across the validation dataset while retaining the original target captions.

The experiment used the selected Epoch 10 checkpoint and three random seeds: 42, 43, and 44.

| Subset | Normal Loss | Mean Shuffled Loss | Difference |
|---|---:|---:|---:|
| Full Validation | 2.6058 | 3.0842 | +0.4784 |
| Clean Validation | 2.8024 | 3.2288 | +0.4264 |

Shuffling images consistently increased teacher-forced loss, providing evidence that the model meaningfully uses visual information.

However, this does not establish accurate object recognition or correct spatial reasoning.

The qualitative errors and ablation findings together motivate further improvements to the visual encoder and image–text alignment.

### Next Steps

Track A Baseline v1 is now frozen.

The next planned experiment is an **Improved ResNet18–Transformer Model**, trained from random initialization.

The improved model will be compared against Baseline v1 using the same official dataset splits and unified evaluation protocol.

See [From-Scratch Baseline Documentation](docs/SCRATCH_BASELINE.md) for detailed architecture, training commands, checkpoint handling, experiment results, and limitations.

## 7. Repository Structure

```text
RemoteSensing-Captioning/
├── data/
│   └── rsicd/                     # Local dataset (not tracked)
│
├── src/
│   ├── data/
│   │   ├── inspect_dataset.py
│   │   └── rsicd_dataset.py
│   │
│   ├── evaluation/
│   │   ├── overlap_audit.py
│   │   ├── references.py
│   │   ├── metrics.py
│   │   ├── evaluate.py
│   │   └── test_metrics.py
│   │
│   ├── scratch/
│   │   ├── baseline_model.py
│   │   ├── train_baseline.py
│   │   └── ablate_image_shuffle.py
│   │
│   └── finetuning/                # Track B development
│
├── notebooks/
│   └── Project_Notebook.ipynb
│
├── results/
│   └── scratch_baseline_v1/
│       ├── history.json
│       ├── val_metrics.json
│       ├── shuffle_ablation.json
│       └── run_info.json
│
├── docs/
│   ├── DATA_PIPELINE.md
│   ├── EVALUATION_PIPELINE.md
│   └── SCRATCH_BASELINE.md
│
├── PROJECT_PLAN.md
└── README.md
```

Track B modules may be developed on separate branches before integration.

The `results/` directory stores lightweight experiment records.

Raw datasets and large training artifacts are maintained outside Git.

## 8. Getting Started

### Clone the Repository

```bash
git clone https://github.com/Weittgenstein/RemoteSensing-Captioning.git
cd RemoteSensing-Captioning
```

Repository access is required while the project remains private.

### Python Environment

Use a compatible Python environment with PyTorch and the required project dependencies.

Install the evaluation dependency:

```bash
python -m pip install pycocoevalcap
```

The evaluation pipeline also requires Java for PTB tokenization and METEOR.

Check the installation:

```bash
java -version
```

On Ubuntu, Java can be installed using:

```bash
sudo apt install default-jre
```

Additional model-specific dependencies may be required.

### Dataset Setup

Download RSICD from the dataset source and place the annotation JSON and extracted images under:

`data/rsicd/`

The annotation file must be available at:

`data/rsicd/dataset_rsicd.json`

See [Data Pipeline Documentation](docs/DATA_PIPELINE.md) for further setup details.

### Verify the Data and Evaluation Modules

Run the caption overlap audit:

```bash
python -m src.evaluation.overlap_audit
```

Verify reference loading:

```bash
python -m src.evaluation.references
```

Run the COCO metrics functionality test:

```bash
python -m src.evaluation.test_metrics
```

All commands should be executed from the repository root.

### Train the From-Scratch Baseline

A standard training command is:

```bash
python -u -m src.scratch.train_baseline \
    --epochs 15 \
    --batch-size 32 \
    --lr 3e-4 \
    --num-workers 2 \
    --precision auto \
    --output-dir runs/scratch_baseline
```

The official baseline experiment used BF16 on an NVIDIA A100 GPU.

For supported hardware, `--precision bf16` can be specified explicitly.

The training pipeline also supports `--backup-dir` for persistent artifact backup and `--resume` for resuming a previously saved training run.

The `--epochs` argument specifies the total target number of epochs.

For detailed usage and reproducibility instructions, see [From-Scratch Baseline Documentation](docs/SCRATCH_BASELINE.md).

### Run the Image-Shuffling Ablation

With the trained checkpoint available locally:

```bash
python -u -m src.scratch.ablate_image_shuffle \
    --checkpoint runs/scratch_baseline/best.pt \
    --batch-size 32 \
    --num-workers 2 \
    --seeds 42 43 44 \
    --output runs/scratch_baseline/shuffle_ablation.json
```

The checkpoint path must be adjusted if the model is stored in Google Drive or another external location.

This experiment does not retrain or modify the model.

## 9. Project Status

| Component | Status |
|---|---|
| Project planning and task allocation | Completed |
| Shared RSICD data pipeline | Completed |
| Dataset integrity checks and EDA | Completed |
| Project Notebook initialisation | Completed |
| Cross-split caption overlap audit | Completed |
| Unified COCO evaluation pipeline | Completed |
| Integration with actual Track A predictions | Completed |
| From-Scratch CNN–Transformer Baseline v1 | Completed |
| Baseline training and validation | Completed |
| Baseline qualitative analysis | Completed |
| Image-Shuffling Ablation | Completed |
| Improved From-Scratch Model v2 | Planned |
| Pretrained VLM and fine-tuning track | In progress |
| Unified cross-track model comparison | Pending |
| Official Test Set evaluation | Pending |
| Final experimental analysis and report | Pending |

The Unified Evaluation Pipeline has successfully evaluated actual model-generated captions from the From-Scratch Baseline.

Track A Baseline v1 has completed training, validation, qualitative analysis, and image-shuffling ablation.

Further improvements and cross-track comparisons remain under development.

## 10. Project Documentation

- [Project Plan](PROJECT_PLAN.md)
- [Data Pipeline](docs/DATA_PIPELINE.md)
- [Evaluation Pipeline](docs/EVALUATION_PIPELINE.md)
- [From-Scratch Baseline](docs/SCRATCH_BASELINE.md)
- [Project Notebook](notebooks/Project_Notebook.ipynb)

The Project Notebook records EDA, methodology, experimental results, figures, and discussion.

Technical documentation provides implementation details, command-line interfaces, and reproducibility instructions.

## 11. References

- Lu, X., Wang, B., Zheng, X., & Li, X. (2017). *Exploring Models and Data for Remote Sensing Image Caption Generation*. IEEE Transactions on Geoscience and Remote Sensing.
- Chen, X., et al. (2015). *Microsoft COCO Captions: Data Collection and Evaluation Server*. arXiv:1504.00325.
- Vedantam, R., Zitnick, C. L., & Parikh, D. (2015). *CIDEr: Consensus-based Image Description Evaluation*. CVPR.

Additional architecture-specific references and experimental details will be documented as model development progresses.