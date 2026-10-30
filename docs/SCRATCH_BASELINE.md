# From-Scratch CNN–Transformer Baseline

## 1. Overview

This document describes the implementation, training, evaluation, and experimental analysis of the **From-Scratch CNN–Transformer Baseline** developed for the COMP9444 Remote Sensing Image Captioning Project.

The project investigates two complementary approaches to image caption generation:

- **Track A — From Scratch:** CNN-based visual encoder with a Transformer decoder, trained without pretrained weights.
- **Track B — Pretrained VLM:** Pretrained and fine-tuned Vision-Language Models.

This document focuses on the first official model in Track A, referred to as **Baseline v1**.

The objectives of this baseline are to:

1. Establish a fully functional end-to-end image captioning model trained from scratch.
2. Provide a reproducible reference for subsequent architecture improvements.
3. Evaluate caption quality using the shared COCO evaluation pipeline.
4. Investigate the model's dependence on visual information.
5. Identify limitations that motivate further experiments.

Baseline v1 is retained as a fixed comparison point. Future models, including a proposed ResNet18-based encoder, will be treated as improved models rather than replacements for this baseline.

---

## 2. Dataset and Data Pipeline

### 2.1 Dataset

The model uses the **RSICD (Remote Sensing Image Captioning Dataset)**.

| Property | Value |
|---|---|
| Total images | 10,921 |
| Image resolution | 224 × 224 |
| Reference captions | 5 per image |
| Training images | 8,734 |
| Validation images | 1,094 |
| Test images | 1,093 |

The official dataset splits are preserved.

Training data is used for parameter optimisation and vocabulary construction. Validation data is used for checkpoint selection and diagnostic evaluation.

The official Test Set is reserved for final model comparison and has not yet been evaluated.

### 2.2 Shared Dataset Interface

The model uses the shared RSICD data pipeline:

`src/data/rsicd_dataset.py`

The `RSICDDataset` class provides:

- Original RSICD image IDs.
- Image filenames.
- RGB images loaded through PIL.
- Five original reference captions per image.

The `collate_raw_batch()` function groups samples without imposing model-specific preprocessing.

This allows Track A and Track B to use the same underlying dataset while implementing their own image transformations and tokenization.

### 2.3 Model-Specific Preprocessing

The from-scratch baseline performs the following preprocessing:

**Images**

- Convert images to RGB.
- Resize or use the existing 224 × 224 RSICD image resolution.
- Convert images to floating-point tensors.
- Scale pixel values to the range [0, 1].

**Captions**

- Convert text to lowercase.
- Tokenize captions using whitespace.
- Build the vocabulary using training captions only.
- Retain tokens with a minimum training frequency of 2.
- Introduce special tokens for padding, unknown words, sequence start, and sequence end.
- Use a maximum caption sequence length of 40 tokens.

The resulting vocabulary contains **1,891 tokens**, including special tokens.

No validation or test captions are used for vocabulary construction.

---

## 3. Model Architecture

### 3.1 Architecture Overview

Baseline v1 uses an encoder-decoder architecture:

```text
Input RGB Image
    |
    v
CNN Encoder
    |
    v
Spatial Feature Map
    |
    v
Flattening + Spatial Positional Embeddings
    |
    v
Visual Tokens
    |
    v
Transformer Decoder
    |
    v
Vocabulary Logits
    |
    v
Autoregressive Caption Generation
```

All trainable parameters are randomly initialized.

The architecture does not use pretrained CNNs, pretrained language models, or pretrained vision-language representations.

### 3.2 CNN Encoder

The visual encoder consists of four convolutional stages.

Each stage uses:

- 3 × 3 convolution.
- Stride 2 for spatial downsampling.
- Batch normalization.
- GELU activation.

The input image has shape:

```text
[B, 3, 224, 224]
```

The final CNN feature map has shape:

```text
[B, 256, 14, 14]
```

The feature map is flattened along its spatial dimensions:

```text
[B, 256, 14, 14]
        |
        v
[B, 196, 256]
```

Each image is therefore represented by **196 visual tokens**, each with an embedding dimension of 256.

Learnable spatial positional embeddings are added to the visual tokens to provide information about spatial locations.

The resulting visual representation is supplied to the Transformer decoder through cross-attention.

### 3.3 Transformer Decoder

The decoder is implemented using `torch.nn.TransformerDecoder`.

| Configuration | Value |
|---|---|
| Decoder layers | 2 |
| Model dimension | 256 |
| Attention heads | 4 |
| Feed-forward dimension | 1,024 |
| Maximum sequence length | 40 |
| Vocabulary size | 1,891 |

Each decoder layer contains:

**Masked Self-Attention**

Allows each generated token to attend only to previous tokens and itself.

A causal attention mask prevents access to future caption tokens during training.

**Cross-Attention**

Allows the decoder to attend to visual tokens produced by the CNN encoder.

This provides the connection between image representations and language generation.

**Feed-Forward Network**

Processes the attention outputs through a position-wise nonlinear transformation.

### 3.4 Caption Generation

Training uses teacher forcing, where the decoder receives ground-truth caption prefixes.

During inference, captions are generated autoregressively:

1. Start with the beginning-of-sequence token.
2. Predict the next token using the image and previously generated tokens.
3. Select the token with the highest predicted logit.
4. Append the selected token to the generated sequence.
5. Continue until the end-of-sequence token or maximum length is reached.

Baseline v1 uses **greedy decoding**.

Beam search and other advanced decoding strategies have not been applied to this baseline.

### 3.5 Model Size

The complete model contains:

**3,527,267 trainable parameters.**

Both the CNN encoder and Transformer decoder are trained from random initialization.

---

## 4. Training Configuration

### 4.1 Hyperparameters

| Hyperparameter | Value |
|---|---|
| Optimizer | AdamW |
| Learning rate | 3e-4 |
| Weight decay | 1e-4 |
| Batch size | 32 |
| Total epochs | 15 |
| Random seed | 42 |
| Gradient clipping | Maximum norm 1.0 |
| Loss function | Token-level cross-entropy |
| Padding treatment | Ignore padding tokens |
| Training captions | Randomly select one of five references |
| Validation loss reference | First reference caption |
| Mixed precision | BF16 |
| Checkpoint selection | Minimum Full Validation loss |

Teacher-forced cross-entropy is used for optimisation.

During training, one reference caption is randomly sampled from the five available captions for each image.

For validation loss computation, the first reference caption is used consistently.

This validation loss is distinct from the COCO caption generation metrics, which compare generated captions against all five references.

### 4.2 Training Hardware

The official baseline training was performed on:

```text
GPU: NVIDIA A100-SXM4-40GB
Platform: Google Colab Pro
Precision: BF16 mixed precision
```

The training pipeline also supports other CUDA devices and CPU execution, subject to available memory and computation resources.

### 4.3 Training Script

The main training entry point is:

`src/scratch/train_baseline.py`

The model implementation is located at:

`src/scratch/baseline_model.py`

Run training from the repository root.

---

## 5. Running the Training Pipeline

### 5.1 Environment Requirements

The implementation requires Python and PyTorch.

The evaluation pipeline additionally requires:

- `pycocoevalcap`
- Java runtime for PTBTokenizer and METEOR
- NumPy
- Pillow

Install the evaluation package if necessary:

```bash
python -m pip install pycocoevalcap
```

Verify the Java installation:

```bash
java -version
```

Other Python dependencies must also be installed in the active project environment.

### 5.2 Dataset Location

The default dataset directory is:

```text
data/rsicd/
```

The annotation file must be available at:

```text
data/rsicd/dataset_rsicd.json
```

All corresponding RSICD image files must be accessible under the dataset directory.

The shared dataset loader searches recursively for image files.

For Google Colab, the dataset may be stored persistently in Google Drive and copied or extracted into the runtime's local storage before training.

### 5.3 Standard Training Command

From the repository root:

```bash
python -u -m src.scratch.train_baseline \
    --epochs 15 \
    --batch-size 32 \
    --lr 3e-4 \
    --num-workers 2 \
    --precision bf16 \
    --output-dir runs/scratch_baseline
```

This command trains the model from random initialization for 15 epochs.

On hardware without BF16 support, use an appropriate supported precision setting, such as `auto`.

For reproducibility, preserve the original hyperparameters when comparing experimental results.

### 5.4 Google Drive Checkpoint Backup

The training script supports persistent checkpoint backup using `--backup-dir`.

Example:

```bash
python -u -m src.scratch.train_baseline \
    --epochs 15 \
    --batch-size 32 \
    --lr 3e-4 \
    --num-workers 2 \
    --precision bf16 \
    --output-dir /content/runs/scratch_baseline \
    --backup-dir /content/drive/MyDrive/RSICD/scratch_baseline
```

The backup directory must be accessible and writable before running the command.

This is particularly important for Google Colab because files stored in `/content/` may be lost when the runtime terminates.

The baseline training pipeline backs up experiment artifacts to the configured persistent directory.

---

## 6. Checkpoint Management and Resume

### 6.1 Checkpoint Files

The training pipeline maintains two main checkpoints.

**`latest.pt`**

Stores the latest training state and is used for resuming an interrupted run.

It contains the information needed to restore training, including the model state, optimizer state, training progress, and relevant configuration.

**`best.pt`**

Stores the checkpoint selected using the lowest Full Validation teacher-forced loss.

This checkpoint is used for final validation caption generation and reporting.

The two checkpoints have different purposes and should both be preserved.

### 6.2 Resuming Training

The official baseline run was initially executed for one epoch and subsequently resumed to a total of 15 epochs.

The continuation command was:

```bash
python -u -m src.scratch.train_baseline \
    --epochs 15 \
    --batch-size 32 \
    --lr 3e-4 \
    --num-workers 2 \
    --precision bf16 \
    --output-dir /content/runs/scratch_baseline \
    --backup-dir /content/drive/MyDrive/RSICD/scratch_baseline \
    --resume
```

The `--epochs` argument specifies the target total number of epochs, rather than the number of additional epochs.

The training log confirmed:

```text
Resuming from epoch 2 (previous best: epoch 1)
```

Training then continued from Epoch 2 through Epoch 15.

When resuming, keep the architecture, vocabulary, and training configuration consistent with the original run.

If the Colab runtime has been restarted, the project code, dataset, and required dependencies must be restored before resuming from persistent checkpoints.

### 6.3 Experiment Outputs

The training pipeline produces the following main artifacts:

```text
scratch_baseline/
├── best.pt
├── latest.pt
├── history.json
├── val_predictions.json
└── val_metrics.json
```

Additional artifacts generated during subsequent analysis include:

```text
scratch_baseline/
├── shuffle_ablation.json
├── run_info.json
└── val_first10.png
```

The latter files are supplementary experiment records rather than all being automatic outputs of the core training script.

Model checkpoints should not be committed to Git.

---

## 7. Validation and Unified Evaluation

### 7.1 Evaluation Pipeline

All generated captions are evaluated using the shared implementation in:

```text
src/evaluation/
├── overlap_audit.py
├── references.py
├── metrics.py
├── evaluate.py
└── test_metrics.py
```

The pipeline implements:

- BLEU-1
- BLEU-2
- BLEU-3
- BLEU-4
- METEOR
- ROUGE-L
- CIDEr

Metric implementations are provided by `pycocoevalcap`, with PTB tokenization.

The same evaluation pipeline is intended for both Track A and Track B.

For detailed evaluation rules, see:

`docs/EVALUATION_PIPELINE.md`

### 7.2 Prediction Format

The baseline produces a JSON object mapping RSICD image IDs to generated captions.

Example:

```json
{
  "318": "many white storage tanks are near a piece of bareland .",
  "319": "many buildings and some green trees are in a commercial area ."
}
```

Each key is an original RSICD image ID converted to a string.

Each value contains exactly one generated caption.

The validation prediction file must contain all 1,094 official validation image IDs without additional or missing entries.

### 7.3 Running Unified Evaluation

After generating validation predictions:

```bash
python -m src.evaluation.evaluate \
    --predictions runs/scratch_baseline/val_predictions.json \
    --split val \
    --output runs/scratch_baseline/val_metrics.json
```

The training script also performs validation caption generation and unified evaluation automatically after completing training, using the selected best checkpoint.

### 7.4 Full and Clean Validation

The project identified substantial exact reference-caption overlap between RSICD training and validation data.

Using case-insensitive, whitespace-normalized matching:

| Validation category | Images | Percentage |
|---|---:|---:|
| Full Validation | 1,094 | 100.00% |
| Any-caption overlap | 598 | 54.66% |
| Full five-caption match | 197 | 18.01% |
| Clean Validation | 496 | 45.34% |

**Full Validation** includes every image in the official validation set.

**Clean Validation** includes images whose five reference captions have no exact match with training captions under the specified normalization.

The original dataset splits are not modified.

Full Validation is used for primary model evaluation and checkpoint selection.

Clean Validation is used for supplementary diagnostic analysis.

For CIDEr, Clean Validation scores are averaged from per-image scores calculated using the full validation reference corpus. This keeps the corpus-dependent IDF statistics consistent.

Textual caption overlap does not, by itself, establish image duplication, data leakage, or model memorization.

---

## 8. Baseline Training Results

### 8.1 Training and Validation Loss

The baseline completed 15 training epochs.

| Epoch | Training Loss | Validation Loss |
|---|---:|---:|
| 1 | 2.7728 | 2.9553 |
| 2 | 1.8978 | 2.8218 |
| 3 | 1.7145 | 2.7249 |
| 4 | 1.5824 | 2.7034 |
| 5 | 1.5025 | 2.6598 |
| 6 | 1.4411 | 2.6327 |
| 7 | 1.3882 | 2.6134 |
| 8 | 1.3391 | 2.6466 |
| 9 | 1.2822 | 2.6214 |
| **10** | **1.2431** | **2.6058** |
| 11 | 1.2063 | 2.6288 |
| 12 | 1.1528 | 2.6297 |
| 13 | 1.1274 | 2.6435 |
| 14 | 1.1017 | 2.6569 |
| 15 | 1.0589 | 2.7073 |

Training loss decreased consistently throughout the experiment.

Validation loss reached its minimum at Epoch 10 before increasing over the final epochs, indicating signs of overfitting.

The selected baseline checkpoint is therefore:

```text
Best Epoch: 10
Best Validation Loss: 2.6058
```

The final Epoch 15 checkpoint is retained for training recovery but is not used as the selected model for the reported caption metrics.

### 8.2 Caption Evaluation Results

The selected Epoch 10 checkpoint achieved:

| Metric | Full Validation (1,094) | Clean Validation (496) |
|---|---:|---:|
| BLEU-1 | 0.5687 | 0.5138 |
| BLEU-2 | 0.4259 | 0.3468 |
| BLEU-3 | 0.3320 | 0.2450 |
| BLEU-4 | 0.2639 | 0.1772 |
| METEOR | 0.2763 | 0.2266 |
| ROUGE-L | 0.4934 | 0.3805 |
| CIDEr | 1.3618 | 0.7344 |

These are **validation results**, not final test results.

### 8.3 Performance Improvement During Training

Compared with the initial Epoch 1 checkpoint:

| Metric | Epoch 1 | Selected Epoch 10 |
|---|---:|---:|
| Full BLEU-4 | 0.2370 | 0.2639 |
| Full CIDEr | 0.8828 | 1.3618 |
| Clean BLEU-4 | 0.1546 | 0.1772 |
| Clean CIDEr | 0.4575 | 0.7344 |

Caption generation quality improved during training, especially under CIDEr.

However, the lower Clean Validation scores indicate substantial performance differences between validation subsets.

These differences may reflect reference-caption overlap, image difficulty, and other differences in sample composition.

They should not be interpreted as direct evidence of memorization without further investigation.

---

## 9. Qualitative Analysis

### 9.1 Visual Inspection

A qualitative inspection was performed on validation images with IDs 318–327.

The corresponding images were visually inspected alongside their reference captions and generated predictions.

All ten inspected images belong to airport-related scenes.

Several generated captions correctly identified airport-related objects, but others described unrelated scenes.

Examples include:

| Image ID | Generated Caption | Observation |
|---|---|---|
| 318 | many white storage tanks are near a piece of bareland . | Incorrect description of an airport scene |
| 319 | many buildings and some green trees are in a commercial area . | Misses airport-related objects |
| 321 | many planes are parked near a terminal in an airport . | Broadly consistent with the image |
| 324 | many planes are parked near a terminal in an airport . | Broadly consistent with the image |
| 325 | a bridge is on a river with many green trees and several buildings on two sides of it . | Incorrect scene description |
| 326 | many buildings and green trees are in two sides of a railway station . | Incorrect scene classification |
| 327 | many white waves are in an ocean near a beach . | Incorrect scene description |

These results suggest that the model has learned common sentence structures and domain-specific caption patterns but does not always generate semantically accurate descriptions.

### 9.2 Interpretation

The observed errors may arise from several sources:

- Limited visual representation capacity in the shallow CNN encoder.
- Difficulties distinguishing visually similar remote sensing patterns.
- Incomplete visual-language alignment.
- Preference for common caption templates.
- Limitations of the training objective and greedy decoding strategy.

Qualitative errors alone cannot identify which component is primarily responsible.

This motivated an additional experiment to investigate whether the model meaningfully depends on image inputs.

---

## 10. Image-Shuffling Ablation

### 10.1 Objective

The Image-Shuffling Ablation investigates whether the trained decoder uses visual information or primarily relies on learned language patterns.

The experiment compares two evaluation conditions:

**Normal Condition**

The model receives the original image and its corresponding target caption.

**Shuffled Condition**

The model receives a different validation image while the original target caption remains unchanged.

Only the image input is modified. The selected model checkpoint, target captions, loss function, and other evaluation settings remain unchanged.

### 10.2 Experimental Design

The experiment uses:

- The Epoch 10 best checkpoint.
- The complete Validation Set of 1,094 images.
- The Clean Validation subset of 496 images.
- Teacher-forced cross-entropy loss.
- Three random seeds: 42, 43, and 44.

Images are permuted across the complete validation dataset rather than only within individual batches.

The implementation constructs a permutation without fixed points, ensuring that each target caption is paired with an image from a different record.

No retraining or parameter updates are performed.

The implementation is located at:

`src/scratch/ablate_image_shuffle.py`

### 10.3 Running the Ablation

From the project root:

```bash
python -u -m src.scratch.ablate_image_shuffle \
    --checkpoint /content/drive/MyDrive/RSICD/scratch_baseline/best.pt \
    --batch-size 32 \
    --num-workers 2 \
    --seeds 42 43 44 \
    --output /content/drive/MyDrive/RSICD/scratch_baseline/shuffle_ablation.json
```

The paths above correspond to the Google Colab environment used for the official experiment.

For local execution, update the checkpoint and output paths to match the local filesystem.

### 10.4 Ablation Results

**Normal Evaluation**

| Subset | Normal Loss |
|---|---:|
| Full Validation | 2.6058 |
| Clean Validation | 2.8024 |

**Shuffled Evaluation**

| Seed | Full Loss | Full Delta | Clean Loss | Clean Delta |
|---|---:|---:|---:|---:|
| 42 | 3.0887 | +0.4829 | 3.2313 | +0.4289 |
| 43 | 3.0820 | +0.4763 | 3.2248 | +0.4224 |
| 44 | 3.0819 | +0.4761 | 3.2303 | +0.4279 |

**Mean Results**

| Subset | Normal Loss | Mean Shuffled Loss | Mean Delta |
|---|---:|---:|---:|
| Full Validation | 2.6058 | 3.0842 | +0.4784 |
| Clean Validation | 2.8024 | 3.2288 | +0.4264 |

The ablation measures:

\[
\Delta L = L_{\mathrm{shuffled}} - L_{\mathrm{normal}}
\]

Shuffling images consistently increased loss across all three random seeds.

### 10.5 Interpretation

The observed loss increases provide evidence that the model meaningfully depends on visual inputs when predicting caption tokens.

This does not support the hypothesis that the decoder completely ignores the CNN encoder.

The positive loss differences on Clean Validation indicate that visual-input dependence remains observable even when evaluation is restricted to images without exact training-caption overlap.

However, the experiment does not establish:

- Accurate object detection or localization.
- Correct recognition of all scene categories.
- Accurate spatial reasoning.
- Whether the CNN encoder or Transformer cross-attention is the primary source of semantic errors.
- Whether a stronger visual encoder would improve generation metrics.

The ablation therefore supports a narrower conclusion: **visual information contributes to caption prediction, but the learned visual-language representations remain imperfect.**

---

## 11. Reproducibility and Artifact Management

### 11.1 Source Code

The baseline is implemented in:

```text
src/scratch/
├── baseline_model.py
├── train_baseline.py
└── ablate_image_shuffle.py
```

These files should be maintained in version control.

### 11.2 Experiment Records

Small experiment records can be stored in the repository:

```text
results/scratch_baseline_v1/
├── history.json
├── val_metrics.json
├── shuffle_ablation.json
└── run_info.json
```

These files support reproducible reporting and visualization in the Project Notebook.

The following artifacts are maintained in persistent external storage:

- Model checkpoints (`best.pt`, `latest.pt`).
- Complete validation predictions, when not included in Git.
- Dataset images and archives.
- Additional qualitative inspection images.

Large model weights and raw dataset files should not be committed to GitHub.

### 11.3 Checkpoint Selection

All reported baseline caption metrics use the checkpoint selected at Epoch 10.

The selection criterion was minimum Full Validation teacher-forced loss.

The model was not selected by comparing final Test Set scores.

### 11.4 Reproducibility Notes

For reproducibility:

1. Preserve the RSICD official data splits.
2. Build the vocabulary from training captions only.
3. Record random seeds and model hyperparameters.
4. Use consistent image preprocessing and caption tokenization.
5. Preserve the original checkpoint-selection rule.
6. Record the decoding strategy.
7. Use the shared evaluation pipeline for all models.
8. Keep the official Test Set separate from model development.
9. Record relevant software and hardware environment details.

Exact numerical reproduction across different hardware or software environments is not guaranteed, even with fixed random seeds.

Dependency versions should be pinned before final project release.

---

## 12. Known Limitations

Baseline v1 has several limitations.

### 12.1 Visual Representation Capacity

The encoder is a relatively shallow four-stage CNN trained entirely from scratch.

It may have limited capacity to represent complex spatial patterns, object relationships, and large-scale structures in remote sensing imagery.

### 12.2 Semantic Caption Errors

Qualitative inspection identified several incorrect scene descriptions.

The model sometimes generates plausible sentences that are inconsistent with the visual content.

### 12.3 Overfitting

Training loss continued decreasing after the best validation checkpoint.

Validation loss increased during the later epochs, suggesting overfitting.

### 12.4 Simple Decoding Strategy

The baseline uses greedy decoding.

More advanced decoding strategies have not yet been systematically evaluated.

### 12.5 Validation Caption Overlap

The original RSICD data exhibits substantial cross-split reference-caption overlap.

The project therefore reports both Full and Clean Validation results.

However, Clean Validation is a diagnostic subset, not a replacement for the official evaluation protocol.

### 12.6 Single Training Run

The baseline training results come from one formal training run with seed 42.

Although the image-shuffling ablation was repeated with three seeds, these do not represent three independently trained models.

Model performance variability across independent training runs has not yet been established.

---

## 13. Future Improvements

The baseline is now frozen as the official reference model for Track A.

The next planned experiment is:

**Improved Model v2 — ResNet18 Encoder + Transformer Decoder**

The proposed model will:

- Replace the shallow CNN encoder with a randomly initialized ResNet18.
- Preserve the from-scratch training requirement.
- Retain the Transformer decoder architecture where feasible.
- Use the same RSICD training and validation splits.
- Follow the unified COCO evaluation protocol.
- Compare quantitative metrics and qualitative caption quality against Baseline v1.

Additional experiments may investigate:

- Improved regularization and training schedules.
- Alternative decoding strategies.
- Visual-language alignment diagnostics.
- Model architecture and capacity comparisons.

Any architecture changes will be documented separately to preserve the integrity of the original baseline.

---

## 14. Final Test Set Policy

The official RSICD Test Set contains **1,093 images**.

It has not yet been evaluated for Baseline v1.

Final evaluation will be conducted after the model architectures, checkpoints, decoding configurations, and comparison protocol have been frozen.

The Test Set must not be used to:

- Select model checkpoints.
- Tune hyperparameters.
- Choose decoding configurations.
- Guide iterative architecture changes.

All final models will be evaluated using the same unified caption evaluation pipeline.

---

## 15. Related Project Files

| File | Description |
|---|---|
| `src/scratch/baseline_model.py` | CNN–Transformer model architecture |
| `src/scratch/train_baseline.py` | Training, checkpointing, inference and validation |
| `src/scratch/ablate_image_shuffle.py` | Image-Shuffling Ablation |
| `src/data/rsicd_dataset.py` | Shared RSICD Dataset and DataLoader interface |
| `src/evaluation/references.py` | Reference caption loading and validation subsets |
| `src/evaluation/metrics.py` | COCO metric computation |
| `src/evaluation/evaluate.py` | Unified evaluation interface |
| `docs/DATA_PIPELINE.md` | Shared dataset documentation |
| `docs/EVALUATION_PIPELINE.md` | Evaluation protocol and implementation |
| `notebooks/Project_Notebook.ipynb` | Exploratory analysis, model experiments and results |

---

## 16. Baseline Status

**Track A — From-Scratch Baseline v1: Completed**

- [x] CNN Encoder implemented.
- [x] Transformer Decoder implemented.
- [x] Training pipeline implemented.
- [x] Full training completed (15 epochs).
- [x] Best checkpoint selected (Epoch 10).
- [x] Validation captions generated.
- [x] Unified COCO evaluation completed.
- [x] Full and Clean Validation results recorded.
- [x] Qualitative analysis completed.
- [x] Image-Shuffling Ablation completed.
- [x] Checkpoints and experiment results backed up.
- [ ] Improved ResNet18 model.
- [ ] Final comparison with Track B.
- [ ] Official Test Set evaluation.

**Baseline v1 is frozen and retained as the reference model for subsequent Track A improvements.**