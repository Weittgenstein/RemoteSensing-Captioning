# Improved Model v2: Training Configuration

## 1. Overview

This document describes how Improved Model v2 (randomly initialised ResNet18 + v1 Transformer decoder, see `docs/V2_RESNET18.md`) is trained and evaluated.

v2 reuses the v1 training pipeline unchanged. `src/scratch/train_v2.py` wraps `train_baseline.main()` in the same way as `train_augmented.py`, and only:

1. builds `ScratchResNet18` instead of `ScratchBaseline`;
2. adds `"architecture": "v2_resnet18"` to the `model_config` of every saved checkpoint, so `build_model()` can rebuild v2;
3. optionally applies orientation augmentation to training images.

No v1 training code is modified, so v1 checkpoints and results stay reproducible.

## 2. Experiments and Configurations

Configurations are stored under `configs/scratch/`.

| Setting | Baseline V1 Local | V1 + D4 | **v2 Initial** | **v2 + D4** |
|---|---|---|---|---|
| Config file | — | — | `v2_initial.json` | `v2_d4.json` |
| Encoder | 4-stage CNN | 4-stage CNN | ResNet18, random init | ResNet18, random init |
| Decoder, vocabulary | v1 | v1 | v1 | v1 |
| Training augmentation | None | Random D4 | None | Random D4 |
| Optimizer | AdamW, lr 3e-4, weight decay 1e-4 | Same | Same | Same |
| Learning rate schedule | Constant | Constant | Constant | Constant |
| Gradient clipping | 1.0 | 1.0 | 1.0 | 1.0 |
| Batch size | 32 | 32 | 32 | 32 |
| Seed | 42 | 42 | 42 | 42 |
| Precision | BF16 | BF16 | BF16 (`auto`) | BF16 (`auto`) |
| Epochs | 15 | 30 | 30 | 30 |
| Checkpoint selection | Min Full Val loss | Same | Same | Same |

Only the encoder differs between v1 and v2, and only augmentation differs between Initial and D4. The learning rate is kept constant because v1 used a constant learning rate; adding a schedule to v2 would introduce a second variable.

v2 is trained for 30 epochs because it has about 4 times as many parameters as v1 and may reach its best validation loss at a different epoch. The best checkpoint is still selected by minimum Full Validation loss, so the extra epochs only matter if validation loss keeps improving.

## 3. Training

Run from the repository root, with the RSICD dataset in `data/rsicd/`:

```bash
# v2 Initial
python -u -m src.scratch.train_v2 --config configs/scratch/v2_initial.json

# v2 + D4 augmentation
python -u -m src.scratch.train_v2 --config configs/scratch/v2_d4.json
```

Command-line arguments override the config file, for example `--epochs 20` or `--output-dir runs/v2_initial_seed1`. Any `train_baseline.py` argument can be passed, including `--resume` and `--backup-dir`:

```bash
python -u -m src.scratch.train_v2 --config configs/scratch/v2_initial.json --resume
```

A resumed run must use the same augmentation; this is checked against `v2_config.json`.

Each run directory contains:

| File | Content |
|---|---|
| `v2_config.json` | Architecture, augmentation, config file and the exact `train_baseline` arguments |
| `best.pt` | Best checkpoint (min Full Val loss), with `"architecture": "v2_resnet18"` |
| `latest.pt` | Latest checkpoint for resuming |
| `history.json` | Train / Val loss per epoch |
| `val_predictions.json` | Greedy captions from the best checkpoint |
| `val_metrics.json` | Full and Clean Validation metrics |

## 4. Evaluation

`beam_search.py`, `rotation_eval.py` and `ablate_image_shuffle.py` now build the model with `build_model()`, so they accept both v1 and v2 checkpoints. v1 checkpoints have no `"architecture"` key and are still loaded as v1.

```bash
# Greedy and beam search, Full / Clean Validation
python -m src.scratch.beam_search --checkpoint runs/v2_initial/best.pt --beam-sizes 1 3 --output-dir runs/v2_initial/decoding

# Rotation consistency
python -m src.scratch.rotation_eval --checkpoint runs/v2_initial/best.pt --name v2_initial --output-dir runs/v2_initial/rotation

# Image-shuffling ablation
python -m src.scratch.ablate_image_shuffle --checkpoint runs/v2_initial/best.pt --output runs/v2_initial/shuffle_ablation.json
```

`ablate_image_shuffle.py` writes to `runs/scratch_baseline/` by default, so always pass `--output` for v2.

When comparing v1 and v2, use the same decoding strategy for both (for example greedy, or beam size 3 for both). Clean Validation CIDEr is the main comparison metric; differences smaller than about 0.03 are within the retraining variation observed for v1.

The Test Set is not used.

## 5. Results

All four runs use the same seed, optimizer and hardware (RTX 3060 Laptop, BF16) and greedy decoding. v1 numbers are from `results/scratch_augment_d4/`; v2 results are in `results/v2_initial/` and `results/v2_d4/`.

| Model | Best epoch | Best Val loss | Val loss, ep 15 | Full BLEU-4 | Full CIDEr | Clean BLEU-4 | Clean CIDEr | Clean METEOR | Rotation consistency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| v1 Local | 7 | 2.617 | 2.708 | 0.281 | 1.403 | 0.169 | 0.701 | 0.214 | 62.5% |
| v1 + D4 | 15 | 2.626 | 2.626 | 0.265 | 1.309 | 0.166 | 0.680 | 0.218 | 74.5% |
| **v2 Initial** | 7 | 2.598 | 2.631 | **0.306** | **1.551** | **0.207** | **0.869** | **0.229** | 46.8% |
| v2 + D4 | 8 | **2.593** | **2.606** | 0.290 | 1.505 | 0.179 | 0.725 | 0.223 | 56.0% |

Rotation consistency is the share of validation images whose greedy caption is identical to the original-view caption, averaged over the 7 non-identity D4 views (`rotation_eval.py --include-flips`).

Observations:

1. **The ResNet18 encoder improves caption quality.** v2 Initial raises Clean CIDEr by 0.167 (+24%) and Clean BLEU-4 by 0.038 over v1 Local, well above the ~0.03 retraining variation. Full and Clean both improve, so the gain is not explained by the validation caption overlap.
2. **v2 overfits more.** Validation loss is lowest at epoch 7 and rises to 3.11 by epoch 30 (train loss 0.56), compared with 2.71 at epoch 15 for v1.
3. **D4 augmentation reduces overfitting but not caption quality.** v2 + D4 has the lowest validation loss and stays flat until about epoch 20 (2.72 at epoch 30), but its Clean CIDEr is 0.144 lower than v2 Initial. v1 shows the same direction with a smaller drop (0.021, within the retraining variation).
4. **v2 is less rotation-consistent than v1.** Only 46.8% of v2 Initial captions stay identical under rotation or flipping (v1: 62.5%); D4 raises this to 56.0%. Caption quality is nevertheless stable across views: Clean CIDEr of v2 Initial ranges from 0.832 to 0.917 over the 8 views, above the best v1 view. Exact-match consistency also penalises the more varied captions of v2.
5. **Validation loss and caption metrics disagree.** The model with the lowest validation loss (v2 + D4) is not the one with the best captions (v2 Initial).

Limitation: only `best.pt` (minimum validation loss) and `latest.pt` are kept. Because the v2 + D4 validation loss is nearly flat from epoch 8 to 20, a later epoch could give better captions. This is tested in Section 6 below.

## 6. Checkpoint Selection Analysis

To test whether minimum validation loss selects the epoch with the best captions, both v2 runs were retrained with identical settings while keeping the weights of every epoch, and every epoch was scored with greedy decoding and the unified evaluation.

```bash
# Same training as train_v2.py, plus runs/<name>/epochs/epoch_XX.pt for every epoch
python -u -m src.scratch.train_v2_epochs --config configs/scratch/v2_initial.json --output-dir runs/v2_initial_epochs
python -u -m src.scratch.train_v2_epochs --config configs/scratch/v2_d4.json --output-dir runs/v2_d4_epochs

# Greedy decoding + Full / Clean Validation metrics for every epoch (resumable)
python -m src.scratch.epoch_eval --run-dir runs/v2_initial_epochs --output results/v2_checkpoint_selection/v2_initial_epochs.json
python -m src.scratch.epoch_eval --run-dir runs/v2_d4_epochs --output results/v2_checkpoint_selection/v2_d4_epochs.json
```

`train_v2_epochs.py` only adds the per-epoch snapshots (about 58 MB each); training is unchanged. The retrained runs reproduce the original runs exactly: every epoch's training and validation loss, and the metrics of the loss-selected epochs, match `results/v2_initial/` and `results/v2_d4/`. Only the Validation Set is used.

| Model | Selection | Epoch | Val loss | Full CIDEr | Clean CIDEr | Clean BLEU-4 | Unique captions |
|---|---|---:|---:|---:|---:|---:|---:|
| v2 Initial | Min Val loss | 7 | 2.598 | 1.551 | 0.869 | 0.207 | 212 |
| v2 Initial | Max Clean CIDEr | 17 | 2.667 | 1.926 | **1.116** | 0.250 | 407 |
| v2 + D4 | Min Val loss | 8 | 2.593 | 1.505 | 0.725 | 0.179 | 192 |
| v2 + D4 | Max Clean CIDEr | 24 | 2.728 | 2.164 | **1.260** | 0.276 | 299 |

Mean Clean CIDEr over ten-epoch windows:

| Model | Epochs 1–10 | Epochs 11–20 | Epochs 21–30 |
|---|---:|---:|---:|
| v2 Initial | 0.708 | 1.001 | 0.930 |
| v2 + D4 | 0.700 | 0.978 | **1.113** |

Findings:

1. **Minimum validation loss selects checkpoints far too early.** Caption quality keeps improving for about ten epochs after validation loss starts to rise.
2. **The negative effect of D4 in Section 5 is an artefact of checkpoint selection.** Trained longer, v2 + D4 gives the best captions of all Track A runs.
3. **Full and Clean CIDEr select the same best epoch** (17 and 24), so Full Validation CIDEr can be used for selection, keeping Clean Validation as a diagnostic subset.
4. **Single-epoch scores are noisy:** Clean CIDEr changes by about 0.10–0.12 (standard deviation) between consecutive epochs, so the peak values are optimistic and the window means are the more reliable comparison.

A likely cause is that validation loss is teacher-forced against only the first reference caption, while CIDEr scores generated captions against all five references. See Section 4.5.5 of `notebooks/Project_Notebook_v2.ipynb` for plots and discussion.

### 6.1 Decoding and Rotation at the CIDEr-Selected Checkpoints

The decoding comparison (notebook Section 7, `notebooks/Project_Notebook_decoding.ipynb`, `decoding_bootstrap.py`) and the rotation scene analysis (notebook Section 8, `notebooks/Project_Notebook_rotation.ipynb`, `rotation_scene_analysis.py`) were originally run on the loss-selected checkpoints. Their key comparisons were repeated on Epoch 17 (v2 Initial) and Epoch 24 (v2 + D4):

```bash
python -m src.scratch.beam_search --checkpoint runs/v2_initial_epochs/epochs/epoch_17.pt --beam-sizes 1 3 --output-dir runs/v2_selected/decoding/v2_initial_ep17
python -m src.scratch.beam_search --checkpoint runs/v2_d4_epochs/epochs/epoch_24.pt --beam-sizes 1 3 --output-dir runs/v2_selected/decoding/v2_d4_ep24
python -m src.scratch.rotation_eval --checkpoint runs/v2_initial_epochs/epochs/epoch_17.pt --name v2_initial_ep17 --include-flips --output-dir runs/v2_selected/rotation
python -m src.scratch.rotation_eval --checkpoint runs/v2_d4_epochs/epochs/epoch_24.pt --name v2_d4_ep24 --include-flips --output-dir runs/v2_selected/rotation
python -m src.scratch.rotation_scene_analysis --model "v2 Initial, Epoch 17" runs/v2_selected/rotation v2_initial_ep17 --model "v2 + D4, Epoch 24" runs/v2_selected/rotation v2_d4_ep24 --output results/v2_checkpoint_selection/selected_scene_analysis.json
```

The bootstrap pairs are listed in `results/v2_checkpoint_selection/selected_bootstrap.json`.

| Model, checkpoint | Decoding | Clean CIDEr | Names correct scene | Scene stability |
|---|---|---:|---:|---:|
| v2 Initial, Ep 7 | Beam 3 (notebook Section 7 recommendation) | 0.953 | — | — |
| v2 Initial, Ep 17 | Greedy | 1.116 | 65.8% | 79.1% |
| v2 Initial, Ep 17 | Beam 3 | 1.113 | — | — |
| **v2 + D4, Ep 24** | **Greedy** | **1.260** | **73.2%** | **91.0%** |
| v2 + D4, Ep 24 | Beam 3 | 1.271 | — | — |

- Beam size 3 gives no significant Clean gain at either selected checkpoint (p = 0.93 and 0.69), only a significant Full gain, as for v1.
- v2 + D4 at Epoch 24 names the correct scene more often than v2 Initial (73.2% against 65.8%), reversing the notebook Section 8 result at Epoch 8 (46.0% against 52.6%).
- v2 + D4 Epoch 24 greedy exceeds v2 Initial Epoch 17 greedy by +0.144 Clean CIDEr (95% CI [+0.043, +0.253]) and the notebook Section 7 recommendation by +0.306 ([+0.205, +0.417]).

Recommended final Track A configuration: **v2 + D4, checkpoint selected by maximum Full Validation CIDEr (Epoch 24), greedy decoding.** See Sections 4.5.6, 4.5.7 and 4.5.9 of the notebook.

### 6.2 Final Test Evaluation

The Track A final configuration was frozen on the Validation Set (work.txt 8.1) and evaluated once on the Test Set (1,093 images) with the unified evaluation pipeline. The test results are not used for any further selection.

```bash
python -m src.scratch.beam_search --checkpoint runs/v2_d4_epochs/epochs/epoch_24.pt --split test --allow-test --beam-sizes 1 --output-dir runs/v2_final_test
```

| Model | Split | BLEU-1 | BLEU-4 | METEOR | ROUGE-L | CIDEr |
|---|---|---:|---:|---:|---:|---:|
| v2 + D4, Epoch 24, greedy | Test (Full, 1,093) | 0.625 | 0.285 | 0.251 | 0.468 | 0.744 |

Files: `results/v2_d4_final/` (`test_predictions.json`, `test_metrics.json`, `val_metrics.json`, `run_info.json`). The checkpoint is `v2_d4_epoch24.pt` in GitHub Release `v1.0.0` (SHA-256 `dc82fcfffecc2fee0feb5ca8be20fd9e51df23474a2f78dcbb34d779348d34df`). Load it with:

```python
import torch
from src.scratch.resnet_model import build_model

ckpt = torch.load("v2_d4_epoch24.pt", map_location="cpu", weights_only=True)
model = build_model(ckpt["model_config"])
model.load_state_dict(ckpt["model_state"])
model.eval()
itos = ckpt["itos"]  # index -> token vocabulary (1,891 tokens)
```

## 7. Requirements

- PyTorch and torchvision with CUDA. BF16 requires an Ampere or newer GPU (for example RTX 30-series or A100); otherwise `auto` falls back to FP32.
- `pycocoevalcap` and Java, for the evaluation run at the end of training (see `docs/EVALUATION_PIPELINE.md`).
