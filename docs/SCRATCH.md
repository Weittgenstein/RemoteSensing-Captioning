# Training a captioner from scratch

[Overview](../README.md) · [Environment and data](DATA_PIPELINE.md) · [Scoring](EVALUATION_PIPELINE.md) · [Notebook section 4](../notebooks/Project_Notebook_Final.ipynb)

We changed the visual encoder while keeping the decoder design and vocabulary fixed. Both encoders start with random weights.

| | [V1 CNN](../src/scratch/baseline_model.py) | [V2 ResNet18](../src/scratch/resnet_model.py) |
|---|---|---|
| Visual backbone | Four convolutional stages, BatchNorm and GELU | ResNet18 through layer 4, no pooling head or classifier |
| Feature grid | 14 × 14 × 256 | 7 × 7 × 512 |
| Decoder input | 196 tokens of width 256 | 49 tokens projected to width 256 |
| Total parameters | 3,527,267 | 14,408,099 |

Learned positions preserve the grid layout. Each of two Transformer layers uses four heads for masked self-attention over the caption prefix and cross-attention to the image. The feed-forward width is 1,024. We lowercase and split training captions on whitespace, keep words seen at least twice and add four special tokens for a vocabulary of 1,891. Captions have at most 40 tokens including start and end markers.

## Caption a single image

With the [epoch 24 snapshot](https://github.com/Weittgenstein/RemoteSensing-Captioning/releases/tag/v1.0.0) saved as `checkpoints/v2_d4_epoch24.pt`, this example runs on CPU using a test image from the README. The full dataset is unnecessary. Compare the file hash with the [recorded SHA-256](../results/v2_d4_final/run_info.json) before loading it.

```python
import torch
from PIL import Image
from src.scratch.resnet_model import build_model
from src.scratch.train_baseline import decode_caption, prepare_images

checkpoint = torch.load("checkpoints/v2_d4_epoch24.pt", map_location="cpu", weights_only=True)
model = build_model(checkpoint["model_config"])
model.load_state_dict(checkpoint["model_state"])
model.eval()

with Image.open("docs/examples/port_373.jpg") as image:
    batch = prepare_images([image.convert("RGB").resize((224, 224))], "cpu")
print(decode_caption(model.generate(batch)[0], checkpoint["itos"]))
```

## Check the implementation

```bash
python -m src.scratch.test_resnet_model
python -m src.scratch.overfit_small_batch --architecture v2_resnet18 \
  --output runs/overfit_v2.json
```

The first check needs no data. It tests shapes, gradients, masking, image dependence, generation and checkpoint restoration. The second trains on eight RSICD examples for 300 steps and checks whether the model can reproduce their captions.

## Baseline and image dependence

```bash
python -m src.scratch.train_baseline --epochs 15 --batch-size 32 --lr 3e-4 \
  --seed 42 --precision auto --output-dir runs/scratch_baseline
python -m src.scratch.ablate_image_shuffle --checkpoint runs/scratch_baseline/best.pt \
  --seeds 42 43 44 --output runs/scratch_baseline/shuffle_ablation.json
```

The [original A100 run](../results/scratch_baseline_v1/) selected epoch 10 by minimum validation loss and reached 0.7344 clean validation CIDEr. Shuffling images while keeping target captions fixed increased mean full validation loss from 2.6058 to 3.0842. The model used visual information, although it still confused scenes.

For the encoder comparison, we [retrained V1 locally](../results/scratch_augment_d4/) on the same RTX 3060 Laptop GPU as V2. At the minimum-loss checkpoints, clean CIDEr rose from 0.7014 for local V1 to 0.8685 for V2. These two V1 values come from separate runs.

## Train V2 and select a checkpoint

The [D4 configuration](../configs/scratch/v2_d4.json) uses 30 epochs, batch size 32 and seed 42. The [training loop](../src/scratch/train_baseline.py) uses AdamW at 0.0003, weight decay 0.0001, gradient clipping at 1.0 and teacher-forced cross-entropy. Each training image gets one randomly sampled reference and one of [eight orientations](../src/scratch/augmentations.py). Validation loss uses the first reference, while CIDEr scores generated captions against all five.

```bash
python -m src.scratch.train_v2_epochs --config configs/scratch/v2_d4.json \
  --output-dir runs/v2_d4_epochs
python -m src.scratch.epoch_eval --run-dir runs/v2_d4_epochs \
  --output runs/v2_d4_epochs/scores.json
```

Use [v2_initial.json](../configs/scratch/v2_initial.json) and a separate output directory for the unaugmented run. CLI settings override the JSON. To resume training, repeat the original command with `--resume` and the same augmentation. The epoch count is the total target. Use `--backup-dir` to keep a second checkpoint copy.

- `latest.pt` stores the state for resuming. `best.pt` tracks minimum validation loss.
- [train_v2_epochs](../src/scratch/train_v2_epochs.py) also saves `epochs/epoch_XX.pt` for each epoch. The standard [train_v2](../src/scratch/train_v2.py) workflow omits these snapshots.
- [epoch_eval](../src/scratch/epoch_eval.py) skips epochs already in the output JSON. Use a fresh output path for each run.

| Run | Selection rule | Epoch | Full val CIDEr | Clean val CIDEr |
|---|---|---:|---:|---:|
| [V2](../results/v2_checkpoint_selection/v2_initial_epochs.json) | Minimum loss | 7 | 1.5505 | 0.8685 |
| V2 | Maximum full CIDEr | 17 | 1.9259 | 1.1160 |
| [V2 + D4](../results/v2_checkpoint_selection/v2_d4_epochs.json) | Minimum loss | 8 | 1.5050 | 0.7247 |
| **V2 + D4** | **Maximum full CIDEr** | **24** | **2.1636** | **1.2597** |

At minimum loss, D4 appeared to hurt caption quality. Selecting on full validation CIDEr reversed that ordering. The clean CIDEr difference between the selected runs was +0.1437, with a paired bootstrap 95% interval of [0.0430, 0.2533] over images. Both runs used a single training seed.

## Decoding and rotation tests

Use the checkpoint selected on your validation run. The commands below use epoch 24 from our run.

```bash
ckpt=runs/v2_d4_epochs/epochs/epoch_24.pt
python -m src.scratch.beam_search --checkpoint "$ckpt" --beam-sizes 1 3 \
  --output-dir runs/v2_decoding
python -m src.scratch.decoding_bootstrap --pair "greedy vs beam 3" \
  runs/v2_decoding/val_beam1_lp0_tta-none_predictions.json \
  runs/v2_decoding/val_beam3_lp0_tta-none_predictions.json \
  --output runs/v2_decoding/bootstrap.json
python -m src.scratch.rotation_eval --checkpoint "$ckpt" --name v2_d4_ep24 \
  --include-flips --output-dir runs/rotation
python -m src.scratch.rotation_scene_analysis --model "V2 + D4" runs/rotation v2_d4_ep24 \
  --output runs/rotation/scenes.json
```

Beam width 3 raised full CIDEr to 2.3279. On clean validation, the difference was only +0.0112 (95% interval [−0.0569, 0.0742], [1,000 paired resamples](../results/v2_checkpoint_selection/selected_bootstrap.json)). We kept greedy decoding.

The [scene analysis](../results/v2_checkpoint_selection/selected_scene_analysis.json) compares the original image with seven transformed views on 879 validation images. Scene stability counts a pair as stable if both captions name the correct scene or both miss it. V2 at epoch 17 scored 79.1% and V2 + D4 at epoch 24 scored 91.0%. This measure differs from exact caption equality.

## Final test run

```bash
python -m src.scratch.beam_search --checkpoint runs/v2_d4_epochs/epochs/epoch_24.pt \
  --split test --allow-test --beam-sizes 1 --output-dir runs/v2_final_test
```

To use the released snapshot, point `--checkpoint` at the downloaded file. The CLI writes strategy-specific filenames. We stored the chosen [predictions](../results/v2_d4_final/test_predictions.json) and [metrics](../results/v2_d4_final/test_metrics.json) under the common filenames used by the notebook.
