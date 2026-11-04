# Improved Model v2: ResNet18 Encoder

## 1. Overview

v2 replaces the v1 CNN encoder with a **randomly initialised ResNet18**. Everything else is inherited unchanged from Baseline v1, so v1 and v2 differ only in how images are represented.

| Component | Baseline v1 | Improved Model v2 |
|---|---|---|
| Visual encoder | Four convolution stages | ResNet18, conv1 to layer4 |
| Initialisation | Random | Random, `weights=None` |
| Feature map, 224 × 224 input | 14 × 14 × 256 | 7 × 7 × 512 |
| Visual tokens | 196 × 256 | 49 × 256, after a linear projection |
| Visual positional embedding | 196 learnable | 49 learnable |
| Token embedding, decoder, output layer | Two-layer Transformer decoder | Same as v1 |
| Vocabulary, tokenisation | Training captions, minimum frequency 2 | Same as v1 |
| Greedy generation | `generate()` | Same as v1 |

ResNet18's global average pooling and classification head are removed, so the spatial feature map is kept and passed to the decoder through cross-attention.

## 2. Implementation

**Module:** `src/scratch/resnet_model.py`

- `ScratchResNet18` subclasses `ScratchBaseline` and overrides only the encoder, the visual positional embedding and `encode_images()`.
- `build_model(model_config)` rebuilds either model from a checkpoint's `model_config`. Use `"architecture": "v2_resnet18"` for v2. Configurations without an `"architecture"` key are treated as v1, so existing v1 checkpoints keep working.

```python
from src.scratch.resnet_model import ScratchResNet18

model = ScratchResNet18(vocab_size=len(itos), d_model=256, max_len=40)
logits = model(images, tokens)        # same interface as ScratchBaseline
captions = model.generate(images)     # greedy decoding, as in v1
```

No existing v1 file is modified.

## 3. Basic Model Checks

Run from the repository root:

```bash
python -m src.scratch.test_resnet_model
```

The script checks output shapes, parameter counts, gradient flow to every parameter, the causal mask, image dependence, greedy generation, the checkpoint round trip through `build_model()` and, on a supported GPU, a BF16 forward and backward pass. No dataset is required.

## 4. Small-Batch Overfitting Test

Run from the repository root, with the RSICD dataset in `data/rsicd/`:

```bash
python -u -m src.scratch.overfit_small_batch --architecture v2_resnet18 --output runs/overfit_v2.json
```

The model is trained for 300 steps on the first 8 training images, each with its first reference caption. The vocabulary, preprocessing, AdamW settings and gradient clipping match `train_baseline.py`. The test passes when the evaluation-mode loss is at most 0.1 and all 8 captions are reproduced exactly.

The same test can be run on v1 with `--architecture v1_cnn`.

## 5. Integration with Training

`train_baseline.py` creates `ScratchBaseline` directly. To train v2 without modifying it, a training script can either:

1. Build the model with `ScratchResNet18` and add `"architecture": "v2_resnet18"` to the saved `model_config`, so evaluation scripts can rebuild it with `build_model()`; or
2. Wrap `train_baseline.main()` in the same way as `train_augmented.py`.

Expected differences from v1 during training:

- The model has about 4.1 times as many parameters, mostly in the encoder, so the overfitting risk is higher. Orientation augmentation can be reused.
- Each training step is slower than v1 because of the deeper encoder.
- BatchNorm uses running statistics in evaluation mode, so very small batch sizes may make validation results less stable.
