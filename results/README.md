# Experiment records

[Project overview](../README.md) · [Reproduce scores](../docs/EVALUATION_PIPELINE.md) · [Executed notebook](../notebooks/Project_Notebook_Final.ipynb)

## Test split · 1,093 images

These three folders contain one prediction per test image. The two trained systems form the main comparison in notebook section 6. Zero-shot BLIP is the transfer baseline in section 5.

| System | Decoding | CIDEr | Files |
|---|---|---:|---|
| ResNet18–Transformer + D4 | Greedy, epoch 24 | 0.7438 | [Predictions](v2_d4_final/test_predictions.json) · [Metrics](v2_d4_final/test_metrics.json) · [Run](v2_d4_final/run_info.json) |
| BLIP zero-shot | Beam 3 | 0.1367 | [Predictions](blip_zeroshot/test_predictions.json) · [Metrics](blip_zeroshot/test_metrics.json) · [Run](blip_zeroshot/run_info.json) |
| BLIP fully fine-tuned | Beam 3, epoch 3 | 0.9893 | [Predictions](blip_base_full_valloss/test_predictions.json) · [Metrics](blip_base_full_valloss/test_metrics.json) · [Run](blip_base_full_valloss/run_info.json) |

To compare any image from the README without installing packages, run this from the repository root. Replace `276` with another test ID.

```python
import json
from pathlib import Path

for run in ("blip_zeroshot", "v2_d4_final", "blip_base_full_valloss"):
    path = Path("results") / run / "test_predictions.json"
    print(run, json.loads(path.read_text(encoding="utf-8"))["276"])
```

## Validation experiments

| Question | Records |
|---|---|
| Does the CNN use visual information? | [V1 baseline and shuffle test](scratch_baseline_v1/) |
| How do encoder choice and orientation affect the minimum-loss checkpoint? | [Local V1 and V1 + D4](scratch_augment_d4/) · [V2](v2_initial/) · [V2 + D4](v2_d4/) |
| Does another checkpoint change the outcome? | [Per-epoch scores, paired bootstrap and selected models](v2_checkpoint_selection/) |
| How do decoding and orientation affect earlier checkpoints? | [Beam search](scratch_beam_comparison/) · [Scene analysis](scratch_rotation_analysis/) |
| Which pretrained model transfers best before training? | [GIT](git_zeroshot/) · [BLIP](blip_zeroshot/) |
| Does BLIP need to update the vision encoder or train with rotations? | [Full tuning](blip_base_full/) · [Frozen vision](blip_freeze_vision/) · [No D4](blip_no_rotate_aug/) |
| How much can we achieve with fewer trainable parameters? | [Decoder only](partial_frozen_ViT/) · [LoRA](partial_lora/) |
| Does decoder-only training benefit from augmentation or resampling? | [Rotation](frozen_ViT_rotation/) · [Scale](frozen_ViT_scale/) · [Balanced sampling](frozen_ViT_balanced/) · [Combined](frozen_ViT_all/) · [View summaries](rotation_eval/) |

## Reading the files

- `val_metrics.json` reports full and clean validation. `test_metrics.json` covers the complete test split. Prediction keys are RSICD image IDs.
- `v2_d4` records the minimum-loss checkpoint at epoch 8. `v2_d4_final` records the checkpoint selected by full validation CIDEr at epoch 24.
- `blip_base_full` is the augmentation study. `blip_base_full_valloss` is the final run, which also logged validation loss. Both used quick validation CIDEr for checkpoint selection.
- `history.json` and `run_info.json` describe training. Paths and flags in these files reflect the original machines and training invocations. A separate prediction step can produce test results even when training recorded `eval_test: false`.
- `val_challenges.json` and rotation summaries contain robustness scores. Intermediate predictions for individual rotations and scales are generated on demand. See the [BLIP guide](../docs/FINETUNING.md) for the challenge command.

Keep new experiment outputs under `runs/` or `outputs/` to avoid replacing the records used by the notebook.
