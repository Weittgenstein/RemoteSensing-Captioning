# Adapting pretrained captioners to aerial images

[Overview](../README.md) · [Environment and data](DATA_PIPELINE.md) · [Scoring](EVALUATION_PIPELINE.md) · [Notebook section 5](../notebooks/Project_Notebook_Final.ipynb)

We first ran [BLIP-base](https://huggingface.co/Salesforce/blip-image-captioning-base) and [GIT-base](https://huggingface.co/microsoft/git-base-coco) without RSICD training. BLIP scored higher on both validation groups, so we used it to compare three ways of updating the model.

| Run | Trainable parameters | Full val CIDEr | Clean val CIDEr |
|---|---:|---:|---:|
| [GIT zero-shot](../results/git_zeroshot/val_metrics.json) | 0 | 0.1680 | 0.1466 |
| [BLIP zero-shot](../results/blip_zeroshot/val_metrics.json) | 0 | 0.2184 | 0.1996 |
| [BLIP LoRA](../results/partial_lora/val_metrics.json) | 1.18M | 2.4734 | 1.4971 |
| [BLIP decoder only](../results/partial_frozen_ViT/val_metrics.json) | 137.9M | 2.7904 | 1.7605 |
| [BLIP full, final run](../results/blip_base_full_valloss/val_metrics.json) | 224.0M | 3.0105 | 1.9592 |

LoRA updates rank-16 adapters on attention query and value projections in both components. It reached 2.4734 full validation CIDEr with roughly 0.5% of the parameters trainable. Only zero-shot BLIP and the full fine-tuning run above have test results in this track.

## Reproduce the BLIP comparison

The [training script](../src/finetuning/train_blip.py) downloads the pretrained model on first use unless already cached. Install the [dependencies](../requirements.txt), prepare the extracted RSICD data and check that Java is available. Use new output directories under `runs/`.

```bash
python -m src.finetuning.train_blip --zero_shot --output_dir runs/blip_zeroshot
python -m src.finetuning.train_blip --output_dir runs/blip_full \
  --epochs 8 --batch_size 16 --grad_accum 2 --track_val_loss --seed 42
```

The [final run](../results/blip_base_full_valloss/run_info.json) used a Tesla T4 with FP16. Training sampled one distinct caption per image per epoch and applied a random quarter-turn and optional flip. AdamW used learning rates of 0.00001 for the vision encoder and 0.00003 for the decoder, weight decay 0.05, 5% linear warm-up and cosine decay.

We allowed eight epochs with early stopping after three without improvement. A fast approximation to full validation CIDEr selected **epoch 3**. The `--track_val_loss` flag records teacher-forced loss for analysis. The directory name `blip_base_full_valloss` refers to this extra logging. All reported metrics use the shared PTB-tokenised evaluator.

Use `--resume` with the original options to resume from `last.pt`. Once the configuration is fixed, the following commands evaluate both validation and test. The first loads the saved model and processor from `runs/blip_full/best/`. Decoding uses beam width 3, lengths 5–30 and repetition penalty 1.2.

```bash
python -m src.finetuning.train_blip --predict_only --eval_test --output_dir runs/blip_full
python -m src.finetuning.train_blip --zero_shot --eval_test --output_dir runs/blip_zeroshot_test
```

To reproduce the GIT baseline, see the `RUN_GIT_ZERO_SHOT` cells in section 5 of the notebook. They can overwrite the saved GIT run. Use a separate checkout if you want to regenerate those files.

## Which changes helped?

We used the original [full run](../results/blip_base_full/) for the following ablations. It reached 3.0126 full validation CIDEr. The separate [final run](../results/blip_base_full_valloss/) reached 3.0105 and supplied the test captions.

```bash
python -m src.finetuning.train_blip --freeze_vision --output_dir runs/blip_frozen
python -m src.finetuning.train_blip --no_rotate_aug --output_dir runs/blip_no_d4
python -m src.finetuning.rotation_eval_blip --model_dir runs/blip_full/best \
  --name blip_full --include_flips --output_dir runs/blip_rotation
```

- [Freezing the vision encoder](../results/blip_freeze_vision/) gave 2.7991 full CIDEr. This run used D4 augmentation and quick CIDEr for selection. The decoder-only experiment in the table used no D4 and selected with PTB-tokenised CIDEr.
- [Removing D4](../results/blip_no_rotate_aug/) reduced full CIDEr to 2.9252. Exact caption agreement across transformed views fell from 70.9% to 66.2%.

## Decoder-only training and LoRA

```bash
python -m src.finetuning.train_partial --partial_mode decoder_only \
  --results_dir runs --run_name partial_frozen_ViT
python -m src.finetuning.train_partial --partial_mode lora \
  --results_dir runs --run_name partial_lora
python -m src.finetuning.train_partial --challenges_only \
  --results_dir runs --run_name partial_frozen_ViT
```

[train_partial](../src/finetuning/train_partial.py) accepts `--rotate_aug`, `--scale_aug` and `--balanced_sampling` individually or together. Use a new run name for each setting because the challenge code reuses cached predictions. The [challenge summaries](../results/partial_frozen_ViT/val_challenges.json) retain rotation, scale and category scores. The per-view prediction caches can be regenerated from the corresponding checkpoint.

Inverse-frequency sampling reduced full validation CIDEr from 2.7904 to [2.0472](../results/frozen_ViT_balanced/val_metrics.json). Numeric filenames can each form a separate category under the sampler, giving those images disproportionate weight. These filename-derived categories are an imperfect proxy for scene labels.
