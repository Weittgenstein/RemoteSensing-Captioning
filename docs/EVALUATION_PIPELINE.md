
# Unified Caption Evaluation Pipeline

## 1. Overview

This module provides a shared evaluation interface for the
COMP9444 RSICD Image Captioning Project.

Both model tracks must use the same evaluation pipeline:

- Track A: CNN Encoder + Transformer Decoder (From Scratch)
- Track B: Pretrained / Fine-tuned VLM

Supported metrics:

- BLEU-1, BLEU-2, BLEU-3, BLEU-4
- METEOR
- ROUGE-L
- CIDEr

Metrics are computed using `pycocoevalcap` with PTB tokenization.

## 2. Dataset and Evaluation Splits

The official RSICD splits are preserved.

| Split | Number of Images |
|---|---:|
| Train | 8,734 |
| Validation | 1,094 |
| Test | 1,093 |

Each image has five reference captions. All original references,
including duplicate captions, are retained.

### Validation Subsets

We additionally provide two diagnostic subsets:

| Subset | Images | Definition |
|---|---:|---|
| Full | 1,094 | All official validation images |
| Clean | 496 | No reference caption exactly matches a training caption |
| Overlapping | 598 | At least one reference caption matches a training caption |

Caption matching is case-insensitive and ignores whitespace
differences. Punctuation is preserved.

These subsets do not modify the original data splits.

Full Validation is currently the default for model selection.
Clean Validation is used for additional diagnostic analysis.

The official Test Set remains unchanged.

## 3. Environment Setup

Install the evaluation dependency:

```bash
python -m pip install pycocoevalcap
```

Java is required for PTB tokenization and METEOR:

```bash
java -version
```

On Ubuntu, install Java if necessary:

```bash
sudo apt install default-jre
```

Run all commands from the repository root.

The RSICD annotation file is expected at:

```text
data/rsicd/dataset_rsicd.json
```

## 4. Prediction Format

Models must produce a JSON object mapping image IDs to generated
captions.

Example:

```json
{
  "318": "an airport with several runways .",
  "319": "several buildings surrounded by trees ."
}
```

Requirements:

- JSON keys must be RSICD `imgid` values converted to strings.
- Values must be generated caption strings.
- Exactly one caption per image.
- Include all images in the requested evaluation split.
- Do not include image IDs from other splits.
- Do not use filenames or DataLoader batch positions as IDs.

Each model may use its own tokenizer and image processor during
inference. The evaluation module applies shared tokenization.

## 5. Command-Line Evaluation

### Full + Clean Validation

```bash
python -m src.evaluation.evaluate \
    --predictions outputs/val_predictions.json \
    --split val \
    --output outputs/val_metrics.json
```

The pipeline reports:

- Full Validation: 1,094 images
- Clean Validation: 496 images

All seven evaluation metrics are computed.

### Official Test Evaluation

```bash
python -m src.evaluation.evaluate \
    --predictions outputs/test_predictions.json \
    --split test \
    --output outputs/test_metrics.json
```

Test evaluation reports metrics for all 1,093 images.

The Test Set must not be used to select checkpoints, tune
hyperparameters, or determine early stopping.

## 6. Python API

Load reference captions and image groups:

```python
from src.evaluation.references import load_reference_sets

references, groups = load_reference_sets("val")

# references[image_id] -> list of five captions
# groups["full"]        -> all validation image IDs
# groups["clean"]       -> non-overlapping image IDs
# groups["overlapping"] -> overlapping image IDs
```

Compute metrics directly:

```python
from src.evaluation.metrics import compute_coco_metrics

overall, per_image = compute_coco_metrics(
    references,
    predictions,
)
```

Both dictionaries must contain exactly the same image IDs.

For the standard Full/Clean evaluation workflow, use
`src.evaluation.evaluate` instead.

## 7. CIDEr and Clean Validation

CIDEr uses reference-corpus-dependent n-gram statistics.

For the validation comparison:

1. Evaluate the full validation set.
2. Obtain CIDEr scores for individual images.
3. Average the full-validation CIDEr per-image scores over
   the Clean Validation image IDs.

This keeps CIDEr's reference-corpus statistics fixed between
Full and Clean Validation.

Other metrics are recomputed for the Clean subset using the
same evaluation implementation.

Clean Validation is a diagnostic subset, not a replacement
for the official split.

## 8. Model Comparison Protocol

Both tracks should:

- Use the same official RSICD splits.
- Generate one caption for every evaluation image.
- Preserve the original image IDs.
- Use the same evaluation pipeline.
- Record the model checkpoint and decoding configuration.
- Report official Test results using the same metrics.

The model-selection protocol must be agreed upon before
using Test results. Full Validation is the current default,
while Clean Validation is diagnostic.

Full and Clean Validation results may differ because of
caption overlap and differences in sample composition.
Such differences alone do not prove data leakage or memorization.

## 9. Module Structure

```text
src/evaluation/
├── overlap_audit.py
├── references.py
├── metrics.py
├── evaluate.py
└── test_metrics.py
```

- `overlap_audit.py`: Cross-split caption overlap statistics.
- `references.py`: Reference loading and subset definitions.
- `metrics.py`: Shared COCO caption metrics.
- `evaluate.py`: Command-line evaluation interface.
- `test_metrics.py`: Basic functionality checks.

## 10. Verification Status

### Completed

**Data Integrity and Evaluation Pipeline**
- Cross-split caption overlap audit.
- Reference loading and validation subset construction.
- COCO metric functionality test on 20 images.
- Full/Clean Validation oracle-style evaluation.
- Validation of all seven evaluation metrics: BLEU-1/2/3/4, METEOR, ROUGE-L, and CIDEr.

**Integration Testing with Actual Model Predictions**
- Successfully integrated the unified evaluation pipeline with the From-Scratch CNN–Transformer Baseline.
- Generated one caption for each of the 1,094 validation images.
- Verified prediction and reference image ID consistency.
- Successfully computed all seven COCO metrics on Full Validation (1,094 images) and Clean Validation (496 images).
- Confirmed successful end-to-end evaluation of actual model-generated captions.

**Baseline Integration Results**

| Metric | Full Validation | Clean Validation |
|---|---:|---:|
| BLEU-1 | 0.5687 | 0.5138 |
| BLEU-2 | 0.4259 | 0.3468 |
| BLEU-3 | 0.3320 | 0.2450 |
| BLEU-4 | 0.2639 | 0.1772 |
| METEOR | 0.2763 | 0.2266 |
| ROUGE-L | 0.4934 | 0.3805 |
| CIDEr | 1.3618 | 0.7344 |

These results were obtained using the From-Scratch Baseline checkpoint selected at Epoch 10 based on minimum Full Validation loss.

The oracle-style test uses a reference caption as the prediction and is intended only for functionality verification. Its scores are not model performance results.

In contrast, the baseline integration results above were computed using actual model-generated captions.

### Pending

- Integration verification with the pretrained/fine-tuned VLM track.
- Additional edge-case and regression tests.
- Dependency version pinning for full reproducibility.
- Final evaluation on the official Test Set (1,093 images).

### Evaluation Policy

- Full Validation remains the primary evaluation and checkpoint-selection set.
- Clean Validation is used for supplementary diagnostic analysis.
- The original RSICD data splits remain unchanged.
- The official Test Set is reserved for final evaluation after model configurations are frozen.
