# Reproduce the caption scores

[Overview](../README.md) · [Data setup](DATA_PIPELINE.md) · [Experiment records](../results/README.md)

## Rescore the three test runs

Put `dataset_rsicd.json` in `data/rsicd/`. The [shared evaluator](../src/evaluation/evaluate.py) only reads annotations and predictions. Run the following in a writable Python environment with a Java runtime on `PATH`.

```bash
python -m pip install pycocoevalcap==1.2
java -version
python -m src.evaluation.test_metrics

for run in blip_zeroshot v2_d4_final blip_base_full_valloss; do
  python -m src.evaluation.evaluate --split test \
    --predictions "results/$run/test_predictions.json" \
    --output "outputs/$run/test_metrics.json"
done
```

The first check uses one human caption from each of 20 images as a simulated prediction. The loop scores actual model predictions. Compare `full.metrics` in each new file with the corresponding [saved report](../results/README.md). Test CIDEr should round to **0.1367**, **0.7438** and **0.9893** in that order.

To score validation captions, use the same interface.

```bash
python -m src.evaluation.evaluate --split val \
  --predictions results/blip_base_full_valloss/val_predictions.json \
  --output outputs/blip_base_full_valloss/val_metrics.json
```

Or call it directly from Python.

```python
from src.evaluation.evaluate import evaluate

report = evaluate("results/blip_base_full_valloss/val_predictions.json", "val")
for group in ("full", "clean"):
    print(group, report[group]["num_images"], report[group]["metrics"]["CIDEr"])
```

## Score another model

Use a JSON object with one caption string per original RSICD `imgid`. For example, these are two entries from the [fine-tuned test predictions](../results/blip_base_full_valloss/test_predictions.json).

```json
{
  "276": "many planes are parked in an airport",
  "277": "several buildings are near a piece of green meadow"
}
```

Supply the complete split. Missing or extra IDs fail validation. Filenames and row offsets cannot substitute for image IDs. The same [metrics code](../src/evaluation/metrics.py) applies PTB tokenisation before computing BLEU-1 to BLEU-4, METEOR, ROUGE-L and CIDEr. The [Java wrapper](../src/finetuning/meteor_fix.py) filters JVM logging from tokenizer and METEOR output so warning lines cannot shift prediction alignment.

## Why report two validation scores?

```bash
python -m src.evaluation.overlap_audit
python -m src.evaluation.references
```

The [audit](../src/evaluation/overlap_audit.py) lowercases text and collapses whitespace while preserving punctuation. Of 1,094 validation images, 598 have at least one reference in the training text. For 197 of those, all five references match one training image after sorting, including multiplicities. This is a text comparison. It cannot establish whether the images are duplicates.

| Group | Images | Scratch CIDEr | Fine-tuned BLIP CIDEr |
|---|---:|---:|---:|
| Full validation | 1,094 | 2.1636 | 3.0105 |
| Clean validation | 496 | 1.2597 | 1.9592 |
| Official test | 1,093 | 0.7438 | 0.9893 |

We selected checkpoints using full validation. The clean subset contains images with no exact training-caption match. For clean CIDEr, we average the full validation per-image scores over those 496 IDs, keeping inverse document frequencies fixed. We recompute the other metrics on the subset. The test report uses its own corpus and includes only the full split.

References also differ between splits. For instance, 376 test images have a reference in training, compared with 598 validation images. Differences in scene mix and reference diversity can affect the gap. We compare systems within each split and use the held-out test scores for the headline comparison.
