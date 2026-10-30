# RemoteSensing-Captioning

Remote sensing image caption generation using **from-scratch CNN–Transformer architectures** and **pretrained vision-language models (VLMs)**.

This project investigates two approaches to generating natural-language descriptions of remote sensing imagery: training a lightweight image captioning model from scratch and adapting a pretrained vision-language model through fine-tuning.

Developed as part of **COMP9444 Neural Networks and Deep Learning** at the University of New South Wales (UNSW).

## 1. Project Overview

Remote sensing image captioning aims to automatically describe the visual content of aerial and satellite imagery, including buildings, roads, vegetation, land use, and spatial relationships.

Unlike conventional image captioning, remote sensing imagery presents challenges such as varying object scales, dense scenes, and complex spatial arrangements.

We investigate the following research question:

**How does training a CNN–Transformer captioning model from scratch compare with adapting a pretrained vision-language model for remote sensing image caption generation?**

The project follows two parallel development tracks:

| Track | Approach | Description |
|---|---|---|
| A | From Scratch | Randomly initialized CNN Encoder and Transformer Decoder |
| B | Pretrained VLM | Baseline inference and fine-tuning of pretrained vision-language models |

Both tracks use the same dataset splits and a unified evaluation framework to support reproducible comparisons.

## 2. Methodology

### Track A — From-Scratch CNN–Transformer

The proposed architecture consists of:

1. **CNN Encoder:** Extracts spatial visual features from input images.
2. **Visual Token Representation:** Converts spatial feature maps into visual tokens.
3. **Transformer Decoder:** Generates captions autoregressively using masked self-attention and cross-attention to visual features.
4. **Output Projection:** Predicts the next token from the decoder's hidden representations.

The model is trained from randomly initialized parameters without pretrained visual or language representations.

### Track B — Pretrained Vision-Language Model

This track investigates the adaptation of pretrained VLMs to the RSICD dataset.

The experimental workflow includes:

1. Baseline inference using a pretrained model.
2. Fine-tuning on RSICD training data.
3. Validation-based checkpoint selection.
4. Evaluation using the shared caption evaluation pipeline.

The final comparison will examine caption quality, training requirements, and the advantages and limitations of both approaches.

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
- Image IDs and filenames.
- A PyTorch-compatible `Dataset` and `DataLoader` interface.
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

These observations motivate further analysis of caption diversity, cross-split reference overlap, and evaluation reliability.

EDA code, figures, and qualitative examples are included in:

`notebooks/Project_Notebook.ipynb`

## 5. Unified Evaluation Pipeline

Both model tracks use a shared evaluation implementation based on **COCO Caption Evaluation**.

### Evaluation Metrics

- BLEU-1
- BLEU-2
- BLEU-3
- BLEU-4
- METEOR
- ROUGE-L
- CIDEr

The pipeline uses a consistent evaluation interface and PTB tokenization.

### Validation Strategy

A dataset audit identified identical reference captions across the official training and validation splits.

To investigate their potential influence on evaluation, we support the following validation sets:

| Validation group | Images | Description |
|---|---:|---|
| Full Validation | 1,094 | Complete official validation split |
| Clean Validation | 496 | No reference caption exactly matches a training caption |
| Overlapping Validation | 598 | At least one reference caption matches a training caption |

Caption overlap is determined using case-insensitive, whitespace-normalized text matching.

**Full Validation remains the default for model selection.** Clean Validation provides an additional diagnostic comparison rather than replacing the official split.

For Full/Clean comparisons, CIDEr uses reference-corpus statistics derived from Full Validation to ensure consistent IDF weighting.

The official Test Set remains unchanged and is reserved for final model evaluation.

### Prediction Format

Each model must generate a JSON file mapping image IDs to predicted captions:

```json
{
  "318": "an airport with several runways .",
  "319": "several buildings surrounded by trees ."
}
```

Requirements:

- Use RSICD `imgid` values as string keys.
- Provide exactly one generated caption per image.
- Include all images in the selected evaluation split.
- Use the shared evaluation pipeline for reporting results.

### Running Evaluation

Validation:

```bash
python -m src.evaluation.evaluate \
    --predictions outputs/val_predictions.json \
    --split val \
    --output outputs/val_metrics.json
```

This produces results for both Full and Clean Validation.

Test:

```bash
python -m src.evaluation.evaluate \
    --predictions outputs/test_predictions.json \
    --split test \
    --output outputs/test_metrics.json
```

For complete installation instructions, API specifications, overlap definitions, and evaluation methodology, see:

**[Evaluation Pipeline Documentation](docs/EVALUATION_PIPELINE.md)**

## 6. Repository Structure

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
│   ├── scratch/                   # Track A development
│   └── finetuning/                # Track B development
│
├── notebooks/
│   └── Project_Notebook.ipynb
│
├── docs/
│   ├── DATA_PIPELINE.md
│   └── EVALUATION_PIPELINE.md
│
├── PROJECT_PLAN.md
└── README.md
```

Model directories are under active development. The structure above represents the intended organisation of the project.

## 7. Getting Started

### Clone the Repository

```bash
git clone https://github.com/Weittgenstein/RemoteSensing-Captioning.git
cd RemoteSensing-Captioning
```

Repository access is required while the project is private.

### Python Environment

Use an existing compatible Python environment or create a virtual environment.

Install the evaluation dependency:

```bash
python -m pip install pycocoevalcap
```

The evaluation pipeline also requires Java for PTB tokenization and METEOR.

Check the installation:

```bash
java -version
```

On Ubuntu, Java can be installed with:

```bash
sudo apt install default-jre
```

Additional PyTorch and model-specific dependencies are required for model training.

### Dataset Setup

Download RSICD from the dataset source and place the annotation JSON and extracted image files under:

`data/rsicd/`

The evaluation module expects:

`data/rsicd/dataset_rsicd.json`

See `docs/DATA_PIPELINE.md` for the dataset setup and loading conventions.

Large dataset files and model checkpoints should not be committed to Git.

### Verify the Data and Evaluation Modules

Run the caption overlap audit:

```bash
python -m src.evaluation.overlap_audit
```

Verify reference loading:

```bash
python -m src.evaluation.references
```

Run the basic COCO metrics functionality test:

```bash
python -m src.evaluation.test_metrics
```

All commands should be executed from the repository root.

## 8. Project Status

| Component | Status |
|---|---|
| Project planning and task allocation | Completed |
| Shared RSICD data pipeline | Completed |
| Dataset integrity checks | Completed |
| Exploratory data analysis | Completed |
| Project Notebook initialisation | Completed |
| Caption overlap audit | Completed |
| Unified evaluation pipeline | Functionality tested |
| From-scratch model development | In progress |
| Pretrained VLM / fine-tuning experiments | In progress |
| Unified model comparison | Pending |
| Final experimental analysis and report | Pending |

The evaluation pipeline has passed initial functionality tests using reference-based synthetic predictions. Integration testing with actual model outputs remains in progress.

## 9. Project Documentation

- [Project Plan](PROJECT_PLAN.md)
- [Data Pipeline](docs/DATA_PIPELINE.md)
- [Evaluation Pipeline](docs/EVALUATION_PIPELINE.md)
- [Project Notebook](notebooks/Project_Notebook.ipynb)

## 10. References

- Lu, X., Wang, B., Zheng, X., & Li, X. (2017). *Exploring Models and Data for Remote Sensing Image Caption Generation*. IEEE Transactions on Geoscience and Remote Sensing.
- Chen, X., et al. (2015). *Microsoft COCO Captions: Data Collection and Evaluation Server*. arXiv:1504.00325.
- Vedantam, R., Zitnick, C. L., & Parikh, D. (2015). *CIDEr: Consensus-based Image Description Evaluation*. CVPR.

Additional architecture-specific references and experimental details will be documented as model development progresses.
