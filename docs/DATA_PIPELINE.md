# RSICD data and environment

[Overview](../README.md) · [Scoring](EVALUATION_PIPELINE.md) · [Scratch models](SCRATCH.md) · [Pretrained models](FINETUNING.md)

Choose the smallest setup for what you want to do. All shell commands in these guides run from the repository root.

| Task | Local files | Runtime |
|---|---|---|
| Read the [executed notebook](../notebooks/Project_Notebook_Final.ipynb) | Saved notebook only | Notebook viewer |
| Audit caption overlap | Annotation JSON | Python standard library |
| [Rescore saved predictions](EVALUATION_PIPELINE.md) | Annotation JSON and tracked prediction files | Python, pycocoevalcap and Java |
| Regenerate the notebook figures | JSON, extracted images, repository including results and figures | Python with the analysis dependencies below |
| Train or generate new captions | Same dataset, plus model weights for pretrained runs | PyTorch, scoring tools and preferably a CUDA GPU |

## Set up the data

Download the annotations and image archive from the [RSICD authors](https://github.com/201528014227051/RSICD_optimal). Keep the original filenames and split assignments. Extract the JPEGs once under `data/rsicd/`.

```text
data/rsicd/
├── dataset_rsicd.json
└── RSICD_images/
    ├── 00001.jpg
    ├── airport_348.jpg
    └── ...
```

The loader searches subdirectories by filename. Duplicate basenames raise an error, and a ZIP alone is insufficient. The evaluator resolves the annotation file relative to the repository even if a training command accepts a custom data path.

## Run the notebook

For a new Linux or WSL environment, start with Python 3.11 or newer. The [requirements](../requirements.txt) cover both training tracks. They list dependencies across the different training environments, without pinning a particular CUDA build.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m src.data.inspect_dataset
python -m jupyter lab notebooks/Project_Notebook_Final.ipynb
```

For analysis alone, the Python packages `torch numpy Pillow pandas matplotlib Jinja2 jupyterlab ipykernel` suffice. Select the kernel from the same environment. Run all cells with `RUN_GIT_ZERO_SHOT`, `RETRAIN_PARTIAL` and `RUN_CHALLENGES` left at `False`. This regenerates the analysis from saved records without training, downloading weights or invoking Java. Optional experiment cells may write under `results/`. Use the CLI guides for separate runs under `runs/`.

The [integrity check](../src/data/inspect_dataset.py) decodes every image and reports missing or unexpected files. Expect 10,921 RGB images at 224 × 224 pixels and 54,605 captions. The official training, validation and test splits contain 8,734, 1,094 and 1,093 images respectively.

## Load one batch

```python
from torch.utils.data import DataLoader
from src.data.rsicd_dataset import RSICDDataset, collate_raw_batch

dataset = RSICDDataset("train")
loader = DataLoader(dataset, batch_size=4, shuffle=True, collate_fn=collate_raw_batch)
batch = next(iter(loader))
print(batch["image_ids"][0], batch["filenames"][0])
print(batch["images"][0].size, batch["references"][0])
```

[RSICDDataset](../src/data/rsicd_dataset.py) returns a PIL RGB image, its original `imgid`, the filename and five raw captions. The scratch pipeline scales pixels to [0, 1] and builds a word vocabulary from training captions only. BLIP uses its own processor and tokenizer.

There are five annotation slots per image, but 4,853 images have only one distinct caption and just 724 have five. Full BLIP fine-tuning samples from cleaned, deduplicated training captions. Scoring preserves all five references, including repeated sentences. See the [overlap audit](EVALUATION_PIPELINE.md) for how repeated text affects interpretation.
