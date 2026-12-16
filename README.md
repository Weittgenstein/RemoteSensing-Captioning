# Remote Sensing Image Captioning

[![Hugging Face Collection](https://img.shields.io/badge/Hugging%20Face-Model%20collection-FFD21E)](https://huggingface.co/collections/Magicka-AI/remote-sensing-image-captioning) · [Compare captions locally](demo/) · [Executed notebook](notebooks/Project_Notebook_Final.ipynb) · [Experiment records](results/README.md) · [Reproduce the scores](docs/EVALUATION_PIPELINE.md) · [Training from scratch](docs/SCRATCH.md) · [Fine-tuning](docs/FINETUNING.md)

How well can a model trained on 8,734 aerial images describe an unfamiliar scene? We built a ResNet18–Transformer from scratch and fine-tuned BLIP-base on the same RSICD training split. On **1,093 held-out images**, fine-tuned BLIP scored **0.9893 CIDEr** against **0.7438** for the scratch model, a **33.0%** relative gain.

**Python · PyTorch · torchvision · Hugging Face Transformers · PEFT**

## Example captions

| | Airport · 276 | Port · 6964 | Airport · 277 |
|---|---|---|---|
| RSICD test image | ![Aircraft at terminal gates](docs/examples/airport_348.jpg) | ![Boats at a marina](docs/examples/port_373.jpg) | ![Aircraft and paved strips beside grass](docs/examples/airport_349.jpg) |
| **BLIP zero-shot** | an aerial view of a large airport | a body of water | an aerial view of a runway at an airport |
| **From scratch** | some buildings and green trees are in an industrial area . | many boats are in a port near a wharf . | a baseball field is near some green trees and a road . |
| **BLIP fine-tuned** | many planes are parked in an airport | many boats are in a port | several buildings are near a piece of green meadow |

These are verbatim predictions for three [RSICD](https://github.com/201528014227051/RSICD_optimal) image IDs. Both trained models pick out boats in the marina where zero-shot BLIP sees only water. On the right, only zero-shot BLIP recognises the airport.

## Test results

We fixed checkpoints and decoding settings on validation, then scored one caption per test image against all five references. Each row links to its saved scores.

| Model | BLEU-1 | BLEU-2 | BLEU-3 | BLEU-4 | METEOR | ROUGE-L | CIDEr |
|---|---:|---:|---:|---:|---:|---:|---:|
| [BLIP zero-shot](results/blip_zeroshot/test_metrics.json) | 0.3323 | 0.1471 | 0.0668 | 0.0288 | 0.0906 | 0.2159 | 0.1367 |
| [ResNet18–Transformer](results/v2_d4_final/test_metrics.json) | 0.6250 | 0.4551 | 0.3537 | 0.2852 | 0.2507 | 0.4680 | 0.7438 |
| [BLIP fine-tuned](results/blip_base_full_valloss/test_metrics.json) | **0.6910** | **0.5243** | **0.4184** | **0.3437** | **0.2907** | **0.5200** | **0.9893** |

Fine-tuned BLIP led on all seven metrics. The two trained systems also differ in size (224M vs 14.41M parameters), architecture and decoding (beam width 3 vs greedy). The comparison measures the combined effect of those choices and pretraining.

## Try the models

| Hugging Face checkpoint | Training | Decoding | Run separately |
|---|---|---|---|
| [ResNet18–Transformer](https://huggingface.co/Magicka-AI/rsicd-resnet18-transformer) | From scratch, epoch 24 | Greedy | [PyTorch script](https://huggingface.co/Magicka-AI/rsicd-resnet18-transformer#run-on-one-image) |
| [BLIP-base](https://huggingface.co/Magicka-AI/blip-base-rsicd) | Full fine-tuning, epoch 3 | Beam width 3 | [Transformers example](https://huggingface.co/Magicka-AI/blip-base-rsicd#generate-a-caption) |

To compare both captions on your own image, run the [Gradio demo](demo/) on CPU in a fresh Python 3.13 environment.

```bash
python -m pip install -r demo/requirements.txt
python demo/app.py
```

Select an example or upload an aerial image, then choose **Compare captions**. The app downloads both pinned checkpoints on first use. [Local exports](demo/#offline-use-and-regression-check) also work offline.

## What changed our model choices

- **Caption overlap.** Of 1,094 validation images, 598 share at least one reference with training. On the remaining 496, fine-tuned BLIP scored 1.9592 CIDEr, down from 3.0105 on full validation. We kept the original splits and [measured both groups](docs/EVALUATION_PIPELINE.md).
- **Checkpoint selection.** The scratch model had its lowest validation loss at epoch 8. Selecting epoch 24 by full validation CIDEr raised CIDEr on the 496-image subset from 0.7247 to 1.2597. [Widening the beam](results/v2_checkpoint_selection/selected_bootstrap.json) added only 0.0112 there, so we kept greedy decoding.
- **Orientation.** We tested eight views of 879 validation images. Training with rotations and reflections raised the scratch model's scene stability from 79.1% to 91.0%. [This measure includes consistent errors](docs/SCRATCH.md).

## Explore the project

The [notebook](notebooks/Project_Notebook_Final.ipynb) contains saved figures, ablations and predictions. Open it without running the cells, or inspect the [three prediction files](results/README.md) directly. You can view both without downloading weights or data.

To rescore the test captions, run these commands from the repository root with Python and a Java runtime on your path. Place the [RSICD annotation file](docs/DATA_PIPELINE.md) at `data/rsicd/dataset_rsicd.json`. This step needs neither a GPU nor the image archive.

```bash
python -m pip install pycocoevalcap==1.2
python -m src.evaluation.overlap_audit
python -m src.evaluation.evaluate --split test \
  --predictions results/blip_base_full_valloss/test_predictions.json
```

| Goal | Where to start |
|---|---|
| Run the full notebook locally | [Environment and data setup](docs/DATA_PIPELINE.md) |
| Check the metrics or score new captions | [Evaluation guide](docs/EVALUATION_PIPELINE.md) · [Python code](src/evaluation/) |
| Train a CNN or ResNet18 captioner and caption a single image | [Scratch experiments](docs/SCRATCH.md) · [PyTorch implementation](src/scratch/) |
| Compare zero-shot GIT and BLIP, LoRA, decoder-only and full fine-tuning | [Transfer experiments](docs/FINETUNING.md) · [Hugging Face training code](src/finetuning/) |

## Team and citation

Team Magicka · UNSW Sydney · COMP9444 Neural Networks and Deep Learning

Linwei Song, Lang Cen, Ivan Lun Hui Chen, Jingdong Zhang and Qingyu Zhu.

Linwei led the team, coordinated the experimental design and code reviews, and integrated the final notebook and model releases. The team built the shared data and evaluation pipelines, trained the two model families and analysed checkpoint selection, orientation robustness and decoding.

Cite the project using [CITATION.cff](CITATION.cff) or the following BibTeX entry.

```bibtex
@software{magicka2026rsicd,
  author = {Song, Linwei and Cen, Lang and Chen, Ivan Lun Hui and Zhang, Jingdong and Zhu, Qingyu},
  title = {Remote Sensing Image Captioning on {RSICD}},
  year = {2026},
  url = {https://github.com/Weittgenstein/RemoteSensing-Captioning}
}
```

### Sources

The images above come from [RSICD, Lu et al.](https://doi.org/10.1109/TGRS.2017.2776321). We used the released [BLIP](https://proceedings.mlr.press/v162/li22n.html) and [GIT](https://arxiv.org/abs/2205.14100) checkpoints and the [COCO caption evaluation](https://arxiv.org/abs/1504.00325) metrics.

## License

The [MIT License](LICENSE) covers our original code, documentation, Gradio demo and ResNet18–Transformer weights. Our [fine-tuned BLIP checkpoint](https://huggingface.co/Magicka-AI/blip-base-rsicd) uses BSD-3-Clause. Keep the [Salesforce notice](https://huggingface.co/Magicka-AI/blip-base-rsicd/blob/main/NOTICE.txt) with the BLIP release.

See [third-party notices](THIRD_PARTY_NOTICES.md) for Salesforce’s research-use statement and the separate terms that apply to RSICD images, annotations and externally sourced figures.
