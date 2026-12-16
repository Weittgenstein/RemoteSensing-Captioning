# Third-party notices

The [MIT License](LICENSE) applies to the team’s original code and documentation, including the original parts of the notebook and the Gradio demo. It also covers the team’s rights in the [ResNet18–Transformer checkpoint](https://huggingface.co/Magicka-AI/rsicd-resnet18-transformer), both the original PyTorch file and the safetensors export.

## BLIP-base

We fine-tuned [Salesforce/blip-image-captioning-base](https://huggingface.co/Salesforce/blip-image-captioning-base) on RSICD. The [fine-tuned checkpoint](https://huggingface.co/Magicka-AI/blip-base-rsicd) and its [GitHub release](https://github.com/Weittgenstein/RemoteSensing-Captioning/releases/tag/trackb-blip-final-v1.0) use BSD-3-Clause. When redistributing the model, include both the [team’s licence](https://huggingface.co/Magicka-AI/blip-base-rsicd/blob/main/LICENSE) and the [Salesforce notice](https://huggingface.co/Magicka-AI/blip-base-rsicd/blob/main/NOTICE.txt), including the conditions and disclaimer. The original ZIP and the accompanying notices are separate downloads.

Salesforce lists BSD-3-Clause in the model metadata and describes the release as being for research purposes only under [Ethical Considerations](https://huggingface.co/Salesforce/blip-image-captioning-base#ethical-considerations). Clarify the upstream terms with Salesforce before relying on commercial reuse. The [upstream BLIP licence](https://github.com/salesforce/BLIP/blob/main/LICENSE.txt) also restricts use of Salesforce’s and contributors’ names for endorsement.

## RSICD images and annotations

The [RSICD authors](https://github.com/201528014227051/RSICD_optimal) identify Google Earth, Baidu Map, MapABC and Tianditu as image sources. The examples in [docs/examples](docs/examples/), the notebook and the demo use RSICD imagery. The team grants no rights to the source images, annotations or excerpts reproduced in this project. Check the relevant terms and obtain any necessary permissions before reusing them.

See [Lu et al., Exploring Models and Data for Remote Sensing Image Caption Generation](https://doi.org/10.1109/TGRS.2017.2776321).

## Reference figures and external software

The following figures retain their original rights and are excluded from the project licence wherever they appear, including the executed notebook.

| File | Source cited in the notebook |
|---|---|
| [BLIP architecture](notebooks/figures/blip_architecture_reference.png) | [GeeksforGeeks, Understanding BLIP](https://www.geeksforgeeks.org/artificial-intelligence/understanding-blip-a-huggingface-model/) |
| [GIT architecture](notebooks/figures/git_architecture_reference.png) | [Microsoft GIT model card](https://huggingface.co/microsoft/git-base) |

External packages and checkpoints retain their own terms. These include the [GIT baseline](https://huggingface.co/microsoft/git-base-coco), [PyTorch](https://github.com/pytorch/pytorch), [torchvision](https://github.com/pytorch/vision), [Transformers](https://github.com/huggingface/transformers), [PEFT](https://github.com/huggingface/peft), [Gradio](https://github.com/gradio-app/gradio) and [COCO caption evaluation tools](https://github.com/salaniz/pycocoevalcap).
