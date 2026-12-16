---
title: Aerial Image Captioning
sdk: gradio
license: mit
sdk_version: 6.33.1
app_file: app.py
python_version: "3.13"
---

# Compare captions on CPU

Upload one overhead image and select **Compare captions**. Both models see the same image, with the preprocessing and decoding settings used for their test runs. The first request loads both models. Later requests reuse them.

From the project root, in a fresh environment with Python 3.13, run

```bash
python -m pip install -r demo/requirements.txt
python demo/app.py
```

Open the local address printed by Gradio. The app downloads only JSON files and safetensors at the revisions in [app.py](app.py). The scratch implementation comes from the [epoch 24 export](https://huggingface.co/Magicka-AI/rsicd-resnet18-transformer/blob/a6530485b59a34325e573de1d79ecac77f2ca95d/inference.py).

## Offline use and regression check

Set `RSICD_MODEL_DIR` to a directory containing the two complete exports under `rsicd-resnet18-transformer/` and `blip-base-rsicd/`. With this setting the app requires both local models and skips Hub downloads.

```bash
export RSICD_MODEL_DIR=/path/to/models
python demo/check_examples.py
python demo/app.py
```

The check compares six generated captions with the saved test predictions. Try both airports to see why a higher average score can still leave a particular scene mislabelled. The three local examples come from [RSICD](https://github.com/201528014227051/RSICD_optimal).

## License

The [MIT License](https://github.com/Weittgenstein/RemoteSensing-Captioning/blob/main/LICENSE) covers the demo code and the scratch checkpoint. The [BLIP checkpoint](https://huggingface.co/Magicka-AI/blip-base-rsicd#license) uses BSD-3-Clause. Review the [third-party notices](https://github.com/Weittgenstein/RemoteSensing-Captioning/blob/main/THIRD_PARTY_NOTICES.md) before reusing weights or examples.

## Running on Spaces

The standalone Gradio app uses this README, `app.py`, `scratch.py` and `requirements.txt` at the Space root. It works without the example images or training repository. For private models, configure a read-only `HF_TOKEN` as a Space secret and restrict access to the Space. Uploaded images are processed on the machine running Gradio.
