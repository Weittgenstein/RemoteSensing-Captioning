"""Compare both RSICD checkpoints on CPU, from local exports or pinned Hub snapshots."""

import os
from functools import lru_cache
from pathlib import Path

import gradio as gr
import torch
from huggingface_hub import snapshot_download
from PIL import Image
from transformers import BlipForConditionalGeneration, BlipProcessor

from scratch import load_model

REVISIONS = {
    "rsicd-resnet18-transformer": "a6530485b59a34325e573de1d79ecac77f2ca95d",
    "blip-base-rsicd": "443eddcc1635b193de13255508dfef2981b48136",
}
EXAMPLES = Path(__file__).resolve().parents[1] / "docs" / "examples"
SCENES = {"276": "airport_348.jpg", "6964": "port_373.jpg", "277": "airport_349.jpg"}


def model_dir(name):
    root = os.getenv("RSICD_MODEL_DIR")
    if root:
        path = Path(root).expanduser().resolve() / name
        if not (path / "model.safetensors").is_file():
            raise FileNotFoundError(f"Missing local weights for {name}")
        return path
    return snapshot_download(
        f"Magicka-AI/{name}", revision=REVISIONS[name],
        allow_patterns=["*.json", "model.safetensors"],
    )


@lru_cache(maxsize=1)
def load_models():
    scratch, vocab = load_model(model_dir("rsicd-resnet18-transformer"))
    directory = model_dir("blip-base-rsicd")
    processor = BlipProcessor.from_pretrained(directory, local_files_only=True)
    blip = BlipForConditionalGeneration.from_pretrained(
        directory, local_files_only=True, use_safetensors=True,
    ).eval()
    return scratch, vocab, processor, blip


@torch.inference_mode()
def compare(image: Image.Image):
    if image is None:
        raise gr.Error("Choose an aerial image first.")
    try:
        scratch, vocab, processor, blip = load_models()
    except OSError as exc:
        raise gr.Error("Check access to both models or set RSICD_MODEL_DIR to the local exports.") from exc
    image = image.convert("RGB")
    baseline = scratch.caption(image, vocab)
    inputs = processor(images=image, return_tensors="pt")
    ids = blip.generate(
        **inputs, num_beams=3, min_length=5, max_length=30,
        repetition_penalty=1.2, do_sample=False,
    )
    caption = processor.decode(ids[0], skip_special_tokens=True).lower().strip().rstrip(" .")
    return baseline, caption


def build_demo():
    with gr.Blocks(title="Aerial image captioning", analytics_enabled=False) as demo:
        gr.Markdown(
            "# Aerial image captioning\n"
            "Compare two models trained on the same 8,734 RSICD images. "
            "The first comparison loads both checkpoints."
        )
        with gr.Row():
            with gr.Column():
                image = gr.Image(label="Aerial image", sources=["upload"], type="pil",
                                 format="png", height=320)
                if all((EXAMPLES / file).is_file() for file in SCENES.values()):
                    gr.Examples(
                        examples=[str(EXAMPLES / file) for file in SCENES.values()],
                        inputs=image, cache_examples=False, label="RSICD · Airport, marina, airport",
                    )
                run = gr.Button("Compare captions", variant="primary")
            with gr.Column():
                gr.Markdown("### ResNet18–Transformer\nFrom scratch · 14.41M parameters · Greedy")
                a = gr.Textbox(label="Scratch caption", interactive=False, lines=2)
                gr.Markdown("### BLIP-base\nFully fine-tuned · 224M parameters · Beam width 3")
                b = gr.Textbox(label="BLIP caption", interactive=False, lines=2)
                gr.Markdown(
                    "Both models can mistake a scene or invent objects. "
                    "Check counts and spatial relationships against the image."
                )
        image.change(lambda: ("", ""), outputs=[a, b], queue=False, api_visibility="private")
        run.click(compare, image, [a, b], concurrency_limit=1, api_name="compare")
        gr.Markdown(
            "[Model collection](https://huggingface.co/collections/Magicka-AI/remote-sensing-image-captioning)"
            " · [Test results and examples](https://github.com/Weittgenstein/RemoteSensing-Captioning#test-results)"
            " · [RSICD](https://github.com/201528014227051/RSICD_optimal)"
        )
    return demo


if __name__ == "__main__":
    torch.set_num_threads(min(4, torch.get_num_threads()))
    build_demo().queue(max_size=8).launch(
        share=False, max_file_size="10mb", theme=gr.themes.Soft(primary_hue="teal"),
    )
