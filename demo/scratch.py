"""CPU inference for Magicka's RSICD ResNet18–Transformer, epoch 24."""

import json
from pathlib import Path

import torch
from PIL import Image
from safetensors.torch import load_file
from torch import nn
from torchvision.models import resnet18
from torchvision.transforms.functional import to_tensor


class Captioner(nn.Module):
    def __init__(self, vocab_size, d_model, max_len, architecture):
        super().__init__()
        if architecture != "v2_resnet18":
            raise ValueError(f"Unsupported architecture: {architecture}")
        self.max_len = max_len
        self.encoder = nn.Sequential(*list(resnet18(weights=None).children())[:-2])
        self.visual_proj = nn.Linear(512, d_model)
        self.visual_pos = nn.Parameter(torch.zeros(1, 49, d_model))
        self.token_embedding = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.text_pos = nn.Embedding(max_len, d_model)
        layer = nn.TransformerDecoderLayer(
            d_model, nhead=4, dim_feedforward=1024, activation="gelu",
            batch_first=True, norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(layer, num_layers=2)
        self.norm = nn.LayerNorm(d_model)
        self.output = nn.Linear(d_model, vocab_size)

    @torch.inference_mode()
    def caption(self, image, vocab):
        pixels = to_tensor(image.convert("RGB").resize((224, 224))).unsqueeze(0)
        features = self.encoder(pixels).flatten(2).transpose(1, 2)
        memory = self.visual_proj(features) + self.visual_pos
        ids = [1]  # BOS
        for _ in range(self.max_len - 1):
            n = len(ids)
            tokens = torch.tensor([ids], dtype=torch.long)
            embeddings = self.token_embedding(tokens) + self.text_pos(torch.arange(n))
            hidden = self.decoder(
                embeddings, memory,
                tgt_mask=torch.ones(n, n, dtype=torch.bool).triu(1),
                tgt_key_padding_mask=tokens.eq(0),
            )
            word = self.output(self.norm(hidden))[:, -1].argmax(-1).item()
            if word == 2:  # EOS
                break
            ids.append(word)
        return " ".join(vocab[i] for i in ids if i not in (0, 1))


def load_model(directory):
    root = Path(directory)
    config = json.loads((root / "config.json").read_text(encoding="utf-8"))
    vocab = json.loads((root / "vocab.json").read_text(encoding="utf-8"))
    if len(vocab) != config["vocab_size"] or vocab[:4] != ["<pad>", "<bos>", "<eos>", "<unk>"]:
        raise ValueError("Vocabulary does not match the checkpoint")
    model = Captioner(**config)
    model.load_state_dict(load_file(root / "model.safetensors"))
    return model.eval(), vocab
