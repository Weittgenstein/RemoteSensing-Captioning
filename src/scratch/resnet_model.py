import torch
import torch.nn as nn
from torchvision.models import resnet18

from src.scratch.baseline_model import ScratchBaseline


RESNET18_CHANNELS = 512

# A 224 x 224 -> 7 x 7.
RESNET18_GRID = 7


class ScratchResNet18(ScratchBaseline):
    """Randomly initialised ResNet18 encoder + v1 Transformer decoder."""

    def __init__(
        self,
        vocab_size,
        d_model=256,
        max_len=40,
    ):
        # Builds the v1 decoder
        super().__init__(
            vocab_size=vocab_size,
            d_model=d_model,
            max_len=max_len,
        )

        backbone = resnet18(weights=None)

        self.encoder = nn.Sequential(
            backbone.conv1,
            backbone.bn1,
            backbone.relu,
            backbone.maxpool,
            backbone.layer1,
            backbone.layer2,
            backbone.layer3,
            backbone.layer4,
        )

        # Map each 512-dimensional grid
        self.visual_proj = nn.Linear(RESNET18_CHANNELS, d_model)

        num_tokens = RESNET18_GRID * RESNET18_GRID
        self.visual_pos = nn.Parameter(
            torch.randn(1, num_tokens, d_model) * 0.02
        )

    def encode_images(self, images):
        features = self.encoder(images)

        if features.shape[-2:] != (RESNET18_GRID, RESNET18_GRID):
            raise ValueError(
                "Expected a 7 x 7 feature map from 224 x 224 images, "
                f"got {tuple(features.shape[-2:])}"
            )

        # [B, 512, 7, 7] -> [B, 49, 512] -> [B, 49, d_model]
        tokens = features.flatten(2).transpose(1, 2)

        return self.visual_proj(tokens) + self.visual_pos


# ---------------------------------------------------------
# Model registry
# ---------------------------------------------------------

ARCHITECTURES = {
    "v1_cnn": ScratchBaseline,
    "v2_resnet18": ScratchResNet18,
}


def build_model(model_config):
    """Rebuild a model from a checkpoint's model_config.

    Checkpoints without an "architecture" key were produced by
    train_baseline.py and are therefore Baseline v1.
    """
    name = model_config.get("architecture", "v1_cnn")

    if name not in ARCHITECTURES:
        raise ValueError(f"Unknown architecture: {name}")

    return ARCHITECTURES[name](
        vocab_size=model_config["vocab_size"],
        d_model=model_config["d_model"],
        max_len=model_config["max_len"],
    )
