"""Orientation augmentations for remote sensing images.

Remote sensing images are captured from a top-down ("God's eye") view and
have no canonical orientation. The RSICD annotation guidelines also forbid
direction words (north/south, up/down, left/right), so rotating or flipping
an image does not change whether its reference captions are correct.

This makes the 8 symmetries of a square (the dihedral group D4: four 90°
rotations, each with or without a mirror flip) label-preserving
augmentations for this task. This is not generally true for natural images
(an upside-down street scene is unrealistic).

Two interfaces are provided:
- random_orientation(): random transform of a PIL image (training).
- orientation_views(): all views of a tensor batch (test-time augmentation).
"""

import random

import torch
from PIL import Image


# PIL transpose operations for each augmentation mode.
_T = Image.Transpose

MODES = {
    "none": [None],
    # Horizontal and vertical flips only.
    "flip": [None, _T.FLIP_LEFT_RIGHT, _T.FLIP_TOP_BOTTOM],
    # Four 90-degree rotations.
    "rot90": [None, _T.ROTATE_90, _T.ROTATE_180, _T.ROTATE_270],
    # Full dihedral group D4: 4 rotations x {no flip, flip}.
    "d4": [
        None,
        _T.ROTATE_90,
        _T.ROTATE_180,
        _T.ROTATE_270,
        _T.FLIP_LEFT_RIGHT,
        _T.FLIP_TOP_BOTTOM,
        _T.TRANSPOSE,     # mirror across the main diagonal
        _T.TRANSVERSE,    # mirror across the anti-diagonal
    ],
}


def random_orientation(image, mode="d4"):
    """Apply one uniformly sampled orientation transform to a PIL image.

    Uses Python's `random` module so that the training script's seeding
    and checkpoint RNG-state restoration also cover augmentation.
    """
    if mode not in MODES:
        raise ValueError(f"Unknown augmentation mode: {mode}")

    op = random.choice(MODES[mode])

    return image if op is None else image.transpose(op)


def orientation_views(images, mode="d4"):
    """Return a list of transformed copies of a [B, C, H, W] tensor batch.

    Used for test-time augmentation (TTA). The first view is always the
    original image.
    """
    if mode == "none":
        return [images]

    rotations = [
        torch.rot90(images, k, dims=(2, 3))
        for k in range(4)
    ]

    if mode == "rot90":
        return rotations

    if mode == "flip":
        return [
            images,
            torch.flip(images, dims=(3,)),
            torch.flip(images, dims=(2,)),
        ]

    if mode == "d4":
        flipped = [torch.flip(view, dims=(3,)) for view in rotations]
        return rotations + flipped

    raise ValueError(f"Unknown augmentation mode: {mode}")
