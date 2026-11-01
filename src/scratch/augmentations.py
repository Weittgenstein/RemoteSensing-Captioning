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
    if mode not in MODES:
        raise ValueError(f"Unknown augmentation mode: {mode}")

    op = random.choice(MODES[mode])

    return image if op is None else image.transpose(op)


def orientation_views(images, mode="d4"):
    """Return a list of transformed copies of a [B, C, H, W] tensor batch.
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
