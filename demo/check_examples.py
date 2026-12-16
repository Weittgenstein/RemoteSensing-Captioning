"""Reproduce the six saved test predictions using the demo's inference path."""

import json

from PIL import Image

from app import EXAMPLES, SCENES, compare


def main():
    results = EXAMPLES.parents[1] / "results"
    predictions = [
        json.loads((results / run / "test_predictions.json").read_text())
        for run in ("v2_d4_final", "blip_base_full_valloss")
    ]
    for key, filename in SCENES.items():
        with Image.open(EXAMPLES / filename) as image:
            actual = compare(image)
        expected = tuple(row[key] for row in predictions)
        if actual != expected:
            raise AssertionError(f"{filename}: expected {expected}, got {actual}")
        print(f"{filename} matches both saved captions")


if __name__ == "__main__":
    main()
