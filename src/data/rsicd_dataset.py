import json
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "rsicd"


class RSICDDataset(Dataset):
    """Shared RSICD dataset for both model tracks."""

    def __init__(self, split: str, data_dir=None):
        if split not in {"train", "val", "test"}:
            raise ValueError(f"Invalid split: {split}")

        self.split = split
        self.data_dir = Path(data_dir) if data_dir else DEFAULT_DATA_DIR

        annotation_path = self.data_dir / "dataset_rsicd.json"

        with annotation_path.open(encoding="utf-8") as f:
            metadata = json.load(f)

        self.records = [
            record for record in metadata["images"]
            if record["split"] == split
        ]

        # Resolve paths without assuming the ZIP's folder structure.
        self.image_paths = {}

        for path in self.data_dir.rglob("*"):
            if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg"}:
                if path.name in self.image_paths:
                    raise ValueError(f"Duplicate filename: {path.name}")
                self.image_paths[path.name] = path

        missing = [
            record["filename"]
            for record in self.records
            if record["filename"] not in self.image_paths
        ]

        if missing:
            raise FileNotFoundError(f"Missing images: {missing[:5]}")

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        path = self.image_paths[record["filename"]]

        with Image.open(path) as image:
            image = image.convert("RGB")

        references = [
            sentence["raw"]
            for sentence in record["sentences"]
        ]

        return {
            "image_id": record["imgid"],
            "filename": record["filename"],
            "image": image,
            "references": references,
        }

def collate_raw_batch(samples):
    return {
        "image_ids": [s["image_id"] for s in samples],
        "filenames": [s["filename"] for s in samples],
        "images": [s["image"] for s in samples],
        "references": [s["references"] for s in samples],
    }
