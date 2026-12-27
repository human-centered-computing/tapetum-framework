"""Reads images prepared by Dataset Manager without modifying the source files."""

from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def image_paths(folder):
    """Finds images in a directory by their exact filenames."""
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"Image directory not found: {folder}")

    images = {
        path.name: path
        for path in folder.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    }
    if not images:
        raise ValueError(f"No images found: {folder}")
    return images


def read_rgb(path):
    """Converts an RGB image to a C x H x W tensor in the [0, 1] range."""
    with Image.open(path) as image:
        rgb = image.convert("RGB")
        width, height = rgb.size
        pixels = torch.frombuffer(bytearray(rgb.tobytes()), dtype=torch.uint8)
        return pixels.reshape(height, width, 3).permute(2, 0, 1).float() / 255.0


class RetinexDataset(Dataset):
    """Loads paired training/test images and unpaired test images."""

    def __init__(self, root, split="Train", paired=True):
        if split not in ("Train", "Test"):
            raise ValueError("split must be Train or Test.")
        if split == "Train" and not paired:
            raise ValueError("Paired training requires Normal images.")

        self.root = Path(root)
        self.split = split
        self.paired = paired

        # Dataset Manager has already standardized the filenames.
        self.low = image_paths(self.root / split / "Low")
        self.normal = None
        if paired:
            self.normal = image_paths(self.root / split / "Normal")
            missing = sorted(self.low.keys() - self.normal.keys())
            extra = sorted(self.normal.keys() - self.low.keys())
            if missing or extra:
                raise ValueError(
                    f"Pairing error: missing Normal={missing[:5]}, "
                    f"missing Low={extra[:5]}"
                )

        self.names = sorted(self.low)

    def check(self, verify_images=False):
        """Checks image counts and optionally verifies file integrity before training."""
        if verify_images:
            for name in self.names:
                with Image.open(self.low[name]) as image:
                    low_size = image.size
                    image.verify()
                if self.paired:
                    with Image.open(self.normal[name]) as image:
                        if image.size != low_size:
                            raise ValueError(f"Image dimensions differ: {name}")
                        image.verify()

        return {
            "split": self.split,
            "paired": self.paired,
            "image_count": len(self),
            "pair_count": len(self) if self.paired else 0,
            "images_verified": verify_images,
        }

    def __len__(self):
        return len(self.names)

    def __getitem__(self, index):
        name = self.names[index]
        low = read_rgb(self.low[name])
        sample = {"name": name, "low": low}

        if self.paired:
            normal = read_rgb(self.normal[name])
            if low.shape != normal.shape:
                raise ValueError(f"Image dimensions differ: {name}")
            sample["normal"] = normal

        return sample
