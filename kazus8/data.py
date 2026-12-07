import hashlib
import io
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

URL = "https://zenodo.org/records/7711810/files/EuroSAT_RGB.zip"
GROUPS = {
    "Natural": ("Forest", "HerbaceousVegetation", "Pasture", "River", "SeaLake"),
    "Agricultural": ("AnnualCrop", "PermanentCrop"),
    "Urbanised": ("Highway", "Industrial", "Residential"),
}
CLASS_GROUP = {
    name: index for index, classes in enumerate(GROUPS.values()) for name in classes
}
SEEDS = (42, 7, 123)


def dataset_archive(root):
    root.mkdir(exist_ok=True, parents=True)
    path = root / "EuroSAT_RGB.zip"
    if not path.exists():
        temporary = path.with_suffix(".part")
        urllib.request.urlretrieve(URL, temporary)
        temporary.replace(path)
    return path


def split_manifest(archive):
    with zipfile.ZipFile(archive) as source:
        sample_ids = sorted(
            name for name in source.namelist()
            if name.endswith(".jpg") and Path(name).parent.name in CLASS_GROUP
        )
    if len(sample_ids) != 27000 or len(set(sample_ids)) != len(sample_ids):
        raise ValueError("Expected 27,000 unique EuroSAT RGB sample IDs")
    # Same alphabetical file enumeration and seeded RandomState shuffle as Keras's
    # directory index in the assignment. Always split the frozen sample order.
    np.random.RandomState(SEEDS[0]).shuffle(sample_ids)
    classes = [Path(name).parent.name for name in sample_ids]
    return pd.DataFrame({
        "sample_id": sample_ids,
        "original_class": classes,
        "group": [CLASS_GROUP[name] for name in classes],
        "split": ["train"] * 18900 + ["validation"] * 4050 + ["test"] * 4050,
    })


def read_image(raw):
    with Image.open(io.BytesIO(raw)) as image:
        pixels = np.asarray(image.convert("RGB"))
    if pixels.shape != (64, 64, 3):
        raise ValueError(f"Expected 64×64 RGB, received {pixels.shape}")
    return pixels


def read_split(archive, sample_ids):
    with zipfile.ZipFile(archive) as source:
        return np.stack([read_image(source.read(name)) for name in sample_ids])


def sha256(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()
