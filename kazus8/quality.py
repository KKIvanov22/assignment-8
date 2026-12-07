import argparse
import hashlib
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from .data import CLASS_GROUP, GROUPS, dataset_archive
from .prepare import write_json

EUROSAT_RGB_MD5 = "f46e308c4d50d4bf32fedad2d3d62f3b"


def inspect_decoded(records, rgb):
    if rgb.shape != (len(records), 64, 64, 3) or rgb.dtype != np.uint8:
        raise ValueError(f"Expected {len(records)} uint8 RGB tiles, received {rgb.shape}, {rgb.dtype}")
    audit = records[["sample_id", "original_class", "group", "split"]].copy()
    audit["rgb_sha256"] = [hashlib.sha256(tile).hexdigest() for tile in rgb]
    audit["solid"] = [bool(np.all(tile == tile[0, 0])) for tile in rgb]
    return audit


def record_findings(root, records, name):
    duplicates = records[records.duplicated("rgb_sha256", keep=False)]
    duplicates.to_csv(root / f"{name}_pixel_duplicates.csv", index=False)
    cross_split = int(duplicates.groupby("rgb_sha256").split.nunique().gt(1).sum())
    cross_label = int(duplicates.groupby("rgb_sha256").group.nunique().gt(1).sum())
    return {
        "tiles": len(records), "solid_rgb_tiles": int(records.solid.sum()),
        "extra_copies": int(records.rgb_sha256.duplicated().sum()),
        "cross_split_duplicate_groups": cross_split, "cross_label_duplicate_groups": cross_label,
    }


def review_development(root):
    archive = dataset_archive(root)
    with archive.open("rb") as stream:
        identity = hashlib.file_digest(stream, "md5").hexdigest()
    if identity != EUROSAT_RGB_MD5:
        raise ValueError("EuroSAT RGB archive does not match the Zenodo release checksum")
    manifest = pd.read_csv(root / "split_manifest.csv")
    if manifest.sample_id.duplicated().any():
        raise ValueError("Sample IDs must be disjoint")
    if not manifest.original_class.map(CLASS_GROUP).equals(manifest.group):
        raise ValueError("A label differs from the assignment group mapping")
    with zipfile.ZipFile(archive) as source:
        encoded = [(info.filename, info.CRC, info.file_size) for info in source.infolist() if not info.is_dir()]
    metadata = pd.DataFrame(encoded, columns=["sample_id", "crc32", "size_bytes"])
    if len(metadata) != len(manifest) or set(metadata.sample_id) != set(manifest.sample_id):
        raise ValueError("Unexpected archive member names")
    candidates = metadata[metadata.duplicated(["crc32", "size_bytes"], keep=False)].merge(
        manifest, on="sample_id", validate="one_to_one"
    )
    candidates.to_csv(root / "encoded_duplicate_candidates.csv", index=False)
    development = manifest[manifest.split != "test"]
    rgb = np.load(root / "development_rgb.npy", mmap_mode="r")
    decoded = inspect_decoded(development, rgb)
    decoded.to_csv(root / "development_image_audit.csv", index=False)
    means = []
    train = development[development.split == "train"]
    totals = np.zeros((len(GROUPS), 3), dtype="uint64")
    for start in range(0, len(train), 256):
        block = rgb[start:min(start + 256, len(train))]
        group = train.group.iloc[start:start + len(block)].to_numpy()
        for code in range(len(GROUPS)):
            totals[code] += block[group == code].sum(axis=(0, 1, 2), dtype="uint64")
    for code, label in enumerate(GROUPS):
        count = int((train.group == code).sum())
        means.append([label, *list(totals[code] / (count * 64 * 64 * 255))])
    plots = root / "plots"
    plots.mkdir(exist_ok=True)
    pd.DataFrame(means, columns=["group", "R", "G", "B"]).to_csv(plots / "training_mean_rgb.csv", index=False)
    result = {
        **record_findings(root, decoded, "development"), "zenodo_archive_md5": identity,
        "encoded_duplicate_candidate_tiles": int(len(candidates)),
        "unique_ids": int(manifest.sample_id.nunique()),
        "test_pixels_reviewed": 0,
    }
    write_json(root / "development_data_quality.json", result)
    print(result, flush=True)


def review_test(root, test, rgb):
    test_rows = inspect_decoded(test, rgb)
    test_rows.to_csv(root / "audit/test_image_audit.csv", index=False)
    development = pd.read_csv(root / "development_image_audit.csv")
    completed = pd.concat([development, test_rows], ignore_index=True)
    findings = record_findings(root / "audit", completed, "all_splits")
    findings["test_tiles_with_development_copy"] = int(test_rows.rgb_sha256.isin(development.rgb_sha256).sum())
    findings["test_solid_rgb_tiles"] = int(test_rows.solid.sum())
    write_json(root / "audit/data_quality.json", findings)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Review EuroSAT quality before decoding the test images")
    parser.add_argument("--root", type=Path, default=Path("artifacts/feature_study"))
    review_development(parser.parse_args().root)
