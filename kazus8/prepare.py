import argparse
import json
from pathlib import Path

from .cache import build_cache
from .data import dataset_archive, split_manifest


def prepare(root):
    archive = dataset_archive(root)
    manifest = split_manifest(archive)
    manifest.to_csv(root / "split_manifest.csv", index=False)
    return archive, manifest, build_cache(archive, manifest, root)


def write_json(path, value):
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    pending.replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build the frozen EuroSAT development cache")
    parser.add_argument("--root", type=Path, default=Path("artifacts/feature_study"))
    prepare(parser.parse_args().root)
