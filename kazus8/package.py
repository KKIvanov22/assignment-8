import argparse
import zipfile
from pathlib import Path

FILES = ("model.keras", "browser_parity.json", "export_parity.json")


def package(root):
    bundle = root / "export"
    destination = root / "landscape_human_impact_map.zip"
    members = [bundle / name for name in FILES]
    members.extend(sorted(path for path in (bundle / "web").rglob("*") if path.is_file()))
    members.extend(sorted(path for path in (bundle / "saved_model").rglob("*") if path.is_file()))
    pending = destination.with_suffix(".tmp")
    with zipfile.ZipFile(pending, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in members:
            archive.write(path, path.relative_to(bundle).as_posix())
    with zipfile.ZipFile(pending) as archive:
        if archive.testzip() is not None:
            raise OSError("Corrupt export")
        names = archive.namelist()
        required = {"model.keras", "saved_model/saved_model.pb", "web/model.json", "web/preprocessing.json", "web/preprocessing.mjs"}
        if not required.issubset(names) or not any(name.endswith(".bin") for name in names):
            raise OSError("Incomplete export archive")
    pending.replace(destination)
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Package the verified Keras, SavedModel and browser artifacts")
    parser.add_argument("--root", type=Path, default=Path("artifacts/feature_study"))
    print(package(parser.parse_args().root))
