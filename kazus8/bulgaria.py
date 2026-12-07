import argparse
import io
import math
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw

from .data import sha256

EOX = "https://tiles.maps.eox.at/map"
LAYER = "s2cloudless-2024_3857"
ATTRIBUTION = "Sentinel-2 cloudless - https://s2maps.eu by EOX IT Services GmbH (Contains modified Copernicus Sentinel data 2024)"
LABELS = Path(__file__).resolve().parents[1] / "data" / "bulgaria_labels.csv"


def wms_url(lat, lon):
    radius = 6378137
    latitude = math.radians(lat)
    x = radius * math.radians(lon)
    y = radius * math.asinh(math.tan(latitude))
    half = 320 / math.cos(latitude)  # translate about 640 ground metres to Web Mercator
    bbox = ",".join(f"{p:.3f}" for p in (x - half, y - half, x + half, y + half))
    return EOX + "?" + urllib.parse.urlencode({
        "SERVICE": "WMS", "VERSION": "1.1.1", "REQUEST": "GetMap",
        "LAYERS": LAYER, "STYLES": "", "SRS": "EPSG:3857", "BBOX": bbox,
        "WIDTH": 64, "HEIGHT": 64, "FORMAT": "image/png",
    })


def download_bulgarian(directory):
    directory.mkdir(parents=True, exist_ok=True)
    metadata = pd.read_csv(LABELS)
    metadata["source"] = [wms_url(row.latitude, row.longitude) for row in metadata.itertuples()]
    source_manifest = directory / "source_manifest.csv"
    previous = (
        pd.read_csv(source_manifest).set_index("tile_id").to_dict("index") if source_manifest.exists() else {}
    )

    def download(row):
        path = directory / (row.tile_id + ".png")
        cached = previous.get(row.tile_id, {})
        if (
            not path.exists()
            or cached.get("source") != row.source
            or cached.get("tile_sha256") != sha256(path)
        ):
            request = urllib.request.Request(row.source, headers={"User-Agent": "EuroSAT academic evaluation"})
            with urllib.request.urlopen(request, timeout=30) as response:
                raw = response.read()
            with Image.open(io.BytesIO(raw)) as image:
                if image.size != (64, 64):
                    raise ValueError(f"Unexpected WMS tile size for {row.tile_id}")
                image.verify()
            pending = path.with_suffix(".tmp")
            pending.write_bytes(raw)
            pending.replace(path)
        return sha256(path)

    with ThreadPoolExecutor(max_workers=4) as pool:
        metadata["tile_sha256"] = list(pool.map(download, metadata.itertuples(index=False)))
    metadata["attribution"] = ATTRIBUTION
    metadata.to_csv(source_manifest, index=False)
    grid = Image.new("RGB", (8 * 162, 3 * 170 + 30), "white")
    draw = ImageDraw.Draw(grid)
    for index, row in enumerate(metadata.itertuples()):
        x, y = 162 * (index % 8), 170 * (index // 8)
        with Image.open(directory / (row.tile_id + ".png")) as tile:
            grid.paste(tile.resize((150, 150)), (x, y))
        draw.text((x, y + 151), f"{row.tile_id} {row.label}", fill="black")
    draw.text((4, 514), ATTRIBUTION, fill="black")
    grid.save(directory / "reference_tiles.png")
    return metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Acquire frozen independently labeled Bulgarian imagery")
    parser.add_argument("--root", type=Path, default=Path("artifacts/feature_study/bulgaria"))
    download_bulgarian(parser.parse_args().root)
