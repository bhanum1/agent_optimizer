"""Fetch and verify the four public AiZynthFinder assets used in the coverage trial."""

import argparse
import hashlib
import os
import tempfile
from pathlib import Path

import requests


FILES = {
    "uspto_model.onnx": (
        "https://zenodo.org/records/7797465/files/uspto_model.onnx?download=1",
        "b466a436b6a8eceaba8c14ef5e2a88c8",
    ),
    "uspto_filter_model.onnx": (
        "https://zenodo.org/records/7797465/files/uspto_filter_model.onnx?download=1",
        "ab0df54b62a0aeceecd68051f8dc3f2e",
    ),
    "uspto_templates.csv.gz": (
        "https://zenodo.org/records/7341155/files/uspto_unique_templates.csv.gz?download=1",
        "e8fb29d4dcd54073658000e212b7845a",
    ),
    "zinc_stock.hdf5": (
        "https://ndownloader.figshare.com/files/23086469",
        "00de71724ec1d4a8463c1b0d8a5d0941",
    ),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    folder = parser.parse_args().directory
    folder.mkdir(exist_ok=True, parents=True)
    for name, (url, expected) in FILES.items():
        path = folder / name
        if path.exists():
            with path.open("rb") as src:
                if hashlib.file_digest(src, "md5").hexdigest() == expected:
                    continue
            raise ValueError(f"Checksum mismatch for existing {path}")
        with tempfile.NamedTemporaryFile(dir=folder, delete=False) as tmp:
            temporary = Path(tmp.name)
            try:
                checksum = hashlib.md5()
                with requests.get(url, stream=True, timeout=(15, 90)) as response:
                    response.raise_for_status()
                    for block in response.iter_content(1 << 20):
                        checksum.update(block)
                        tmp.write(block)
                if checksum.hexdigest() != expected:
                    raise ValueError(f"Checksum mismatch for {name}")
                tmp.flush()
                os.replace(temporary, path)
            finally:
                temporary.unlink(missing_ok=True)
        print(f"Verified {name}", flush=True)


if __name__ == "__main__":
    main()
