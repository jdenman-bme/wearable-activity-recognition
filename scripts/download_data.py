"""Download the UCI HAR dataset, check it against a known hash and unpack it."""

from __future__ import annotations

import hashlib
import io
import shutil
import sys
import urllib.request
import zipfile

from wearable_har.config import DATASET_DIR, RAW_DIR
from wearable_har.data_loader import dataset_available

URL = (
    "https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip"
)
# SHA-256 of the inner "UCI HAR Dataset.zip", recorded on 2026-12-24.
SHA256 = "2045e435c955214b38145fb5fa00776c72814f01b203fec405152dac7d5bfeb0"


def main() -> None:
    if dataset_available():
        print(f"Dataset already present in {DATASET_DIR}")
        return
    print(f"Downloading about 58 MB from {URL}")
    with urllib.request.urlopen(URL, timeout=120) as response:
        outer = zipfile.ZipFile(io.BytesIO(response.read()))
    inner_bytes = outer.read("UCI HAR Dataset.zip")
    if hashlib.sha256(inner_bytes).hexdigest() != SHA256:
        sys.exit("Checksum mismatch: the download is damaged or the dataset has changed.")
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(inner_bytes)) as inner:
        # The archive also holds macOS metadata files, which are skipped.
        members = [n for n in inner.namelist() if n.startswith("UCI HAR Dataset/")]
        try:
            inner.extractall(RAW_DIR, members)
        except BaseException:
            shutil.rmtree(DATASET_DIR, ignore_errors=True)  # never leave a partial copy
            raise
    print(f"Unpacked to {DATASET_DIR}")


if __name__ == "__main__":
    main()
