"""Download the ULB credit card fraud dataset and verify it is the exact file used in the paper.

Usage (from the project folder):
    pip install kaggle          # needs a Kaggle account and an API token in ~/.kaggle/kaggle.json
    python download_data.py

Without a Kaggle API token: download creditcard.csv from
https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud, save it as data/raw/creditcard.csv,
and run this script to verify it.
"""
import hashlib
import subprocess
import sys
import zipfile
from pathlib import Path

EXPECTED_SHA256 = "76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89"
TARGET = Path("data") / "raw" / "creditcard.csv"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    if not TARGET.exists():
        print("Downloading mlg-ulb/creditcardfraud with the Kaggle API ...")
        subprocess.run(["kaggle", "datasets", "download", "-d", "mlg-ulb/creditcardfraud",
                        "-p", str(TARGET.parent)], check=True)
        with zipfile.ZipFile(TARGET.parent / "creditcardfraud.zip") as z:
            z.extract("creditcard.csv", TARGET.parent)
    digest = sha256(TARGET)
    if digest != EXPECTED_SHA256:
        print(f"SHA-256 mismatch: {digest}\nThis is not the file used in the paper.")
        return 1
    print(f"OK: {TARGET} ({TARGET.stat().st_size:,} bytes), SHA-256 verified.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
