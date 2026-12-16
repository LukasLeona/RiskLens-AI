"""Fetch and verify the exact Kaggle archive used for the benchmark."""

import argparse
import hashlib
import urllib.request
from pathlib import Path
from tempfile import TemporaryDirectory

URL = "https://api.kaggle.com/v1/datasets/download/rakeshnereduapalli/home-credit-default-risk"
KEY = "SK_ID_CURR"
# Independent of reports/source.json, which the feature build regenerates.
EXPECTED_SHA256 = "2486e08b6675d604496d99caed7c3d98b8aa4769386dea1c5cfc0a65b893cb12"


def _verify(digest: str) -> str:
    if digest != EXPECTED_SHA256:
        raise ValueError(
            f"Home Credit SHA-256 mismatch. Expected {EXPECTED_SHA256}, got {digest}. "
            "Check the archive for corruption or a change in Kaggle edition."
        )
    return digest


def fetch(path: Path = Path("home.zip")) -> str:
    """Verify cached bytes or atomically publish a verified download."""
    path = Path(path)
    if path.exists():
        with path.open("rb") as archive:
            return _verify(hashlib.file_digest(archive, "sha256").hexdigest())

    path.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    with TemporaryDirectory(dir=path.parent, suffix=".part") as staging:
        staged = Path(staging) / "archive.zip"
        with (
            staged.open("wb") as tmp,
            urllib.request.urlopen(URL, timeout=120) as response,
        ):
            while chunk := response.read(1024 * 1024):
                digest.update(chunk)
                tmp.write(chunk)
        verified = _verify(digest.hexdigest())
        staged.replace(path)
        return verified


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", nargs="?", type=Path, default=Path("home.zip"))
    print(fetch(parser.parse_args().archive))
