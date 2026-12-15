"""Fetch the public Kaggle edition or reuse a local archive."""

import hashlib
import urllib.request
from pathlib import Path
from zipfile import ZipFile

URL = "https://api.kaggle.com/v1/datasets/download/rakeshnereduapalli/home-credit-default-risk"
KEY = "SK_ID_CURR"


def fetch(path=Path("home.zip")):
    if not path.exists():
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(URL, tmp)
        with ZipFile(tmp) as z:
            if z.testzip():
                raise ValueError("Corrupt archive")
        tmp.replace(path)
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


if __name__ == "__main__":
    print(fetch())
