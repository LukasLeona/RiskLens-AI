import hashlib
import json
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import pytest

from src import data


def test_source_report_matches_pinned_edition():
    report = json.loads(Path("reports/source.json").read_text())
    assert report["sha256"] == data.EXPECTED_SHA256


@pytest.fixture
def archive(monkeypatch):
    buf = BytesIO()
    with ZipFile(buf, "w") as z:
        z.writestr("application_train.csv", "SK_ID_CURR,TARGET\n1,0\n2,1\n")
    payload = buf.getvalue()
    monkeypatch.setattr(data, "EXPECTED_SHA256", hashlib.sha256(payload).hexdigest())
    return payload


def test_download_once_and_verify_every_read(tmp_path, monkeypatch, archive):
    path = tmp_path / "cache" / "data.zip"
    calls = []

    def download(url, timeout):
        calls.append(url)
        assert timeout > 0
        return BytesIO(archive)

    monkeypatch.setattr(data.urllib.request, "urlopen", download)
    assert data.fetch(path) == data.EXPECTED_SHA256
    assert path.read_bytes() == archive
    assert data.fetch(path) == data.EXPECTED_SHA256

    path.write_bytes(b"changed locally")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        data.fetch(path)
    assert path.read_bytes() == b"changed locally"
    assert calls == [data.URL]


def test_failed_download_preserves_unrelated_files(tmp_path, monkeypatch, archive):
    unrelated = tmp_path / "home.part"
    unrelated.write_bytes(b"another download")
    monkeypatch.setattr(
        data.urllib.request, "urlopen", lambda *a, **kw: BytesIO(archive[:-1])
    )
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        data.fetch(tmp_path / "home.zip")
    assert list(tmp_path.iterdir()) == [unrelated]
    assert unrelated.read_bytes() == b"another download"


def test_interruption_leaves_no_partial_archive(tmp_path, monkeypatch):
    class Interrupted(BytesIO):
        def read(self, size):
            if self.tell():
                raise TimeoutError
            return super().read(size)

    monkeypatch.setattr(
        data.urllib.request, "urlopen", lambda *a, **kw: Interrupted(b"partial")
    )
    with pytest.raises(TimeoutError):
        data.fetch(tmp_path / "home.zip")
    assert not list(tmp_path.iterdir())
