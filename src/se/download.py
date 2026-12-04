"""Fetch the authors' archive and verify it."""
import hashlib

import requests

from . import authors, config

DRIVE_URL = ("https://drive.usercontent.google.com/download"
             "?id=16ykjWpLV1bY82IRFpvMhzHyKIq9Me02J&export=download&confirm=t")
SHA256 = "78e10b91a1e202e669e0acd2fa1b84b67aa3cd57def33e9e5655f0188691c239"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def download_authors_data():
    path = config.AUTHORS_RAW
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(".part")
        with requests.get(DRIVE_URL, stream=True, timeout=60) as r, open(part, "wb") as f:
            r.raise_for_status()
            for block in r.iter_content(1 << 20):
                f.write(block)
        part.replace(path)
    if sha256(path) != SHA256:
        raise SystemExit(f"{path}: SHA-256 mismatch; delete the file and download it again.")
    authors.extract()
    return config.AUTHORS
