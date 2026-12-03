"""Download MovieLens 100K for the benchmark (dataset is not committed).

MovieLens data is distributed by GroupLens under its own terms of use
(https://files.grouplens.org/datasets/movielens/ml-100k-README.txt):
research use, no redistribution, cite Harper & Konstan (2015). This script
fetches the official archive into ``data/`` (git-ignored) and verifies it
against GroupLens' published MD5 checksum.

Usage::

    python benchmarks/movielens100k/download.py
"""

from __future__ import annotations

import hashlib
import ssl
import sys
import urllib.request
from pathlib import Path

URL = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"
MD5 = "0e33842e24a9c977be4e0107933c0723"  # published at files.grouplens.org
DEST = Path(__file__).resolve().parent / "data" / "ml-100k.zip"


def _ssl_context() -> ssl.SSLContext:
    # files.grouplens.org does not send its intermediate certificate, which
    # some system trust stores cannot complete; certifi's bundle can.
    try:
        import certifi

        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


def _md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def main() -> int:
    if DEST.exists() and _md5(DEST) == MD5:
        print(f"already present and verified: {DEST}")
        return 0
    DEST.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading {URL}")
    with urllib.request.urlopen(URL, context=_ssl_context()) as resp:
        DEST.write_bytes(resp.read())
    got = _md5(DEST)
    if got != MD5:
        DEST.unlink()
        print(f"checksum mismatch: expected {MD5}, got {got}", file=sys.stderr)
        return 1
    print(f"saved and verified: {DEST}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
