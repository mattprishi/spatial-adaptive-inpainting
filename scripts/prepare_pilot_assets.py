"""Fetch the exact public font used to synthesize the original ABO-RU pilot."""
import hashlib
from io import BytesIO
from pathlib import Path
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
FONT_SHA256 = "7da195a74c55bef988d0d48f9508bd5d849425c1770dba5d7bfc6ce9ed848954"


def main():
    path = ROOT / ".cache/pilot-font/DejaVuSans.ttf"
    if not path.exists():
        url = "https://github.com/dejavu-fonts/dejavu-fonts/releases/download/version_2_37/dejavu-fonts-ttf-2.37.zip"
        with urllib.request.urlopen(url) as response:
            with zipfile.ZipFile(BytesIO(response.read())) as archive:
                data = archive.read("dejavu-fonts-ttf-2.37/ttf/DejaVuSans.ttf")
        if hashlib.sha256(data).hexdigest() != FONT_SHA256:
            raise ValueError("Historical font checksum mismatch")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    if hashlib.sha256(path.read_bytes()).hexdigest() != FONT_SHA256:
        raise ValueError("Cached historical font checksum mismatch")
    print("Pilot font verified")


if __name__ == "__main__":
    main()
