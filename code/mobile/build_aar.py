"""Build a standalone Android library with javac and the Python standard library."""

import argparse
import hashlib
import io
import json
import subprocess
import tempfile
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODEL = HERE.parents[1] / "models/mobile-sparse"
MANIFEST = (
    b'<manifest xmlns:android="http://schemas.android.com/apk/res/android" package="com.dafeiyu.mobile"/>'
)
DATE = (2026, 12, 8, 0, 0, 0)


def put(z, name, data):
    z.writestr(zipfile.ZipInfo(name, DATE), data, compress_type=zipfile.ZIP_DEFLATED)


def build(target):
    data = (MODEL / "mobile.bin").read_bytes()
    expected = json.loads((MODEL / "selection.json").read_text("utf-8"))["model"]["sha256"]
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("Mobile model digest mismatch")
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(
            [
                "javac",
                "--release",
                "8",
                "-encoding",
                "UTF-8",
                "-d",
                tmp,
                HERE / "Features.java",
                HERE / "MobileClassifier.java",
            ],
            check=True,
        )
        jar = io.BytesIO()
        with zipfile.ZipFile(jar, "w") as z:
            for f in sorted(Path(tmp).rglob("*.class")):
                put(z, f.relative_to(tmp).as_posix(), f.read_bytes())
        with zipfile.ZipFile(target, "w") as z:
            put(z, "AndroidManifest.xml", MANIFEST)
            put(z, "classes.jar", jar.getvalue())
            put(z, "assets/mobile.bin", data)
            put(z, "R.txt", b"")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    build(parser.parse_args().output)
